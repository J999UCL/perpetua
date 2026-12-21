"""Remote worker for registry-backed environment provisioning and checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import tomllib
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .assets import verify_bedlam, verify_smplx
from .integrity import (
    sha256_stream,
    validate_sha256,
    validate_size,
    verify_file,
)
from .lock import (
    ProvisionableDeployment,
    load_deployment_lock,
    with_deployment_root,
    with_live_source_root,
)
from .model_setup import model_set_id
from .process import DeploymentError, atomic_write, run, strict_json

REMOTE_PYTHON = Path(sys.executable)
WARP_CACHE_CONTAINER = "/home/perpetua/.cache/warp"
_ASSET_DOWNLOAD_ATTEMPTS = 4
_TRANSIENT_HTTP_STATUS = frozenset({502, 503, 504})


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _read_private_secret(path: Path, label: str) -> str:
    if path.is_symlink():
        raise DeploymentError(f"{label} file must not be a symbolic link")
    try:
        resolved = path.resolve(strict=True)
        mode = stat.S_IMODE(resolved.stat().st_mode)
        value = resolved.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise DeploymentError(f"could not read {label} file: {error}") from error
    if mode & 0o077:
        raise DeploymentError(f"{label} file must have mode 0600")
    if not value or any(character.isspace() for character in value):
        raise DeploymentError(f"{label} is empty or malformed")
    resolved.unlink()
    return value


def _owned_private_directory(path: Path) -> None:
    if path.exists():
        if path.is_symlink() or not path.is_dir() or path.stat().st_uid != os.getuid():
            raise DeploymentError(f"managed root is not a user-owned directory: {path}")
    else:
        path.mkdir(parents=True, mode=0o700)
    path.chmod(0o700)


def _lock_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        _, digest = sha256_stream(stream)
    return digest


def _build_sif(
    deployment: ProvisionableDeployment,
    *,
    destination: Path,
    temporary_root: Path,
    cache_root: Path,
) -> None:
    partial = destination.with_name(f".{destination.name}.partial.{os.getpid()}")
    environment = os.environ.copy()
    environment.update(
        {
            "TMPDIR": str(temporary_root),
            "SINGULARITY_TMPDIR": str(temporary_root),
            "SINGULARITY_CACHEDIR": str(cache_root),
        }
    )
    reference = (
        f"docker://{deployment.runtime_image.registry}/"
        f"{deployment.runtime_image.repository}@{deployment.runtime_image.manifest_digest}"
    )
    try:
        run(
            (
                "singularity",
                "build",
                "--tmpdir",
                str(temporary_root),
                str(partial),
                reference,
            ),
            env=environment,
            capture=False,
        )
        os.rename(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def _build_sandbox(
    deployment: ProvisionableDeployment,
    *,
    destination: Path,
    temporary_root: Path,
    cache_root: Path,
) -> None:
    partial = destination.with_name(f".{destination.name}.partial.{os.getpid()}")
    environment = os.environ.copy()
    environment.update(
        {
            "TMPDIR": str(temporary_root),
            "SINGULARITY_TMPDIR": str(temporary_root),
            "SINGULARITY_CACHEDIR": str(cache_root),
        }
    )
    reference = (
        f"docker://{deployment.runtime_image.registry}/"
        f"{deployment.runtime_image.repository}@{deployment.runtime_image.manifest_digest}"
    )
    try:
        run(
            (
                "singularity",
                "build",
                "--sandbox",
                "--tmpdir",
                str(temporary_root),
                str(partial),
                reference,
            ),
            env=environment,
            capture=False,
        )
        os.rename(partial, destination)
    finally:
        if partial.exists():
            shutil.rmtree(partial)


def _embedded_build_manifest(runtime: Path) -> tuple[dict[str, Any], str]:
    source = run(
        (
            "singularity",
            "exec",
            "--cleanenv",
            "--no-home",
            str(runtime),
            "/bin/cat",
            "/opt/perpetua-runtime/build-manifest.json",
        )
    )
    document = strict_json(source, label="runtime build manifest")
    if not isinstance(document, dict):
        raise DeploymentError("runtime build manifest root must be an object")
    digest = hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return document, digest


def _runtime_artifact(
    runtime_directory: Path, provenance: Mapping[str, Any]
) -> tuple[str, Path, str]:
    runtime_format = str(provenance.get("runtime_format", "sif"))
    if runtime_format == "sif":
        digest = "sha256:" + str(provenance["sif_sha256"])
        return runtime_format, runtime_directory / "runtime.sif", digest
    if runtime_format == "sandbox":
        digest = str(provenance["image_digest"])
        return runtime_format, runtime_directory / "runtime.sandbox", digest
    raise DeploymentError(f"unsupported runtime format: {runtime_format}")


def _singularity_command(
    deployment: ProvisionableDeployment,
    runtime_directory: Path,
    provenance: Mapping[str, Any],
    command: Sequence[str],
    *,
    runtime_temp: Path,
) -> list[str]:
    pipeline = Path(deployment.remote.source_root)
    data = Path(deployment.remote.data_root)
    runtime_format, runtime, artifact_digest = _runtime_artifact(
        runtime_directory, provenance
    )
    warp_cache = data / "cache" / "warp"
    _owned_private_directory(warp_cache)
    resolved_id = str(provenance["model_set_id"])
    environment = {
        "PERPETUA_BUILD_MANIFEST": "/opt/perpetua-runtime/build-manifest.json",
        "PERPETUA_IMAGE_DIGEST": deployment.runtime_image.docker_config_digest,
        "PERPETUA_RUNTIME_ARTIFACT_FORMAT": runtime_format,
        "PERPETUA_RUNTIME_ARTIFACT_DIGEST": artifact_digest,
        "PERPETUA_RUNTIME_IDENTITY": "/run/perpetua/runtime-identity.json",
        "PERPETUA_RUNTIME_TEMP_ROOT": "/run/perpetua",
        "PERPETUA_PIPELINE_SOURCE_ROOT": "/workspace/perpetua",
        "PERPETUA_INFINIGEN_SOURCE_ROOT": "/workspace/perpetua/third_party/infinigen",
        "PERPETUA_INFINIGEN_DEV_SOURCE": "/workspace/perpetua/third_party/infinigen/src",
        "PERPETUA_INFINIGEN_NATIVE_ROOT": "/opt/perpetua-native/infinigen",
        "PERPETUA_DATA_ROOT": "/data",
        "HF_HOME": "/data/cache/huggingface",
        "HF_HUB_CACHE": "/data/cache/huggingface/hub",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "LOCAL_CACHE": "True",
        "TEXT_ENCODER_MODE": "local",
        "TEXT_ENCODER_DEVICE": "cpu",
        "CHECKPOINT_DIR": f"/data/models/resolved/{resolved_id}/checkpoints",
        "TEXT_ENCODERS_DIR": f"/data/models/resolved/{resolved_id}/text-encoders",
        "__EGL_VENDOR_LIBRARY_FILENAMES": (
            "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
        ),
        "WANDB_DIR": "/data/cache/wandb",
        "MPLCONFIGDIR": "/run/perpetua/matplotlib",
        "PYTHONPYCACHEPREFIX": "/run/perpetua/pycache",
        "PYTHONPATH": "/workspace/perpetua/tools:/workspace/perpetua/src:/workspace/perpetua/third_party/infinigen/src:/opt/perpetua/lib/python3.11/site-packages",
    }
    display = os.environ.get("DISPLAY")
    if display is not None:
        environment["DISPLAY"] = display
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible_devices:
        environment["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    invocation = [
        "env",
        *(f"SINGULARITYENV_{key}={value}" for key, value in sorted(environment.items())),
        "singularity",
        "exec",
        "--nv",
        "--cleanenv",
        "--no-home",
        "--writable-tmpfs",
        "--pwd",
        "/workspace/perpetua",
        "--bind",
        f"{pipeline}:/workspace/perpetua:rw",
        "--bind",
        f"{data}:/data:rw",
        "--bind",
        f"{runtime_temp}:/run/perpetua:rw",
        "--bind",
        f"{warp_cache}:{WARP_CACHE_CONTAINER}:rw",
        "--bind",
        "/usr/share/glvnd/egl_vendor.d/10_nvidia.json:"
        "/usr/share/glvnd/egl_vendor.d/10_nvidia.json:ro",
    ]
    if display is not None:
        invocation.extend(("--bind", "/tmp/.X11-unix:/tmp/.X11-unix:rw"))
    invocation.extend(
        (
            str(runtime),
            "/workspace/perpetua/scripts/singularity-dev-entrypoint.sh",
            *command,
        )
    )
    return invocation


def _model_setup(
    deployment: ProvisionableDeployment,
    *,
    sif: Path,
    hf_token: str,
) -> dict[str, Any]:
    pipeline = Path(deployment.remote.source_root)
    data = Path(deployment.remote.data_root)
    token_file = Path(deployment.remote.runtime_root) / f".hf-token.{os.getpid()}"
    atomic_write(token_file, (hf_token + "\n").encode(), mode=0o600)
    container_environment = {
        "HF_HOME": "/data/cache/huggingface",
        "HF_HUB_CACHE": "/data/cache/huggingface/hub",
        "MPLCONFIGDIR": "/data/cache/matplotlib",
        "PYTHONPYCACHEPREFIX": "/data/cache/python",
        "PYTHONPATH": "/workspace/perpetua/tools:/opt/perpetua/lib/python3.11/site-packages",
    }
    command = [
        "env",
        *(
            f"SINGULARITYENV_{key}={value}"
            for key, value in sorted(container_environment.items())
        ),
        "singularity",
        "exec",
        "--cleanenv",
        "--no-home",
        "--writable-tmpfs",
        "--bind",
        f"{pipeline}:/workspace/perpetua:ro",
        "--bind",
        f"{data}:/data:rw",
        "--bind",
        f"{token_file}:/run/secrets/hf-token:ro",
        str(sif),
        "/opt/perpetua/bin/python",
        "-m",
        "perpetua_deploy.model_setup",
        "materialize",
        "--lock",
        "/workspace/perpetua/runtime/deployment-lock.toml",
        "--data-root",
        "/data",
        "--token-file",
        "/run/secrets/hf-token",
    ]
    try:
        source = run(command)
    finally:
        token_file.unlink(missing_ok=True)
    document = strict_json(source, label="offline model materialization")
    if not isinstance(document, dict) or not isinstance(document.get("resolved"), dict):
        raise DeploymentError("model materialization returned malformed output")
    return document


def _provenance(
    deployment: ProvisionableDeployment,
    *,
    lock_sha256: str,
    sif: Path,
    models: Mapping[str, Any],
    source_commits: Mapping[str, str] | None = None,
    runtime_format: str = "sif",
) -> dict[str, Any]:
    resolved = models.get("resolved")
    if not isinstance(resolved, dict):
        raise DeploymentError("resolved model metadata is malformed")
    expected_model_set = model_set_id(deployment.huggingface_models)
    if resolved.get("model_set_id") != expected_model_set:
        raise DeploymentError("resolved model set differs from the deployment lock")
    provenance = {
        "created_at": _utc_now(),
        "lock_sha256": lock_sha256,
        "image_digest": deployment.runtime_image.manifest_digest,
        "runtime_format": runtime_format,
        "model_set_id": expected_model_set,
    }
    if source_commits is not None:
        provenance["source_commits"] = dict(source_commits)
    if runtime_format == "sif":
        with sif.open("rb") as stream:
            sif_bytes, sif_sha256 = sha256_stream(stream)
        provenance.update({"sif_bytes": sif_bytes, "sif_sha256": sif_sha256})
    elif runtime_format == "sandbox":
        if sif.is_symlink() or not sif.is_dir():
            raise DeploymentError("sandbox runtime must be one real directory")
    else:
        raise DeploymentError(f"unsupported runtime format: {runtime_format}")
    return provenance


def _load_provenance(
    runtime_directory: Path,
    deployment: ProvisionableDeployment,
) -> dict[str, Any]:
    path = runtime_directory / "provenance.json"
    try:
        document = strict_json(path.read_bytes(), label=f"runtime provenance {path}")
    except OSError as error:
        raise DeploymentError(f"could not read runtime provenance: {error}") from error
    legacy_sif_fields = {
        "created_at",
        "lock_sha256",
        "image_digest",
        "sif_bytes",
        "sif_sha256",
        "model_set_id",
    }
    common_fields = legacy_sif_fields - {"sif_bytes", "sif_sha256"}
    legacy_source_fields = legacy_sif_fields | {"source_commits"}
    common_source_fields = common_fields | {"source_commits"}
    if not isinstance(document, dict):
        raise DeploymentError("runtime provenance is malformed")
    fields = set(document)
    if fields in (legacy_sif_fields, legacy_source_fields):
        document = dict(document)
        document["runtime_format"] = "sif"
    elif fields in (legacy_sif_fields | {"runtime_format"}, legacy_source_fields | {"runtime_format"}):
        if document["runtime_format"] != "sif":
            raise DeploymentError("runtime provenance is malformed")
    elif fields in (common_fields | {"runtime_format"}, common_source_fields | {"runtime_format"}):
        if document["runtime_format"] != "sandbox":
            raise DeploymentError("runtime provenance is malformed")
    else:
        raise DeploymentError("runtime provenance is malformed")
    if document["image_digest"] != deployment.runtime_image.manifest_digest:
        raise DeploymentError("active runtime image differs from the deployment lock")
    if document["runtime_format"] == "sif":
        validate_size(document["sif_bytes"], "runtime SIF bytes", positive=True)
        validate_sha256(document["sif_sha256"], "runtime SIF sha256")
    if document["model_set_id"] != model_set_id(deployment.huggingface_models):
        raise DeploymentError(
            "active runtime model set differs from the deployment lock"
        )
    if "source_commits" in document:
        commits = document["source_commits"]
        if not isinstance(commits, dict) or set(commits) != {"pipeline", "infinigen"}:
            raise DeploymentError("runtime provenance source commits are malformed")
    return document


def _active_directory(deployment: ProvisionableDeployment) -> Path:
    active = Path(deployment.remote.runtime_root) / "active"
    if not active.is_symlink():
        raise DeploymentError("no active runtime; provision this host first")
    try:
        directory = active.resolve(strict=True)
    except OSError as error:
        raise DeploymentError(f"active runtime is unavailable: {error}") from error
    if not directory.is_dir():
        raise DeploymentError("active runtime does not point to a directory")
    return directory


def _run_manifest_path(
    deployment: ProvisionableDeployment, manifest: Path
) -> Path:
    if manifest.is_absolute() or ".." in manifest.parts:
        raise DeploymentError("manifest must be a relative path under the pipeline source")
    pipeline = Path(deployment.remote.source_root)
    candidate = (pipeline / manifest).resolve(strict=True)
    try:
        candidate.relative_to(pipeline.resolve(strict=True))
    except ValueError as error:
        raise DeploymentError("manifest must stay within the pipeline source") from error
    if not candidate.is_file():
        raise DeploymentError(f"manifest is not a regular file: {candidate}")
    return candidate


def _run_root_path(deployment: ProvisionableDeployment, run_root: Path) -> Path:
    container_data_root = Path("/data")
    if not run_root.is_absolute() or run_root == container_data_root:
        raise DeploymentError("run root must be an absolute path below /data")
    try:
        relative = run_root.relative_to(container_data_root)
    except ValueError as error:
        raise DeploymentError("run root must stay within /data") from error
    data_root = Path(deployment.remote.data_root).resolve(strict=True)
    candidate = (data_root / relative).resolve(strict=False)
    try:
        candidate.relative_to(data_root)
    except ValueError as error:
        raise DeploymentError("run root must stay within the deployment data root") from error
    return run_root


def run_pipeline(arguments: argparse.Namespace) -> int:
    lock_path = arguments.lock.resolve(strict=True)
    lock = load_deployment_lock(lock_path)
    deployment = lock.require_provisionable()
    deployment_root = getattr(arguments, "deployment_root", None)
    source_root = getattr(arguments, "source_root", None)
    if deployment_root is not None:
        deployment = with_deployment_root(
            deployment, deployment_root, source_root=source_root
        )
    elif source_root is not None:
        deployment = with_live_source_root(deployment, source_root)
    if arguments.kind != "indoor":
        raise DeploymentError("run kind must be 'indoor'")
    manifest = _run_manifest_path(deployment, arguments.manifest)
    document = tomllib.loads(manifest.read_text(encoding="utf-8"))
    pipeline_document = document.get("pipeline") if isinstance(document, dict) else None
    if not isinstance(pipeline_document, dict) or pipeline_document.get("kind") != arguments.kind:
        raise DeploymentError("run kind does not match the manifest")
    run_root = _run_root_path(deployment, arguments.run_root)
    resume_checkpoint = (
        None
        if getattr(arguments, "resume_checkpoint", None) is None
        else _run_root_path(deployment, arguments.resume_checkpoint)
    )
    if resume_checkpoint is not None:
        host_checkpoint = (
            Path(deployment.remote.data_root)
            / resume_checkpoint.relative_to("/data")
        )
        if not (host_checkpoint / "checkpoint.json").is_file():
            raise DeploymentError(f"resume checkpoint is invalid: {resume_checkpoint}")
    runtime_directory = _active_directory(deployment)
    provenance = _load_provenance(runtime_directory, deployment)
    if arguments.gpu != "auto":
        os.environ["CUDA_VISIBLE_DEVICES"] = arguments.gpu
    elif not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise DeploymentError("no GPU was assigned to the pipeline run")

    pipeline = Path(deployment.remote.source_root)
    resolved_pipeline = pipeline.resolve(strict=True)
    host_run_root = Path(deployment.remote.data_root) / run_root.relative_to("/data")
    host_run_root.mkdir(parents=True, exist_ok=False)
    atomic_write(
        host_run_root / "launcher.json",
        (
            json.dumps(
                {
                    "created_at": _utc_now(),
                    "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                    "host": os.uname().nodename,
                    "kind": arguments.kind,
                    "infinigen_commit": run(
                        (
                            "git",
                            "-C",
                            str(Path(deployment.remote.source_root) / "third_party" / "infinigen"),
                            "rev-parse",
                            "HEAD",
                        )
                    ),
                    "manifest": manifest.relative_to(resolved_pipeline).as_posix(),
                    "overrides": list(arguments.overrides),
                    "resume_checkpoint": (
                        None if resume_checkpoint is None else str(resume_checkpoint)
                    ),
                    "pipeline_commit": run(
                        ("git", "-C", str(pipeline), "rev-parse", "HEAD")
                    ),
                    "run_root": str(run_root),
                },
                sort_keys=True,
            )
            + "\n"
        ).encode(),
        mode=0o600,
    )

    runtime_temp_parent = Path(deployment.remote.data_root) / "work" / "runtime-tmp"
    _owned_private_directory(runtime_temp_parent)
    with tempfile.TemporaryDirectory(prefix=f"{arguments.kind}-run-", dir=runtime_temp_parent) as directory:
        runtime_temp = Path(directory)
        (runtime_temp / "blender-extension-cache").mkdir(mode=0o700)
        container_manifest = manifest.relative_to(resolved_pipeline).as_posix()
        command = [
            "perpetua",
            "run",
            container_manifest,
            "--run-root",
            str(run_root),
            "--runtime-profile",
            "deployed",
        ]
        if resume_checkpoint is not None:
            command.extend(("--resume-checkpoint", str(resume_checkpoint)))
        for override in arguments.overrides:
            command.extend(("--set", override))
        run(
            _singularity_command(
                deployment,
                runtime_directory,
                provenance,
                command,
                runtime_temp=runtime_temp,
            ),
            capture=False,
        )
    return 0


def run_batch(arguments: argparse.Namespace) -> int:
    """Run one staggered indoor batch inside the active Singularity runtime."""

    lock_path = arguments.lock.resolve(strict=True)
    deployment = load_deployment_lock(lock_path).require_provisionable()
    deployment = with_deployment_root(
        deployment,
        arguments.deployment_root,
        source_root=arguments.source_root,
    )
    manifest = _run_manifest_path(deployment, arguments.manifest)
    document = tomllib.loads(manifest.read_text(encoding="utf-8"))
    pipeline_document = document.get("pipeline") if isinstance(document, dict) else None
    if not isinstance(pipeline_document, dict) or pipeline_document.get("kind") != "indoor":
        raise DeploymentError("batch manifest must declare pipeline.kind = 'indoor'")
    if arguments.gpu != "auto":
        os.environ["CUDA_VISIBLE_DEVICES"] = arguments.gpu
    elif not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise DeploymentError("no GPU was assigned to the batch")

    runtime_directory = _active_directory(deployment)
    provenance = _load_provenance(runtime_directory, deployment)
    pipeline = Path(deployment.remote.source_root)
    container_manifest = manifest.relative_to(pipeline.resolve(strict=True)).as_posix()
    runtime_temp_parent = Path(deployment.remote.data_root) / "work" / "runtime-tmp"
    _owned_private_directory(runtime_temp_parent)
    with tempfile.TemporaryDirectory(
        prefix="indoor-batch-", dir=runtime_temp_parent
    ) as directory:
        runtime_temp = Path(directory)
        (runtime_temp / "blender-extension-cache").mkdir(mode=0o700)
        command = [
            "perpetua",
            "batch",
            "--count",
            str(arguments.count),
            "--parallel",
            str(arguments.parallel),
            "--manifest",
            container_manifest,
            "--batch-name",
            arguments.batch_name,
            "--work-root",
            "/data/work/perpetua-batches",
            "--publish-root",
            "/data/runs/perpetua-batches",
            "--runtime-profile",
            "deployed",
        ]
        run(
            _singularity_command(
                deployment,
                runtime_directory,
                provenance,
                command,
                runtime_temp=runtime_temp,
            ),
            capture=False,
        )
    return 0


def _activate(runtime_root: Path, deployment_directory: Path) -> None:
    active = runtime_root / "active"
    temporary = runtime_root / f".active.{os.getpid()}"
    temporary.unlink(missing_ok=True)
    target = deployment_directory.relative_to(runtime_root)
    try:
        temporary.symlink_to(target, target_is_directory=True)
        os.replace(temporary, active)
    finally:
        temporary.unlink(missing_ok=True)


def doctor(
    lock_path: Path,
    runtime_directory: Path | None = None,
    *,
    full_model: bool = True,
    deployment_root: str | None = None,
    source_root: str | None = None,
) -> dict[str, Any]:
    lock = load_deployment_lock(lock_path)
    deployment = lock.require_provisionable()
    if deployment_root is not None:
        deployment = with_deployment_root(
            deployment, deployment_root, source_root=source_root
        )
    elif source_root is not None:
        deployment = with_live_source_root(deployment, source_root)
    runtime_directory = runtime_directory or _active_directory(deployment)
    provenance = _load_provenance(runtime_directory, deployment)
    runtime_format, runtime, runtime_digest = _runtime_artifact(
        runtime_directory, provenance
    )
    if runtime_format == "sif":
        verify_file(
            runtime,
            expected_size_bytes=provenance["sif_bytes"],
            expected_sha256=provenance["sif_sha256"],
            label="runtime SIF",
        )
    elif runtime.is_symlink() or not runtime.is_dir():
        raise DeploymentError("runtime sandbox is unavailable")
    _manifest, manifest_sha256 = _embedded_build_manifest(runtime)
    if manifest_sha256 != deployment.runtime_image.build_manifest_sha256:
        raise DeploymentError("runtime differs from the deployment lock")

    data_root = Path(deployment.remote.data_root)
    verify_smplx(deployment, data_root)
    bedlam = verify_bedlam(deployment, data_root)

    checks: list[tuple[str, ...]] = [
        (
            "/opt/perpetua/bin/python",
            "-m",
            "perpetua_deploy.model_setup",
            "verify",
            "--lock",
            "/workspace/perpetua/runtime/deployment-lock.toml",
            "--data-root",
            "/data",
        ),
        (
            "/opt/perpetua/bin/python",
            "-c",
            "import torch, warp; import kimodo; "
            "from motion_correction import _motion_correction; "
            "from infinigen.terrain import marching_cubes; "
            "assert torch.cuda.is_available(); warp.init(); "
            "assert warp.get_device('cuda:0').is_cuda; "
            "assert hasattr(marching_cubes, 'LutProvider')",
        ),
        (
            "/opt/blender/blender",
            "--background",
            "--python-exit-code",
            "1",
            "--python-use-system-env",
            "--python",
            "/workspace/perpetua/tools/perpetua_deploy/smplx_blender_smoke.py",
            "--",
            "--archive",
            "/data/assets/smplx/" + deployment.smplx.asset_name,
        ),
    ]
    if full_model:
        checks.append(
            (
                "/opt/perpetua/bin/python",
                "-c",
                "from perpetua.pipelines.shared.kimodo.runtime "
                "import NvidiaKimodoRuntime; "
                "NvidiaKimodoRuntime('nvidia/Kimodo-SMPLX-RP-v1'); "
                "print('Perpetua full offline Kimodo model load verified')",
            )
        )
    runtime_temp_parent = Path(deployment.remote.data_root) / "work" / "runtime-tmp"
    _owned_private_directory(runtime_temp_parent)
    for check in checks:
        with tempfile.TemporaryDirectory(
            prefix="invocation-", dir=runtime_temp_parent
        ) as temporary:
            (Path(temporary) / "blender-extension-cache").mkdir(mode=0o700)
            run(
                _singularity_command(
                    deployment,
                    runtime_directory,
                    provenance,
                    check,
                    runtime_temp=Path(temporary),
                ),
                capture=False,
            )
    result = {
        "host": os.uname().nodename,
        "runtime_directory": str(runtime_directory),
        "runtime_format": runtime_format,
        "runtime_digest": runtime_digest,
        "bedlam_directory": str(bedlam),
        "full_model": full_model,
    }
    if "source_commits" in provenance:
        result["provisioned_source_commits"] = provenance["source_commits"]
    if runtime_format == "sif":
        result["sif_sha256"] = provenance["sif_sha256"]
    return result


def _reusable_runtime(
    deployment: ProvisionableDeployment,
    runtime_root: Path,
    *,
    lock_digest: str,
    runtime_format: str,
) -> Path | None:
    if not (runtime_root / "active").is_symlink():
        return None
    try:
        directory = _active_directory(deployment)
        provenance = _load_provenance(directory, deployment)
        if (
            provenance.get("lock_sha256") != lock_digest
            or provenance.get("runtime_format") != runtime_format
        ):
            return None
        actual_format, runtime, _digest = _runtime_artifact(directory, provenance)
        if actual_format == "sif":
            if not runtime.is_file():
                return None
        elif runtime.is_symlink() or not runtime.is_dir():
            return None
        return runtime
    except (DeploymentError, OSError, KeyError, TypeError):
        return None


def _ensure_assets(
    deployment: ProvisionableDeployment,
    *,
    data_root: Path,
    runtime: Path,
    hf_token: str,
) -> dict[str, Any]:
    verify_smplx(deployment, data_root)
    verify_bedlam(deployment, data_root)
    return _model_setup(deployment, sif=runtime, hf_token=hf_token)


def provision(arguments: argparse.Namespace) -> int:
    lock_path = arguments.lock.resolve(strict=True)
    lock = load_deployment_lock(lock_path)
    deployment = lock.require_provisionable()
    deployment_root = getattr(arguments, "deployment_root", None)
    source_root = getattr(arguments, "source_root", None)
    runtime_format = getattr(arguments, "runtime_format", "sif")
    if runtime_format not in ("sif", "sandbox"):
        raise DeploymentError(f"unsupported runtime format: {runtime_format}")
    if deployment_root is not None:
        deployment = with_deployment_root(
            deployment, deployment_root, source_root=source_root
        )
    elif source_root is not None:
        deployment = with_live_source_root(deployment, source_root)
    hf_token = _read_private_secret(arguments.hf_token_file, "Hugging Face token")
    if not REMOTE_PYTHON.is_file():
        raise DeploymentError(f"fixed remote Python is unavailable: {REMOTE_PYTHON}")

    runtime_root = Path(deployment.remote.runtime_root)
    data_root = Path(deployment.remote.data_root)
    installation_root = runtime_root.parent
    for path in (installation_root, runtime_root, data_root):
        _owned_private_directory(path)
    verify_smplx(deployment, data_root)
    verify_bedlam(deployment, data_root)
    lock_digest = _lock_sha256(lock_path)

    deployments = runtime_root / "deployments"
    staging = runtime_root / "staging"
    temporary_root = installation_root / "singularity-tmp"
    cache_root = installation_root / "singularity-cache"
    for path in (deployments, staging, temporary_root, cache_root):
        _owned_private_directory(path)

    stage = Path(
        tempfile.mkdtemp(prefix=f"deployment-{lock_digest[:12]}-", dir=staging)
    )
    candidate: Path | None = stage
    try:
        reusable_runtime = _reusable_runtime(
            deployment,
            runtime_root,
            lock_digest=lock_digest,
            runtime_format=runtime_format,
        )
        if reusable_runtime is not None:
            print(
                json.dumps(
                    {
                        "status": "reused",
                        "runtime": str(runtime_root / "active"),
                        "deployment": str(reusable_runtime.parent),
                    },
                    sort_keys=True,
                )
            )
            return 0

        runtime = stage / f"runtime.{runtime_format}"
        build = _build_sif if runtime_format == "sif" else _build_sandbox
        build(
            deployment,
            destination=runtime,
            temporary_root=temporary_root,
            cache_root=cache_root,
        )
        _manifest, manifest_sha256 = _embedded_build_manifest(runtime)
        if manifest_sha256 != deployment.runtime_image.build_manifest_sha256:
            raise DeploymentError("new runtime differs from the deployment lock")

        models = _ensure_assets(
            deployment,
            data_root=data_root,
            runtime=runtime,
            hf_token=hf_token,
        )
        provenance = _provenance(
            deployment,
            lock_sha256=lock_digest,
            sif=runtime,
            models=models,
            runtime_format=runtime_format,
        )
        atomic_write(
            stage / "provenance.json",
            (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode(),
            mode=0o600,
        )
        final = deployments / stage.name
        os.rename(stage, final)
        candidate = final
        _activate(runtime_root, final)
        candidate = None
    finally:
        if candidate is not None and candidate.exists():
            shutil.rmtree(candidate)

    print(
        json.dumps(
            {
                "status": "active",
                "runtime": str(runtime_root / "active"),
                "deployment": str(final),
            },
            sort_keys=True,
        )
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    provision_command = commands.add_parser("provision")
    provision_command.add_argument("--lock", type=Path, required=True)
    provision_command.add_argument("--hf-token-file", type=Path, required=True)
    provision_command.add_argument("--deployment-root")
    provision_command.add_argument(
        "--source-root", "--live-source-root", dest="source_root"
    )
    provision_command.add_argument(
        "--runtime-format", choices=("sif", "sandbox"), default="sif"
    )
    doctor_command = commands.add_parser("doctor")
    doctor_command.add_argument("--lock", type=Path, required=True)
    doctor_command.add_argument("--deployment-root")
    doctor_command.add_argument(
        "--source-root", "--live-source-root", dest="source_root"
    )
    doctor_command.add_argument("--gpu", required=True)
    run_command = commands.add_parser("run")
    run_command.add_argument("--lock", type=Path, required=True)
    run_command.add_argument("--kind", choices=("indoor",), required=True)
    run_command.add_argument("--manifest", type=Path, required=True)
    run_command.add_argument("--run-root", type=Path, required=True)
    run_command.add_argument("--set", dest="overrides", action="append", default=[])
    run_command.add_argument("--resume-checkpoint", type=Path)
    run_command.add_argument("--deployment-root")
    run_command.add_argument(
        "--source-root", "--live-source-root", dest="source_root"
    )
    run_command.add_argument("--gpu", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.command == "provision":
        return provision(arguments)
    if arguments.command == "doctor":
        os.environ["CUDA_VISIBLE_DEVICES"] = arguments.gpu
        result = doctor(
            arguments.lock.resolve(strict=True),
            full_model=True,
            deployment_root=arguments.deployment_root,
            source_root=arguments.source_root,
        )
        print(json.dumps(result, sort_keys=True))
        return 0
    if arguments.command == "run":
        if arguments.gpu != "auto":
            os.environ["CUDA_VISIBLE_DEVICES"] = arguments.gpu
        return run_pipeline(arguments)
    raise AssertionError(f"unsupported command: {arguments.command}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        DeploymentError,
        FileNotFoundError,
        OSError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
