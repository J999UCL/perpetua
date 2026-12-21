import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.perpetua_deploy import remote_worker
from tools.perpetua_deploy.huggingface import PINNED_HUGGINGFACE_MODELS
from tools.perpetua_deploy.process import DeploymentError


def _deployment(tmp_path: Path):
    return SimpleNamespace(
        runtime_image=SimpleNamespace(
            registry="ghcr.io",
            repository="your-org/perpetua-runtime",
            manifest_digest="sha256:" + "a" * 64,
            docker_config_digest="sha256:" + "b" * 64,
            compressed_bytes=123,
            build_manifest_sha256="c" * 64,
        ),
        smplx=SimpleNamespace(
            asset_name="smplx-models.zip",
            asset_id=456,
            size_bytes=789,
            sha256="d" * 64,
            model_path="smplx_blender_addon/data/model.blend",
            model_sha256="e" * 64,
        ),
        huggingface_models=PINNED_HUGGINGFACE_MODELS,
        sources=SimpleNamespace(branch="main"),
        remote=SimpleNamespace(
            source_root=str(tmp_path / "sources"),
            runtime_root=str(tmp_path / "runtime"),
            data_root=str(tmp_path / "data"),
        ),
    )


def _provenance_fixture(tmp_path: Path):
    deployment = _deployment(tmp_path)
    runtime_directory = tmp_path / "runtime" / "deployments" / "candidate"
    runtime_directory.mkdir(parents=True)
    sif = runtime_directory / "runtime.sif"
    sif.write_bytes(b"sif payload")
    expected_model_set = remote_worker.model_set_id(PINNED_HUGGINGFACE_MODELS)
    provenance = remote_worker._provenance(
        deployment,
        lock_sha256="f" * 64,
        sif=sif,
        models={"resolved": {"model_set_id": expected_model_set}},
        source_commits={"pipeline": "3" * 40, "infinigen": "4" * 40},
    )
    return deployment, runtime_directory, sif, provenance


def test_provenance_records_only_runtime_identity_and_loads(tmp_path) -> None:
    deployment, runtime_directory, _sif, provenance = _provenance_fixture(tmp_path)

    assert set(provenance) == {
        "created_at",
        "lock_sha256",
        "image_digest",
        "sif_bytes",
        "sif_sha256",
        "runtime_format",
        "model_set_id",
        "source_commits",
    }
    assert provenance["image_digest"] == deployment.runtime_image.manifest_digest
    assert provenance["sif_bytes"] == len(b"sif payload")
    assert provenance["sif_sha256"] == hashlib.sha256(b"sif payload").hexdigest()
    assert provenance["runtime_format"] == "sif"
    assert provenance["source_commits"] == {
        "pipeline": "3" * 40,
        "infinigen": "4" * 40,
    }

    (runtime_directory / "provenance.json").write_text(
        json.dumps(provenance), encoding="utf-8"
    )
    assert (
        remote_worker._load_provenance(
            runtime_directory,
            deployment,
        )
        == provenance
    )


def test_sandbox_provenance_uses_the_locked_image_identity(tmp_path) -> None:
    deployment, runtime_directory, sif, sif_provenance = _provenance_fixture(tmp_path)
    sif.unlink()
    sandbox = runtime_directory / "runtime.sandbox"
    sandbox.mkdir()
    provenance = remote_worker._provenance(
        deployment,
        lock_sha256=sif_provenance["lock_sha256"],
        sif=sandbox,
        models={"resolved": {"model_set_id": sif_provenance["model_set_id"]}},
        source_commits=sif_provenance["source_commits"],
        runtime_format="sandbox",
    )
    (runtime_directory / "provenance.json").write_text(
        json.dumps(provenance), encoding="utf-8"
    )

    assert provenance["runtime_format"] == "sandbox"
    assert "sif_bytes" not in provenance
    assert "sif_sha256" not in provenance
    assert (
        remote_worker._load_provenance(
            runtime_directory,
            deployment,
        )
        == provenance
    )
    runtime_format, path, digest = remote_worker._runtime_artifact(
        runtime_directory, provenance
    )
    assert runtime_format == "sandbox"
    assert path == sandbox
    assert digest == deployment.runtime_image.manifest_digest


def test_embedded_sif_manifest_uses_canonical_content_identity(monkeypatch) -> None:
    manifest = {
        "runtime_spec_sha256": "1" * 64,
        "inputs": {"b": 2, "a": 1},
    }
    monkeypatch.setattr(
        remote_worker, "run", lambda *_args, **_kwargs: json.dumps(manifest)
    )

    observed, digest = remote_worker._embedded_build_manifest(Path("runtime.sif"))

    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    assert observed == manifest
    assert digest == hashlib.sha256(canonical).hexdigest()


def test_singularity_invocation_binds_live_sources_and_exports_both_identities(
    tmp_path, monkeypatch
) -> None:
    deployment, runtime_directory, _sif, provenance = _provenance_fixture(tmp_path)
    runtime_temp = tmp_path / "runtime-temp"
    runtime_temp.mkdir()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    command = remote_worker._singularity_command(
        deployment,
        runtime_directory,
        provenance,
        ("python", "job.py"),
        runtime_temp=runtime_temp,
    )
    joined = "\n".join(command)

    singularity_index = command.index("singularity")
    assert command[singularity_index : singularity_index + 6] == [
        "singularity",
        "exec",
        "--nv",
        "--cleanenv",
        "--no-home",
        "--writable-tmpfs",
    ]
    assert (
        f"{deployment.remote.source_root}:"
        "/workspace/perpetua:rw" in joined
    )
    assert f"{deployment.remote.data_root}:/data:rw" in joined
    assert f"{runtime_temp}:/run/perpetua:rw" in joined
    assert "SINGULARITYENV_PERPETUA_IMAGE_DIGEST=sha256:" + "b" * 64 in joined
    assert (
        "SINGULARITYENV_PERPETUA_RUNTIME_ARTIFACT_DIGEST=sha256:"
        + provenance["sif_sha256"]
        in joined
    )
    assert str(runtime_directory / "runtime.sif") in command
    assert "HF_HUB_OFFLINE=1" in joined
    assert "TRANSFORMERS_OFFLINE=1" in joined
    assert "SINGULARITYENV_MPLCONFIGDIR=/run/perpetua/matplotlib" in joined
    assert "SINGULARITYENV_PYTHONPYCACHEPREFIX=/run/perpetua/pycache" in joined
    assert (
        "/workspace/perpetua/scripts/singularity-dev-entrypoint.sh"
        in command
    )
    assert command[-2:] == ["python", "job.py"]


def test_singularity_invocation_binds_persistent_warp_cache(tmp_path, monkeypatch) -> None:
    deployment, runtime_directory, _sif, provenance = _provenance_fixture(tmp_path)
    runtime_temp = tmp_path / "runtime-temp"
    runtime_temp.mkdir()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    command = remote_worker._singularity_command(
        deployment,
        runtime_directory,
        provenance,
        ("python", "job.py"),
        runtime_temp=runtime_temp,
    )

    assert (
        f"{deployment.remote.data_root}/cache/warp:"
        "/home/perpetua/.cache/warp:rw"
        in "\n".join(command)
    )


def test_local_batch_runs_inside_one_singularity_invocation(
    tmp_path, monkeypatch
) -> None:
    deployment, runtime_directory, _sif, provenance = _provenance_fixture(tmp_path)
    pipeline = Path(deployment.remote.source_root)
    manifest = pipeline / "configs/runs/indoor/production.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '[pipeline]\nkind = "indoor"\nname = "perpetua"\n',
        encoding="utf-8",
    )
    lock_path = tmp_path / "deployment-lock.toml"
    lock_path.write_text("locked\n", encoding="utf-8")
    lock = SimpleNamespace(require_provisionable=lambda: deployment)
    commands = []
    monkeypatch.setattr(remote_worker, "load_deployment_lock", lambda _path: lock)
    monkeypatch.setattr(
        remote_worker,
        "with_deployment_root",
        lambda value, *_args, **_kwargs: value,
    )
    monkeypatch.setattr(
        remote_worker, "_active_directory", lambda _deployment: runtime_directory
    )
    monkeypatch.setattr(
        remote_worker,
        "_load_provenance",
        lambda _runtime, _deployment: provenance,
    )
    monkeypatch.setattr(
        remote_worker,
        "_singularity_command",
        lambda _deployment, _runtime, _provenance, command, **_kwargs: commands.append(
            tuple(command)
        )
        or ["singularity"],
    )
    monkeypatch.setattr(remote_worker, "run", lambda *_args, **_kwargs: "")

    assert (
        remote_worker.run_batch(
            SimpleNamespace(
                lock=lock_path,
                deployment_root=str(tmp_path / "installation"),
                source_root=deployment.remote.source_root,
                manifest=Path("configs/runs/indoor/production.toml"),
                gpu="0",
                count=20,
                parallel=8,
                batch_name="production-20",
            )
        )
        == 0
    )
    assert commands == [
        (
            "perpetua",
            "batch",
            "--count",
            "20",
            "--parallel",
            "8",
            "--manifest",
            "configs/runs/indoor/production.toml",
            "--batch-name",
            "production-20",
            "--work-root",
            "/data/work/perpetua-batches",
            "--publish-root",
            "/data/runs/perpetua-batches",
            "--runtime-profile",
            "deployed",
        )
    ]


@pytest.mark.parametrize("display", [":91", None])
def test_singularity_invocation_forwards_host_x11_only_when_display_is_set(
    tmp_path, monkeypatch, display
) -> None:
    deployment, runtime_directory, _sif, provenance = _provenance_fixture(tmp_path)
    runtime_temp = tmp_path / "runtime-temp"
    runtime_temp.mkdir()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    if display is None:
        monkeypatch.delenv("DISPLAY", raising=False)
    else:
        monkeypatch.setenv("DISPLAY", display)

    command = remote_worker._singularity_command(
        deployment,
        runtime_directory,
        provenance,
        ("python", "job.py"),
        runtime_temp=runtime_temp,
    )

    x11_arguments = {
        item
        for item in command
        if item.startswith("SINGULARITYENV_DISPLAY=")
        or item == "/tmp/.X11-unix:/tmp/.X11-unix:rw"
    }
    expected = (
        {
            f"SINGULARITYENV_DISPLAY={display}",
            "/tmp/.X11-unix:/tmp/.X11-unix:rw",
        }
        if display is not None
        else set()
    )
    assert x11_arguments == expected


def test_doctor_makes_blender_errors_fatal_in_host_backed_temp(
    tmp_path, monkeypatch
) -> None:
    deployment, runtime_directory, _sif, provenance = _provenance_fixture(tmp_path)
    lock_path = tmp_path / "deployment-lock.toml"
    lock_path.write_text("locked\n", encoding="utf-8")
    lock = SimpleNamespace(require_provisionable=lambda: deployment)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(remote_worker, "load_deployment_lock", lambda _path: lock)
    monkeypatch.setattr(remote_worker, "_lock_sha256", lambda _path: "f" * 64)
    monkeypatch.setattr(
        remote_worker,
        "_load_provenance",
        lambda *_args: provenance,
    )
    monkeypatch.setattr(remote_worker, "verify_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        remote_worker,
        "_embedded_build_manifest",
        lambda _sif: ({}, deployment.runtime_image.build_manifest_sha256),
    )
    monkeypatch.setattr(
        remote_worker, "verify_smplx", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        remote_worker,
        "verify_bedlam",
        lambda *_args, **_kwargs: tmp_path / "bedlam",
    )
    invocations = []

    def fake_run(command, *, capture=True, **_kwargs):
        assert capture is False
        invocations.append(command)
        runtime_bind = next(item for item in command if item.endswith(":/run/perpetua:rw"))
        runtime_temp = Path(runtime_bind.removesuffix(":/run/perpetua:rw"))
        assert runtime_temp.is_dir()
        assert (runtime_temp / "blender-extension-cache").is_dir()
        return ""

    monkeypatch.setattr(remote_worker, "run", fake_run)

    result = remote_worker.doctor(
        lock_path,
        runtime_directory,
        full_model=False,
    )

    blender = [command for command in invocations if "/opt/blender/blender" in command]
    assert len(blender) == 1
    for command in blender:
        index = command.index("--python-exit-code")
        assert command[index + 1] == "1"
    runtime_temp = Path(deployment.remote.data_root) / "work" / "runtime-tmp"
    assert list(runtime_temp.iterdir()) == []
    assert result["full_model"] is False


def test_activate_atomically_replaces_link_without_removing_old_runtime(
    tmp_path,
) -> None:
    runtime_root = tmp_path / "runtime"
    old = runtime_root / "deployments" / "old"
    new = runtime_root / "deployments" / "new"
    old.mkdir(parents=True)
    new.mkdir()
    (runtime_root / "active").symlink_to(old.relative_to(runtime_root))

    remote_worker._activate(runtime_root, new)

    assert (runtime_root / "active").resolve() == new
    assert old.is_dir()


def test_failed_activation_preserves_existing_active_runtime(
    tmp_path, monkeypatch
) -> None:
    runtime_root = tmp_path / "runtime"
    old = runtime_root / "deployments" / "old"
    new = runtime_root / "deployments" / "new"
    old.mkdir(parents=True)
    new.mkdir()
    active = runtime_root / "active"
    active.symlink_to(old.relative_to(runtime_root))

    def reject_replace(_source, _destination):
        raise OSError("activation failed")

    monkeypatch.setattr(remote_worker.os, "replace", reject_replace)

    with pytest.raises(OSError, match="activation failed"):
        remote_worker._activate(runtime_root, new)

    assert active.resolve() == old
    assert not list(runtime_root.glob(".active.*"))


def test_build_sif_always_replaces_an_existing_destination(
    tmp_path, monkeypatch
) -> None:
    deployment = _deployment(tmp_path)
    destination = tmp_path / "runtime.sif"
    destination.write_bytes(b"old sif")
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["environment"] = kwargs["env"]
        Path(command[-2]).write_bytes(b"fresh sif")
        return ""

    monkeypatch.setattr(remote_worker, "run", fake_run)

    remote_worker._build_sif(
        deployment,
        destination=destination,
        temporary_root=tmp_path / "singularity-tmp",
        cache_root=tmp_path / "singularity-cache",
    )

    assert destination.read_bytes() == b"fresh sif"
    assert observed["command"][:3] == (
        "singularity",
        "build",
        "--tmpdir",
    )
    assert observed["command"][3] == str(tmp_path / "singularity-tmp")
    assert observed["command"][-1].endswith(
        "@" + deployment.runtime_image.manifest_digest
    )
    assert observed["environment"]["SINGULARITY_TMPDIR"] == str(
        tmp_path / "singularity-tmp"
    )
    assert observed["environment"]["SINGULARITY_CACHEDIR"] == str(
        tmp_path / "singularity-cache"
    )
    assert not list(tmp_path.glob(".runtime.sif.partial.*"))


def test_build_sandbox_renames_a_fresh_directory(tmp_path, monkeypatch) -> None:
    deployment = _deployment(tmp_path)
    destination = tmp_path / "runtime.sandbox"
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["environment"] = kwargs["env"]
        Path(command[-2]).mkdir()
        return ""

    monkeypatch.setattr(remote_worker, "run", fake_run)

    remote_worker._build_sandbox(
        deployment,
        destination=destination,
        temporary_root=tmp_path / "singularity-tmp",
        cache_root=tmp_path / "singularity-cache",
    )

    assert destination.is_dir()
    assert observed["command"][:3] == ("singularity", "build", "--sandbox")
    assert observed["command"][-1].endswith(
        "@" + deployment.runtime_image.manifest_digest
    )
    assert not list(tmp_path.glob(".runtime.sandbox.partial.*"))


def _provision_harness(tmp_path, monkeypatch):
    deployment = _deployment(tmp_path)
    deployment.remote = SimpleNamespace(
        source_root=str(tmp_path / "live-source" / "PointTracking"),
        runtime_root=str(tmp_path / "installation" / "perpetua-runtime"),
        data_root=str(tmp_path / "installation" / "perpetua-data"),
    )
    lock_path = tmp_path / "deployment-lock.toml"
    lock_path.write_text("same lock\n", encoding="utf-8")
    source_lock = (
        Path(deployment.remote.source_root)
        / "perpetua"
        / "runtime"
        / "deployment-lock.toml"
    )
    source_lock.parent.mkdir(parents=True)
    source_lock.write_text("same lock\n", encoding="utf-8")
    remote_python = tmp_path / "python"
    remote_python.write_text("", encoding="utf-8")
    hf_token = tmp_path / "hf-token"
    hf_token.write_text("hf-secret\n", encoding="utf-8")
    hf_token.chmod(0o600)

    runtime_root = Path(deployment.remote.runtime_root)
    old = runtime_root / "deployments" / "old"
    old.mkdir(parents=True)
    active = runtime_root / "active"
    active.symlink_to(old.relative_to(runtime_root))

    lock = SimpleNamespace(require_provisionable=lambda: deployment)
    monkeypatch.setattr(remote_worker, "load_deployment_lock", lambda _path: lock)
    monkeypatch.setattr(remote_worker, "REMOTE_PYTHON", remote_python)

    managed_paths = []

    def make_directory(path):
        managed_paths.append(path)
        if path != Path("/srv/perpetua") and not str(path).startswith("/srv/perpetua/"):
            path.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(remote_worker, "_owned_private_directory", make_directory)

    def fake_build(_deployment, *, destination, **_kwargs):
        destination.write_bytes(b"fresh sif")

    monkeypatch.setattr(remote_worker, "_build_sif", fake_build)
    monkeypatch.setattr(
        remote_worker,
        "_embedded_build_manifest",
        lambda _sif: ({}, deployment.runtime_image.build_manifest_sha256),
    )
    arguments = argparse.Namespace(
        lock=lock_path,
            hf_token_file=hf_token,
        source_root=None,
    )
    arguments.managed_paths = managed_paths
    return deployment, arguments, runtime_root, old, active


def test_failed_provision_removes_fresh_stage_and_preserves_active(
    tmp_path, monkeypatch
) -> None:
    deployment, arguments, runtime_root, old, active = _provision_harness(
        tmp_path, monkeypatch
    )

    monkeypatch.setattr(remote_worker, "verify_smplx", lambda *_args: None)
    monkeypatch.setattr(remote_worker, "verify_bedlam", lambda *_args: None)

    def fail_download(*_args, **_kwargs):
        raise DeploymentError("download failed")

    monkeypatch.setattr(remote_worker, "_model_setup", fail_download)

    with pytest.raises(DeploymentError, match="download failed"):
        remote_worker.provision(arguments)

    staging = runtime_root / "staging"
    assert list(staging.iterdir()) == []
    assert active.resolve() == old
    assert old.is_dir()


def test_successful_provision_activates_verified_fresh_stage(
    tmp_path, monkeypatch
) -> None:
    deployment, arguments, runtime_root, old, _active = _provision_harness(
        tmp_path, monkeypatch
    )
    expected_model_set = remote_worker.model_set_id(PINNED_HUGGINGFACE_MODELS)
    monkeypatch.setattr(
        remote_worker, "verify_smplx", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        remote_worker,
        "_model_setup",
        lambda *_args, **_kwargs: {"resolved": {"model_set_id": expected_model_set}},
    )
    monkeypatch.setattr(
        remote_worker,
        "verify_bedlam",
        lambda *_args, **_kwargs: tmp_path / "bedlam",
    )

    assert remote_worker.provision(arguments) == 0

    active_directory = remote_worker._active_directory(deployment)
    assert active_directory.parent == runtime_root / "deployments"
    assert active_directory.name.startswith("deployment-")
    assert (active_directory / "runtime.sif").read_bytes() == b"fresh sif"
    assert list((runtime_root / "staging").iterdir()) == []
    assert old.is_dir()
    source_parent = Path(deployment.remote.source_root).parent
    installation_root = runtime_root.parent
    assert source_parent not in arguments.managed_paths
    assert installation_root / "singularity-tmp" in arguments.managed_paths
    assert installation_root / "singularity-cache" in arguments.managed_paths


def test_provision_reuses_a_valid_active_runtime(
    tmp_path, monkeypatch
) -> None:
    deployment = _deployment(tmp_path)
    lock_path = tmp_path / "deployment-lock.toml"
    lock_path.write_text("same lock\n", encoding="utf-8")
    hf_token = tmp_path / "hf-token"
    hf_token.write_text("hf-secret\n", encoding="utf-8")
    hf_token.chmod(0o600)

    runtime_root = Path(deployment.remote.runtime_root)
    old = runtime_root / "deployments" / "old"
    old.mkdir(parents=True)
    active = runtime_root / "active"
    active.symlink_to(old.relative_to(runtime_root))
    runtime = old / "runtime.sandbox"
    runtime.mkdir()

    lock = SimpleNamespace(require_provisionable=lambda: deployment)
    monkeypatch.setattr(remote_worker, "load_deployment_lock", lambda _path: lock)
    monkeypatch.setattr(remote_worker, "REMOTE_PYTHON", tmp_path / "python")
    remote_worker.REMOTE_PYTHON.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        remote_worker,
        "_owned_private_directory",
        lambda path: path.mkdir(parents=True, exist_ok=True),
    )
    lock_digest = hashlib.sha256(b"same lock\n").hexdigest()
    expected_model_set = remote_worker.model_set_id(PINNED_HUGGINGFACE_MODELS)
    monkeypatch.setattr(
        remote_worker,
        "_load_provenance",
        lambda *_args: {
            "lock_sha256": lock_digest,
            "runtime_format": "sandbox",
        },
    )
    monkeypatch.setattr(
        remote_worker,
        "_runtime_artifact",
        lambda *_args: ("sandbox", runtime, "image-digest"),
    )
    monkeypatch.setattr(
        remote_worker,
        "_embedded_build_manifest",
        lambda _runtime: ({}, deployment.runtime_image.build_manifest_sha256),
    )
    monkeypatch.setattr(
        remote_worker,
        "_build_sandbox",
        lambda *_args, **_kwargs: pytest.fail("valid active runtime was rebuilt"),
    )
    monkeypatch.setattr(
        remote_worker,
        "verify_smplx",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        remote_worker,
        "verify_bedlam",
        lambda *_args, **_kwargs: tmp_path / "bedlam",
    )
    monkeypatch.setattr(
        remote_worker,
        "_model_setup",
        lambda *_args, **_kwargs: {
            "resolved": {"model_set_id": expected_model_set}
        },
    )
    arguments = argparse.Namespace(
        lock=lock_path,
            hf_token_file=hf_token,
        runtime_format="sandbox",
    )

    assert remote_worker.provision(arguments) == 0
    assert active.resolve() == old
    assert list((runtime_root / "staging").iterdir()) == []


def test_model_materialization_invokes_singularity_once_and_removes_token(
    tmp_path, monkeypatch
) -> None:
    deployment = _deployment(tmp_path)
    observed = {}

    def fake_run(command, **_kwargs):
        observed["command"] = command
        return json.dumps({"resolved": {"model_set_id": "models"}})

    monkeypatch.setattr(remote_worker, "run", fake_run)

    assert remote_worker._model_setup(
        deployment, sif=tmp_path / "runtime.sif", hf_token="hf-secret"
    ) == {"resolved": {"model_set_id": "models"}}
    singularity_index = observed["command"].index("singularity")
    assert observed["command"][singularity_index : singularity_index + 2] == [
        "singularity",
        "exec",
    ]
    assert (
        "SINGULARITYENV_HF_HOME=/data/cache/huggingface" in observed["command"]
    )
    assert (
        "SINGULARITYENV_MPLCONFIGDIR=/data/cache/matplotlib"
        in observed["command"]
    )
    assert (
        "SINGULARITYENV_PYTHONPYCACHEPREFIX=/data/cache/python"
        in observed["command"]
    )
    assert not list((tmp_path / "runtime").glob(".hf-token.*"))
