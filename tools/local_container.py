#!/usr/bin/env python3
"""Install and run the deployed Singularity runtime on the local machine.

The application checkouts stay outside the runtime image and are mounted by
``perpetua_deploy.remote_worker``.  This entry point deliberately has no knowledge
of remote schedulers: it supplies the local source root and deployment root to
the same worker used by the tracked deployment path.
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import sys
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

from perpetua_deploy import remote_worker
from perpetua_deploy.lock import load_deployment_lock
from perpetua_deploy.process import DeploymentError, require_command, run
from perpetua_deploy.storage import (
    available_bytes,
    deployment_storage_budget,
    require_storage,
)

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "runtime" / "deployment-lock.toml"
_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_VERSION = re.compile(
    r"(?:singularity(?:-ce)?\s+)?version\s+(\d+)\.(\d+)",
    re.IGNORECASE,
)


def _safe_root(value: Path) -> Path:
    root = value.expanduser()
    if not root.is_absolute() or root == Path("/") or ".." in root.parts:
        raise DeploymentError(f"deployment root must be a safe absolute path: {root}")
    return root


def _require_sources() -> None:
    """Require the Infinigen submodule at the commit this checkout records."""

    require_command("git")
    status = run(
        ("git", "-C", str(ROOT), "submodule", "status", "--recursive", "third_party/infinigen")
    )
    if not status or any(line[:1] in "-+U" for line in status.splitlines()):
        raise DeploymentError(
            "Infinigen is not at its recorded commit; run "
            "`git submodule update --init --recursive`"
        )


def _validate_gpu(gpu: str) -> None:
    if not gpu.isdigit():
        raise DeploymentError(f"GPU must be a numeric index: {gpu!r}")
    selected = int(gpu)
    indexes = {
        int(line.strip())
        for line in run(
            (
                "nvidia-smi",
                "--query-gpu=index",
                "--format=csv,noheader,nounits",
            )
        ).splitlines()
        if line.strip().isdigit()
    }
    if selected not in indexes:
        raise DeploymentError(f"selected GPU does not exist: {gpu}")


def _preflight(root: Path, gpu: str, *, check_storage: bool) -> None:
    require_command("singularity")
    require_command("git")
    require_command("nvidia-smi")
    _validate_gpu(gpu)
    if check_storage:
        if root.is_symlink():
            raise DeploymentError(f"deployment root must not be a symbolic link: {root}")
        root.mkdir(parents=True, exist_ok=True)
        lock = load_deployment_lock(LOCK_PATH)
        require_storage(available_bytes(root), deployment_storage_budget(lock))


def _runtime_format() -> str:
    output = run(("singularity", "--version"))
    match = next(
        (candidate for candidate in (_VERSION.search(line) for line in output.splitlines()) if candidate),
        None,
    )
    if match is None:
        raise DeploymentError(f"could not parse Singularity version: {output!r}")
    major, minor = (int(value) for value in match.groups())
    return "sandbox" if (major, minor) == (3, 1) else "sif"


def _copy_secret(source: Path, destination: Path, label: str) -> None:
    if source.is_symlink():
        raise DeploymentError(f"{label} file must not be a symbolic link")
    try:
        resolved = source.resolve(strict=True)
        if not resolved.is_file():
            raise DeploymentError(f"{label} file is not a regular file: {source}")
        payload = resolved.read_bytes()
        descriptor = os.open(
            destination,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o600,
        )
        try:
            os.write(descriptor, payload)
        finally:
            os.close(descriptor)
        destination.chmod(stat.S_IRUSR | stat.S_IWUSR)
    except DeploymentError:
        raise
    except (OSError, UnicodeError) as error:
        raise DeploymentError(f"could not copy {label} file: {error}") from error


def _manifest(path: Path) -> tuple[Path, str, str]:
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    try:
        resolved = candidate.resolve(strict=True)
        relative = resolved.relative_to(ROOT.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise DeploymentError("manifest must live under the pipeline checkout") from error
    if not resolved.is_file():
        raise DeploymentError(f"manifest is not a regular file: {resolved}")
    try:
        document = tomllib.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        raise DeploymentError(f"could not read run manifest {resolved}: {error}") from error
    pipeline = document.get("pipeline") if isinstance(document, dict) else None
    if not isinstance(pipeline, dict) or pipeline.get("kind") != "indoor":
        raise DeploymentError(
            "run manifest must declare [pipeline] kind = 'indoor'"
        )
    name = pipeline.get("name")
    if not isinstance(name, str) or _RUN_NAME.fullmatch(name) is None:
        raise DeploymentError("pipeline.name must use letters, digits, '_' or '-'")
    return resolved, str(pipeline["kind"]), name


def _run_id(name: str) -> str:
    if _RUN_NAME.fullmatch(name) is None:
        raise DeploymentError("run name must use letters, digits, '_' or '-'")
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{name}-{timestamp}"


def _worker_common(root: Path) -> dict[str, object]:
    return {
        "lock": LOCK_PATH,
        "deployment_root": str(root),
        "source_root": str(ROOT),
    }


def command_install(arguments: argparse.Namespace) -> int:
    _require_sources()
    root = _safe_root(arguments.root)
    _preflight(root, arguments.gpu, check_storage=True)
    runtime_format = _runtime_format()
    with tempfile.TemporaryDirectory(prefix="perpetua-local-secrets-") as temporary:
        secret_root = Path(temporary)
        hf = secret_root / "hf-token"
        _copy_secret(arguments.hf_token_file, hf, "Hugging Face token")
        provision = SimpleNamespace(
            **_worker_common(root),
            hf_token_file=hf,
            runtime_format=runtime_format,
        )
        remote_worker.provision(provision)
    return 0


def command_run(arguments: argparse.Namespace) -> int:
    _require_sources()
    root = _safe_root(arguments.root)
    _preflight(root, arguments.gpu, check_storage=False)
    manifest, kind, manifest_name = _manifest(arguments.manifest)
    name = arguments.name or manifest_name
    run_id = _run_id(name)
    run_root = Path("/data") / "runs" / kind / run_id
    worker = SimpleNamespace(
        **_worker_common(root),
        kind=kind,
        manifest=manifest.relative_to(ROOT.resolve(strict=True)),
        run_root=run_root,
        overrides=list(arguments.overrides),
        gpu=arguments.gpu,
    )
    result = remote_worker.run_pipeline(worker)
    print(f"run: {run_id}")
    print(f"output: {root / 'perpetua-data' / 'runs' / kind / run_id}")
    return int(result or 0)


def command_batch(arguments: argparse.Namespace) -> int:
    _require_sources()
    root = _safe_root(arguments.root)
    _preflight(root, arguments.gpu, check_storage=False)
    manifest, kind, manifest_name = _manifest(arguments.manifest)
    if kind != "indoor":
        raise DeploymentError("local batches require an indoor manifest")
    name = arguments.name or _run_id(manifest_name)
    worker = SimpleNamespace(
        **_worker_common(root),
        manifest=manifest.relative_to(ROOT.resolve(strict=True)),
        count=arguments.count,
        parallel=arguments.parallel,
        batch_name=name,
        gpu=arguments.gpu,
    )
    result = remote_worker.run_batch(worker)
    output = root / "perpetua-data" / "runs" / "perpetua-batches" / name
    print(f"batch: {name}")
    print(f"output: {output}")
    return int(result or 0)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    install = commands.add_parser("install", help="install and verify the local runtime")
    install.add_argument("--root", required=True, type=Path)
    install.add_argument("--hf-token-file", required=True, type=Path)
    install.add_argument("--gpu", required=True)
    install.set_defaults(function=command_install)

    run_command = commands.add_parser("run", help="run one local pipeline manifest")
    run_command.add_argument("--root", required=True, type=Path)
    run_command.add_argument("--manifest", required=True, type=Path)
    run_command.add_argument("--gpu", required=True)
    run_command.add_argument("--name")
    run_command.add_argument("--set", dest="overrides", action="append", default=[])
    run_command.set_defaults(function=command_run)

    batch = commands.add_parser("batch", help="run a staggered local indoor batch")
    batch.add_argument("--root", required=True, type=Path)
    batch.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "configs/runs/indoor/single-room-pointtracking-4actors-240.toml"
        ),
    )
    batch.add_argument("--gpu", required=True)
    batch.add_argument("--count", required=True, type=int)
    batch.add_argument("--parallel", default=5, type=int)
    batch.add_argument("--name")
    batch.set_defaults(function=command_batch)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    return int(arguments.function(arguments))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DeploymentError, FileNotFoundError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
