"""Materialize and verify the exact offline Kimodo model layout inside the SIF."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from .huggingface import HuggingFaceModelSpec
from .integrity import sha256_stream
from .lock import load_deployment_lock
from .process import DeploymentError, atomic_write

_MANIFEST_NAME = ".perpetua-snapshot.json"
_RESOLVED_MANIFEST = "resolved-models.json"


def _publish(temporary: Path, destination: Path) -> None:
    try:
        os.rename(temporary, destination)
    except FileExistsError:
        if not destination.exists():
            raise


def _safe_files(root: Path) -> tuple[Path, ...]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if relative.parts[:2] == (".cache", "huggingface"):
            continue
        if path.is_symlink():
            raise DeploymentError(f"model snapshot contains a symbolic link: {path}")
        if relative.as_posix() == _MANIFEST_NAME:
            if not path.is_file():
                raise DeploymentError(
                    f"model snapshot contains a non-regular entry: {path}"
                )
            continue
        if path.is_file():
            files.append(path)
        elif not path.is_dir():
            raise DeploymentError(
                f"model snapshot contains a non-regular entry: {path}"
            )
    return tuple(files)


def _file_record(path: Path, root: Path) -> dict[str, object]:
    with path.open("rb") as stream:
        size, sha256 = sha256_stream(stream)
    return {"path": path.relative_to(root).as_posix(), "bytes": size, "sha256": sha256}


def _snapshot_manifest(spec: HuggingFaceModelSpec, root: Path) -> dict[str, object]:
    records = [_file_record(path, root) for path in _safe_files(root)]
    total = sum(int(record["bytes"]) for record in records)
    if total != spec.selected_bytes:
        raise DeploymentError(
            f"{spec.repo_id} selected snapshot size mismatch: "
            f"expected {spec.selected_bytes}, observed {total}"
        )
    return {
        "schema_version": 1,
        "repo_id": spec.repo_id,
        "revision": spec.revision,
        "selected_bytes": spec.selected_bytes,
        "files": records,
    }


def _verify_snapshot(spec: HuggingFaceModelSpec, root: Path) -> dict[str, object]:
    manifest_path = root / _MANIFEST_NAME
    try:
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DeploymentError(
            f"could not read snapshot manifest {manifest_path}: {error}"
        ) from error
    observed = _snapshot_manifest(spec, root)
    if observed != expected:
        raise DeploymentError(
            f"local snapshot differs from its verified manifest: {spec.repo_id}"
        )
    return observed


def _remote_files(
    api: Any, spec: HuggingFaceModelSpec, token: str
) -> tuple[tuple[str, int], ...]:
    info = api.model_info(
        spec.repo_id,
        revision=spec.revision,
        files_metadata=True,
        token=token,
    )
    sha = getattr(info, "sha", None)
    if sha != spec.revision:
        raise DeploymentError(
            f"Hugging Face resolved {spec.repo_id} to {sha!r}, not {spec.revision}"
        )
    selected: list[tuple[str, int]] = []
    for sibling in getattr(info, "siblings", ()):
        name = getattr(sibling, "rfilename", None)
        size = getattr(sibling, "size", None)
        if not isinstance(name, str) or not isinstance(size, int) or size < 0:
            raise DeploymentError(
                f"Hugging Face returned malformed file metadata for {spec.repo_id}"
            )
        if spec.selects(name):
            selected.append((name, size))
    if not selected or len({name for name, _ in selected}) != len(selected):
        raise DeploymentError(
            f"Hugging Face returned an empty or duplicate selection for {spec.repo_id}"
        )
    total = sum(size for _, size in selected)
    if total != spec.selected_bytes:
        raise DeploymentError(
            f"Hugging Face metadata size changed for {spec.repo_id}: "
            f"expected {spec.selected_bytes}, observed {total}"
        )
    return tuple(sorted(selected))


def _download_snapshot(
    spec: HuggingFaceModelSpec,
    destination: Path,
    *,
    token: str,
) -> dict[str, object]:
    if destination.exists():
        return _verify_snapshot(spec, destination)
    from huggingface_hub import HfApi, snapshot_download

    expected_files = _remote_files(HfApi(), spec, token)
    temporary = destination.with_name(f".{destination.name}.partial.{os.getpid()}")
    if temporary.exists():
        raise DeploymentError(f"snapshot staging path already exists: {temporary}")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            **spec.snapshot_download_kwargs(),
            local_dir=temporary,
            token=token,
        )
        actual_files = tuple(
            sorted(
                (path.relative_to(temporary).as_posix(), path.stat().st_size)
                for path in _safe_files(temporary)
            )
        )
        if actual_files != expected_files:
            raise DeploymentError(
                f"downloaded file set differs from Hugging Face metadata: {spec.repo_id}"
            )
        manifest = _snapshot_manifest(spec, temporary)
        atomic_write(
            temporary / _MANIFEST_NAME,
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
        )
        snapshot_download(
            **spec.snapshot_download_kwargs(local_files_only=True),
            local_dir=temporary,
        )
        _publish(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return _verify_snapshot(spec, destination)


def _copy_hardlinked(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        copy_function=os.link,
        ignore=shutil.ignore_patterns(_MANIFEST_NAME, ".cache"),
    )


def _rewrite_adapter(path: Path, base_model: str) -> str:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DeploymentError(
            f"could not read adapter config {path}: {error}"
        ) from error
    if not isinstance(document, dict) or document.get("base_model_name_or_path") != (
        "meta-llama/Meta-Llama-3-8B-Instruct"
    ):
        raise DeploymentError(f"adapter config has an unexpected base model: {path}")
    document["base_model_name_or_path"] = base_model
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    atomic_write(path, payload)
    return hashlib.sha256(payload).hexdigest()


def model_set_id(specs: Iterable[HuggingFaceModelSpec]) -> str:
    document = [
        {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "include": list(spec.include),
            "exclude": list(spec.exclude),
        }
        for spec in specs
    ]
    payload = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _resolved_manifest(
    root: Path, specs: tuple[HuggingFaceModelSpec, ...]
) -> dict[str, object]:
    data_root = root.parents[2]
    resolved_root = data_root / "models" / "resolved" / model_set_id(specs)
    files = [
        _file_record(path, root)
        for path in _safe_files(root)
        if path.name != _RESOLVED_MANIFEST
    ]
    adapter_hashes = {}
    for repo_id in (
        "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
        "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
    ):
        adapter = root / "text-encoders" / repo_id / "adapter_config.json"
        with adapter.open("rb") as stream:
            _, adapter_hashes[repo_id] = sha256_stream(stream)
    return {
        "schema_version": 1,
        "model_set_id": model_set_id(specs),
        "checkpoint_dir": str(resolved_root / "checkpoints"),
        "text_encoders_dir": str(resolved_root / "text-encoders"),
        "adapter_config_sha256": adapter_hashes,
        "files": files,
    }


def _verify_resolved(
    root: Path, specs: tuple[HuggingFaceModelSpec, ...]
) -> dict[str, object]:
    try:
        expected = json.loads((root / _RESOLVED_MANIFEST).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DeploymentError(
            f"could not read resolved-model manifest: {error}"
        ) from error
    observed = _resolved_manifest(root, specs)
    if observed != expected:
        raise DeploymentError("resolved model tree differs from its verified manifest")
    return observed


def _build_resolved(
    data_root: Path,
    specs: tuple[HuggingFaceModelSpec, ...],
    snapshots: dict[str, Path],
) -> dict[str, object]:
    resolved_id = model_set_id(specs)
    destination = data_root / "models" / "resolved" / resolved_id
    if destination.exists():
        return _verify_resolved(destination, specs)
    temporary = destination.with_name(f".{destination.name}.partial.{os.getpid()}")
    if temporary.exists():
        raise DeploymentError(
            f"resolved-model staging path already exists: {temporary}"
        )
    try:
        checkpoint = temporary / "checkpoints" / "Kimodo-SMPLX-RP-v1"
        _copy_hardlinked(snapshots["nvidia/Kimodo-SMPLX-RP-v1"], checkpoint)
        text_root = temporary / "text-encoders"
        for repo_id in (
            "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
            "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
            "meta-llama/Meta-Llama-3-8B-Instruct",
        ):
            _copy_hardlinked(snapshots[repo_id], text_root / repo_id)
        llama_path = str(
            data_root
            / "models"
            / "resolved"
            / resolved_id
            / "text-encoders/meta-llama/Meta-Llama-3-8B-Instruct"
        )
        for repo_id in (
            "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
            "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
        ):
            _rewrite_adapter(text_root / repo_id / "adapter_config.json", llama_path)
        manifest = _resolved_manifest(temporary, specs)
        atomic_write(
            temporary / _RESOLVED_MANIFEST,
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
        )
        temporary.parent.mkdir(parents=True, exist_ok=True)
        _publish(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return _verify_resolved(destination, specs)


def materialize(
    lock_path: Path, data_root: Path, token_file: Path
) -> dict[str, object]:
    lock = load_deployment_lock(lock_path).require_provisionable()
    try:
        token = token_file.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise DeploymentError(
            f"could not read Hugging Face token file: {error}"
        ) from error
    if not token or any(character.isspace() for character in token):
        raise DeploymentError("Hugging Face token file is empty or malformed")
    snapshots: dict[str, Path] = {}
    manifests: dict[str, object] = {}
    for spec in lock.huggingface_models:
        destination = data_root / "models" / "snapshots" / spec.repo_id / spec.revision
        manifests[spec.repo_id] = _download_snapshot(spec, destination, token=token)
        snapshots[spec.repo_id] = destination
    resolved = _build_resolved(data_root, lock.huggingface_models, snapshots)
    return {"snapshots": manifests, "resolved": resolved}


def verify(lock_path: Path, data_root: Path) -> dict[str, object]:
    lock = load_deployment_lock(lock_path).require_provisionable()
    manifests = {}
    snapshots: dict[str, Path] = {}
    for spec in lock.huggingface_models:
        destination = data_root / "models" / "snapshots" / spec.repo_id / spec.revision
        manifests[spec.repo_id] = _verify_snapshot(spec, destination)
        snapshots[spec.repo_id] = destination
    resolved = _verify_resolved(
        data_root / "models" / "resolved" / model_set_id(lock.huggingface_models),
        lock.huggingface_models,
    )
    return {"snapshots": manifests, "resolved": resolved}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("materialize", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--lock", type=Path, required=True)
        command.add_argument("--data-root", type=Path, required=True)
        if name == "materialize":
            command.add_argument("--token-file", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.command == "materialize":
        result = materialize(arguments.lock, arguments.data_root, arguments.token_file)
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        result = verify(arguments.lock, arguments.data_root)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DeploymentError, FileNotFoundError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
