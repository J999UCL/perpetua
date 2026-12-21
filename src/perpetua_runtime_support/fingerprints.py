"""Canonical content fingerprints for image-coupled Git-tree inputs."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Mapping

from .errors import RuntimeContractError
from .manifest import canonical_runtime_spec_digest

SourceKind = Literal["pipeline", "infinigen"]

_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FINGERPRINT_DOMAIN = b"perpetua-runtime-git-tree-v1\0"

_RUNTIME_SUPPORT_FILES = frozenset(
    {
        "Dockerfile",
        "runtime/runtime-lock.toml",
        "scripts/blender_runtime_smoke.py",
        "scripts/build_runtime_image.py",
        "scripts/check_runtime_dependencies.py",
        "scripts/container-dev-entrypoint.sh",
        "scripts/docker-dev-entrypoint.sh",
        "scripts/partition_hashed_requirements.py",
        "scripts/singularity-dev-entrypoint.sh",
        "scripts/write_build_manifest.py",
    }
)
_RUNTIME_SUPPORT_PREFIXES = ("runtime/patches/", "src/perpetua_runtime_support/")
_PYTHON_LOCK_FILES = frozenset(
    {"pyproject.toml", "runtime/python-requirements.lock"}
)

_INFINIGEN_BUILD_FILES = frozenset(
    {
        ".gitmodules",
        "MANIFEST.in",
        "Makefile",
        "pyproject.toml",
        "scripts/install/compile_terrain.sh",
        "setup.py",
    }
)
_INFINIGEN_NATIVE_PREFIXES = (
    "src/infinigen/assets/utils/geometry/cpp_utils/",
    "src/infinigen/terrain/marching_cubes/",
    "src/infinigen/terrain/source/",
)
_INFINIGEN_NATIVE_GITLINKS = frozenset(
    {
        "src/infinigen/OcMesher",
        "src/infinigen/datagen/customgt/dependencies/glm",
        "src/infinigen/infinigen_gpl",
    }
)

_KIMODO_BUILD_FILES = frozenset(
    {
        "pyproject.toml",
        "setup.py",
    }
)
_KIMODO_PREFIXES = ("kimodo/", "MotionCorrection/")


@dataclass(frozen=True)
class _TreeEntry:
    mode: bytes
    object_type: bytes
    object_id: bytes
    path: str
    raw_path: bytes


def _git(repository: Path, *arguments: str) -> bytes:
    environment = os.environ.copy()
    environment["GIT_OPTIONAL_LOCKS"] = "0"
    environment["LC_ALL"] = "C"
    completed = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=False,
        capture_output=True,
        env=environment,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        if not message:
            message = completed.stdout.decode("utf-8", errors="replace").strip()
        raise RuntimeContractError(
            f"git {' '.join(arguments)} failed in {repository}: {message or 'no diagnostic'}"
        )
    return completed.stdout


def _repository_root(repository: str | Path) -> Path:
    try:
        resolved = Path(repository).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise RuntimeContractError(f"source repository does not exist: {repository}") from error
    if not resolved.is_dir():
        raise RuntimeContractError(f"source repository is not a directory: {resolved}")
    output = _git(resolved, "rev-parse", "--show-toplevel")
    try:
        actual = Path(output.decode("utf-8").strip()).resolve(strict=True)
    except (OSError, RuntimeError, UnicodeError) as error:
        raise RuntimeContractError(f"could not resolve Git root for {resolved}") from error
    if actual != resolved:
        raise RuntimeContractError(
            f"source path must be the exact Git root; expected {actual}, got {resolved}"
        )
    return resolved


def _resolve_commit(repository: Path, revision: str, label: str) -> str:
    if _COMMIT.fullmatch(revision) is None:
        raise RuntimeContractError(f"{label} must be one full 40-character commit")
    output = _git(repository, "rev-parse", "--verify", f"{revision}^{{commit}}")
    try:
        commit = output.decode("ascii").strip()
    except UnicodeError as error:
        raise RuntimeContractError(f"{label} did not resolve to an ASCII commit") from error
    if _COMMIT.fullmatch(commit) is None:
        raise RuntimeContractError(
            f"{label} did not resolve to one full 40-character commit"
        )
    return commit


def _head(repository: Path) -> str:
    output = _git(repository, "rev-parse", "--verify", "HEAD^{commit}")
    try:
        commit = output.decode("ascii").strip()
    except UnicodeError as error:
        raise RuntimeContractError("HEAD did not resolve to an ASCII commit") from error
    if _COMMIT.fullmatch(commit) is None:
        raise RuntimeContractError("HEAD did not resolve to one full 40-character commit")
    return commit


def _require_clean(repository: Path) -> None:
    status = _git(
        repository,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--ignore-submodules=none",
    )
    if status:
        raise RuntimeContractError(
            f"source repository must be clean, including untracked files and submodules: {repository}"
        )


def _require_clean_initialized_submodules(repository: Path) -> None:
    output = _git(repository, "submodule", "status", "--recursive")
    for line in output.splitlines():
        if not line or line[:1] != b" ":
            raise RuntimeContractError(
                "Infinigen submodules must be recursively initialized at their recorded commits"
            )


def _tree_entries(repository: Path, commit: str) -> tuple[_TreeEntry, ...]:
    output = _git(repository, "ls-tree", "-r", "-z", "--full-tree", commit)
    entries: list[_TreeEntry] = []
    for record in output.split(b"\0"):
        if not record:
            continue
        metadata, separator, raw_path = record.partition(b"\t")
        fields = metadata.split(b" ")
        if not separator or len(fields) != 3:
            raise RuntimeContractError("Git returned a malformed tree entry")
        mode, object_type, object_id = fields
        if object_type not in (b"blob", b"commit"):
            raise RuntimeContractError(
                f"unsupported Git tree object type {object_type!r}"
            )
        try:
            path = raw_path.decode("utf-8")
        except UnicodeError as error:
            raise RuntimeContractError("selected Git paths must be valid UTF-8") from error
        entries.append(_TreeEntry(mode, object_type, object_id, path, raw_path))
    return tuple(sorted(entries, key=lambda entry: entry.raw_path))


def _write_field(digest: "hashlib._Hash", value: bytes) -> None:
    digest.update(len(value).to_bytes(8, "big"))
    digest.update(value)


def _selected_fingerprint(
    entries: tuple[_TreeEntry, ...],
    selector: Callable[[_TreeEntry], bool],
    *,
    label: str,
    required_paths: frozenset[str],
) -> str:
    selected = tuple(entry for entry in entries if selector(entry))
    present = frozenset(entry.path for entry in selected)
    missing = sorted(required_paths - present)
    if missing:
        raise RuntimeContractError(
            f"{label} fingerprint is missing required Git-tree paths: {', '.join(missing)}"
        )
    if not selected:
        raise RuntimeContractError(f"{label} fingerprint selected no Git-tree entries")
    digest = hashlib.sha256(_FINGERPRINT_DOMAIN)
    for entry in selected:
        for field in (entry.mode, entry.object_type, entry.object_id, entry.raw_path):
            _write_field(digest, field)
    return digest.hexdigest()


def _pipeline_fingerprints(entries: tuple[_TreeEntry, ...]) -> dict[str, str]:
    runtime_support = _selected_fingerprint(
        entries,
        lambda entry: entry.path in _RUNTIME_SUPPORT_FILES
        or entry.path.startswith(_RUNTIME_SUPPORT_PREFIXES),
        label="runtime support",
        required_paths=_RUNTIME_SUPPORT_FILES,
    )
    python_lock = _selected_fingerprint(
        entries,
        lambda entry: entry.path in _PYTHON_LOCK_FILES,
        label="Python lock",
        required_paths=_PYTHON_LOCK_FILES,
    )
    return {
        "runtime_support_sha256": runtime_support,
        "python_lock_sha256": python_lock,
    }


def _infinigen_fingerprints(entries: tuple[_TreeEntry, ...]) -> dict[str, str]:
    required = _INFINIGEN_BUILD_FILES | _INFINIGEN_NATIVE_GITLINKS
    value = _selected_fingerprint(
        entries,
        lambda entry: entry.path in required
        or entry.path.startswith(_INFINIGEN_NATIVE_PREFIXES),
        label="Infinigen native input",
        required_paths=required,
    )
    return {"infinigen_native_sha256": value}


def _kimodo_fingerprints(entries: tuple[_TreeEntry, ...]) -> dict[str, str]:
    value = _selected_fingerprint(
        entries,
        lambda entry: entry.path in _KIMODO_BUILD_FILES
        or entry.path.startswith(_KIMODO_PREFIXES),
        label="Kimodo input",
        required_paths=_KIMODO_BUILD_FILES,
    )
    return {"kimodo_input_sha256": value}


def _fingerprints_at_commit(
    repository: Path, commit: str, kind: Literal["pipeline", "infinigen", "kimodo"]
) -> dict[str, str]:
    entries = _tree_entries(repository, commit)
    if kind == "pipeline":
        return _pipeline_fingerprints(entries)
    if kind == "infinigen":
        return _infinigen_fingerprints(entries)
    return _kimodo_fingerprints(entries)


def _inspect_repository(
    repository: str | Path,
    *,
    kind: Literal["pipeline", "infinigen", "kimodo"],
    target_commit: str | None,
) -> tuple[str, dict[str, str]]:
    root = _repository_root(repository)
    head_before = _head(root)
    _require_clean(root)
    if kind == "infinigen":
        _require_clean_initialized_submodules(root)
    commit = (
        head_before
        if target_commit is None
        else _resolve_commit(root, target_commit, "target_commit")
    )
    fingerprints = _fingerprints_at_commit(root, commit, kind)
    _require_clean(root)
    if kind == "infinigen":
        _require_clean_initialized_submodules(root)
    head_after = _head(root)
    if head_after != head_before:
        raise RuntimeContractError(
            f"source repository HEAD changed during inspection: {root}"
        )
    return commit, fingerprints


def _validate_expected_digests(
    expected_digests: Mapping[str, str], *, kind: SourceKind
) -> dict[str, str]:
    fields = (
        frozenset({"runtime_support_sha256", "python_lock_sha256"})
        if kind == "pipeline"
        else frozenset({"infinigen_native_sha256"})
    )
    if not isinstance(expected_digests, Mapping) or frozenset(expected_digests) != fields:
        actual = (
            sorted(expected_digests)
            if isinstance(expected_digests, Mapping)
            else type(expected_digests).__name__
        )
        raise RuntimeContractError(
            f"{kind} expected digest fields must be {sorted(fields)}, got {actual}"
        )
    normalized: dict[str, str] = {}
    for name in sorted(fields):
        value = expected_digests[name]
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise RuntimeContractError(
                f"{kind} expected digest {name} must be 64 lowercase hexadecimal characters"
            )
        normalized[name] = value
    return normalized


def inspect_source_contract(
    repository: str | Path,
    *,
    expected_digests: Mapping[str, str],
    target_commit: str | None = None,
    kind: SourceKind,
) -> dict[str, object]:
    """Validate one mounted or prospective source against image input digests."""

    if kind not in ("pipeline", "infinigen"):
        raise RuntimeContractError(
            f"source kind must be pipeline or infinigen, got {kind!r}"
        )
    expected = _validate_expected_digests(expected_digests, kind=kind)
    commit, actual = _inspect_repository(
        repository, kind=kind, target_commit=target_commit
    )
    mismatched = sorted(name for name in expected if actual[name] != expected[name])
    if mismatched:
        details = ", ".join(
            f"{name}: expected {expected[name]}, found {actual[name]}"
            for name in mismatched
        )
        raise RuntimeContractError(
            f"{kind} source does not match the image content contract: {details}"
        )
    return {"commit": commit, "fingerprints": actual}


def compute_image_contract(
    pipeline_root: str | Path,
    infinigen_root: str | Path,
    kimodo_root: str | Path,
    revisions: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Compute the four build inputs and their canonical runtime-spec digest."""

    revisions = {} if revisions is None else dict(revisions)
    if frozenset(revisions) - {"pipeline", "infinigen", "kimodo"}:
        raise RuntimeContractError(
            f"unknown image-contract revision keys: {sorted(frozenset(revisions) - {'pipeline', 'infinigen', 'kimodo'})}"
        )
    _pipeline_commit, pipeline = _inspect_repository(
        pipeline_root, kind="pipeline", target_commit=revisions.get("pipeline")
    )
    _infinigen_commit, infinigen = _inspect_repository(
        infinigen_root, kind="infinigen", target_commit=revisions.get("infinigen")
    )
    _kimodo_commit, kimodo = _inspect_repository(
        kimodo_root, kind="kimodo", target_commit=revisions.get("kimodo")
    )
    inputs = {**pipeline, **infinigen, **kimodo}
    return {
        "runtime_spec_sha256": canonical_runtime_spec_digest(inputs),
        "inputs": inputs,
    }


__all__ = ["SourceKind", "compute_image_contract", "inspect_source_contract"]
