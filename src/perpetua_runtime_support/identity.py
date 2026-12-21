"""Create and revalidate the strict bind-source runtime identity."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from .errors import RuntimeContractError
from .manifest import build_manifest_digest, load_build_manifest

RUNTIME_IDENTITY_SCHEMA_VERSION = 2
BUILD_MANIFEST_ENV = "PERPETUA_BUILD_MANIFEST"
IMAGE_DIGEST_ENV = "PERPETUA_IMAGE_DIGEST"
RUNTIME_ARTIFACT_FORMAT_ENV = "PERPETUA_RUNTIME_ARTIFACT_FORMAT"
RUNTIME_ARTIFACT_DIGEST_ENV = "PERPETUA_RUNTIME_ARTIFACT_DIGEST"
PIPELINE_SOURCE_ROOT_ENV = "PERPETUA_PIPELINE_SOURCE_ROOT"
INFINIGEN_SOURCE_ROOT_ENV = "PERPETUA_INFINIGEN_SOURCE_ROOT"
RUNTIME_IDENTITY_ENV = "PERPETUA_RUNTIME_IDENTITY"

DEFAULT_IMAGE_MANIFEST = "/opt/perpetua-runtime/build-manifest.json"
DEFAULT_PIPELINE_ROOT = "/workspace/perpetua"
DEFAULT_INFINIGEN_ROOT = "/workspace/perpetua/third_party/infinigen"
DEFAULT_RUNTIME_IDENTITY = "/run/perpetua/runtime-identity.json"

_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def _configured_path(environment: str, default: str) -> Path:
    value = os.environ.get(environment, default)
    if not value.strip():
        raise RuntimeContractError(f"{environment} must be a nonempty path")
    try:
        return Path(value).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise RuntimeContractError(f"{environment} path does not exist: {value}") from error


def image_manifest_path() -> Path:
    return _configured_path(BUILD_MANIFEST_ENV, DEFAULT_IMAGE_MANIFEST)


def runtime_identity_path(*, must_exist: bool = True) -> Path:
    value = os.environ.get(RUNTIME_IDENTITY_ENV, DEFAULT_RUNTIME_IDENTITY)
    if not value.strip():
        raise RuntimeContractError(f"{RUNTIME_IDENTITY_ENV} must be a nonempty path")
    path = Path(value).expanduser()
    if must_exist:
        try:
            return path.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise RuntimeContractError(
                f"{RUNTIME_IDENTITY_ENV} path does not exist: {value}"
            ) from error
    return path.resolve()


def _required_digest(environment: str) -> str:
    value = os.environ.get(environment, "").strip()
    if _DIGEST.fullmatch(value) is None:
        raise RuntimeContractError(f"{environment} must be sha256:<64 hex>")
    return value


def _source_record(value: Any, path: str) -> dict[str, str]:
    if not isinstance(value, dict) or frozenset(value) != {"commit"}:
        raise RuntimeContractError(f"{path} must contain only commit")
    commit = value["commit"]
    if not isinstance(commit, str) or _COMMIT.fullmatch(commit) is None:
        raise RuntimeContractError(f"{path}.commit must be one full 40-character commit")
    return {"commit": commit}


def _clean_commit(repository: Path) -> str:
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeContractError(f"could not inspect source repository {repository}") from error
    if status:
        raise RuntimeContractError(f"source repository has uncommitted tracked changes: {repository}")
    if _COMMIT.fullmatch(commit) is None:
        raise RuntimeContractError(f"source repository has invalid HEAD commit: {repository}")
    return commit


def validate_runtime_identity(document: Any) -> dict[str, Any]:
    """Validate the exact schema-v2 runtime identity; no legacy forms are accepted."""

    expected = {"schema_version", "image", "artifact", "sources"}
    if not isinstance(document, dict) or frozenset(document) != expected:
        actual = sorted(document) if isinstance(document, dict) else type(document).__name__
        raise RuntimeContractError(
            f"runtime identity fields must be {sorted(expected)}, got {actual}"
        )
    if document["schema_version"] != RUNTIME_IDENTITY_SCHEMA_VERSION:
        raise RuntimeContractError(
            f"runtime identity schema must equal {RUNTIME_IDENTITY_SCHEMA_VERSION}"
        )
    image = document["image"]
    if not isinstance(image, dict) or frozenset(image) != {
        "digest",
        "build_manifest_sha256",
        "runtime_spec_sha256",
    }:
        raise RuntimeContractError(
            "runtime identity image must contain digest, build_manifest_sha256, and runtime_spec_sha256"
        )
    image_digest = image["digest"]
    if not isinstance(image_digest, str) or _DIGEST.fullmatch(image_digest) is None:
        raise RuntimeContractError("runtime identity image.digest must be sha256:<64 hex>")
    for name in ("build_manifest_sha256", "runtime_spec_sha256"):
        value = image[name]
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise RuntimeContractError(
                f"runtime identity image.{name} must be 64 lowercase hexadecimal characters"
            )

    artifact = document["artifact"]
    if not isinstance(artifact, dict) or frozenset(artifact) != {"format", "digest"}:
        raise RuntimeContractError("runtime identity artifact must contain format and digest")
    artifact_format = artifact["format"]
    artifact_digest = artifact["digest"]
    if artifact_format not in ("docker", "sif", "sandbox"):
        raise RuntimeContractError(
            "runtime identity artifact.format must be docker, sif, or sandbox"
        )
    if not isinstance(artifact_digest, str) or _DIGEST.fullmatch(artifact_digest) is None:
        raise RuntimeContractError("runtime identity artifact.digest must be sha256:<64 hex>")
    if artifact_format == "docker" and artifact_digest != image_digest:
        raise RuntimeContractError(
            "Docker artifact digest must equal the source image digest"
        )

    source_values = document["sources"]
    if not isinstance(source_values, dict) or frozenset(source_values) != {
        "pipeline",
        "infinigen",
    }:
        raise RuntimeContractError(
            "runtime identity sources must contain only pipeline and infinigen"
        )
    sources = {
        name: _source_record(source_values[name], f"sources.{name}")
        for name in ("pipeline", "infinigen")
    }
    return {
        "schema_version": RUNTIME_IDENTITY_SCHEMA_VERSION,
        "image": {
            "digest": image_digest,
            "build_manifest_sha256": image["build_manifest_sha256"],
            "runtime_spec_sha256": image["runtime_spec_sha256"],
        },
        "artifact": {"format": artifact_format, "digest": artifact_digest},
        "sources": sources,
    }


def derive_runtime_identity() -> dict[str, Any]:
    """Record the runtime artifact and clean mounted source commits."""

    manifest = load_build_manifest(image_manifest_path())
    image_digest = _required_digest(IMAGE_DIGEST_ENV)
    artifact_format = os.environ.get(RUNTIME_ARTIFACT_FORMAT_ENV, "").strip()
    if artifact_format not in ("docker", "sif", "sandbox"):
        raise RuntimeContractError(
            f"{RUNTIME_ARTIFACT_FORMAT_ENV} must be docker, sif, or sandbox"
        )
    artifact_digest = _required_digest(RUNTIME_ARTIFACT_DIGEST_ENV)
    pipeline_root = _configured_path(PIPELINE_SOURCE_ROOT_ENV, DEFAULT_PIPELINE_ROOT)
    infinigen_root = _configured_path(INFINIGEN_SOURCE_ROOT_ENV, DEFAULT_INFINIGEN_ROOT)
    return validate_runtime_identity(
        {
            "schema_version": RUNTIME_IDENTITY_SCHEMA_VERSION,
            "image": {
                "digest": image_digest,
                "build_manifest_sha256": build_manifest_digest(manifest),
                "runtime_spec_sha256": manifest["runtime_spec_sha256"],
            },
            "artifact": {"format": artifact_format, "digest": artifact_digest},
            "sources": {
                "pipeline": {"commit": _clean_commit(pipeline_root)},
                "infinigen": {"commit": _clean_commit(infinigen_root)},
            },
        }
    )


def write_runtime_identity(path: str | Path | None = None) -> dict[str, Any]:
    """Atomically write the preflight-derived identity."""

    identity = derive_runtime_identity()
    target = runtime_identity_path(must_exist=False) if path is None else Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(
        json.dumps(identity, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    return identity


def load_runtime_identity_file(path: str | Path | None = None) -> dict[str, Any]:
    """Load the preflight identity without deriving or accepting a fallback."""

    resolved = runtime_identity_path() if path is None else Path(path).resolve(strict=True)
    try:
        document = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeContractError(
            f"could not read runtime identity {resolved}: {error}"
        ) from error
    return validate_runtime_identity(document)


def load_and_revalidate_runtime_identity(
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Load the preflight record and require current clean sources to match it."""

    recorded = load_runtime_identity_file(path)
    current = derive_runtime_identity()
    if current != recorded:
        raise RuntimeContractError(
            "current runtime image, artifact, or clean source commits differ from preflight identity"
        )
    return current


__all__ = [
    "DEFAULT_RUNTIME_IDENTITY",
    "BUILD_MANIFEST_ENV",
    "IMAGE_DIGEST_ENV",
    "INFINIGEN_SOURCE_ROOT_ENV",
    "PIPELINE_SOURCE_ROOT_ENV",
    "RUNTIME_ARTIFACT_DIGEST_ENV",
    "RUNTIME_ARTIFACT_FORMAT_ENV",
    "RUNTIME_IDENTITY_ENV",
    "RUNTIME_IDENTITY_SCHEMA_VERSION",
    "derive_runtime_identity",
    "image_manifest_path",
    "load_and_revalidate_runtime_identity",
    "load_runtime_identity_file",
    "runtime_identity_path",
    "validate_runtime_identity",
    "write_runtime_identity",
]
