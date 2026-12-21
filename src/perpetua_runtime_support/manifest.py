"""Strict schema-v2 validation for the image build manifest."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

from .errors import RuntimeContractError

BUILD_MANIFEST_SCHEMA_VERSION = 2
INPUT_FIELDS = frozenset(
    {
        "runtime_support_sha256",
        "python_lock_sha256",
        "infinigen_native_sha256",
        "kimodo_input_sha256",
    }
)
RUNTIME_FIELDS = frozenset(
    {"python", "blender", "blender_python", "cuda", "warp", "pytorch"}
)
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _nonempty_string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeContractError(f"{path} must be a nonempty string")
    return value.strip()


def _sha256(value: Any, path: str) -> str:
    normalized = _nonempty_string(value, path)
    if _SHA256.fullmatch(normalized) is None:
        raise RuntimeContractError(f"{path} must be 64 lowercase hexadecimal characters")
    return normalized


def canonical_runtime_spec_digest(inputs: Mapping[str, str]) -> str:
    """Hash the exact four input fingerprints in canonical JSON form."""

    if not isinstance(inputs, Mapping) or frozenset(inputs) != INPUT_FIELDS:
        actual = sorted(inputs) if isinstance(inputs, Mapping) else type(inputs).__name__
        raise RuntimeContractError(
            f"runtime input fields must be {sorted(INPUT_FIELDS)}, got {actual}"
        )
    normalized = {name: _sha256(inputs[name], f"inputs.{name}") for name in sorted(INPUT_FIELDS)}
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_build_manifest(document: Any) -> dict[str, Any]:
    """Return a normalized manifest after exact, fail-closed validation."""

    expected = {"schema_version", "runtime_spec_sha256", "inputs", "runtime"}
    if not isinstance(document, dict) or frozenset(document) != expected:
        actual = sorted(document) if isinstance(document, dict) else type(document).__name__
        raise RuntimeContractError(
            f"build manifest fields must be {sorted(expected)}, got {actual}"
        )
    if document["schema_version"] != BUILD_MANIFEST_SCHEMA_VERSION:
        raise RuntimeContractError(
            f"build manifest schema must equal {BUILD_MANIFEST_SCHEMA_VERSION}"
        )

    input_values = document["inputs"]
    if not isinstance(input_values, dict) or frozenset(input_values) != INPUT_FIELDS:
        actual = (
            sorted(input_values)
            if isinstance(input_values, dict)
            else type(input_values).__name__
        )
        raise RuntimeContractError(
            f"build manifest input fields must be {sorted(INPUT_FIELDS)}, got {actual}"
        )
    inputs = {
        name: _sha256(input_values[name], f"inputs.{name}")
        for name in sorted(INPUT_FIELDS)
    }
    runtime_spec_sha256 = _sha256(
        document["runtime_spec_sha256"], "runtime_spec_sha256"
    )
    expected_spec = canonical_runtime_spec_digest(inputs)
    if runtime_spec_sha256 != expected_spec:
        raise RuntimeContractError(
            "runtime_spec_sha256 does not match the canonical runtime inputs"
        )

    runtime_values = document["runtime"]
    if not isinstance(runtime_values, dict) or frozenset(runtime_values) != RUNTIME_FIELDS:
        actual = (
            sorted(runtime_values)
            if isinstance(runtime_values, dict)
            else type(runtime_values).__name__
        )
        raise RuntimeContractError(
            f"build manifest runtime fields must be {sorted(RUNTIME_FIELDS)}, got {actual}"
        )
    runtime = {
        name: _nonempty_string(runtime_values[name], f"runtime.{name}")
        for name in sorted(RUNTIME_FIELDS)
    }
    return {
        "schema_version": BUILD_MANIFEST_SCHEMA_VERSION,
        "runtime_spec_sha256": runtime_spec_sha256,
        "inputs": inputs,
        "runtime": runtime,
    }


def build_manifest_digest(document: Mapping[str, Any]) -> str:
    """Return the SHA256 of one canonical, validated manifest."""

    validated = validate_build_manifest(json.loads(json.dumps(document)))
    payload = json.dumps(validated, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_build_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate an image manifest from an explicit path."""

    resolved = Path(path).expanduser().resolve(strict=True)
    try:
        document = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeContractError(
            f"could not read build manifest {resolved}: {error}"
        ) from error
    return validate_build_manifest(document)


__all__ = [
    "BUILD_MANIFEST_SCHEMA_VERSION",
    "INPUT_FIELDS",
    "RUNTIME_FIELDS",
    "build_manifest_digest",
    "canonical_runtime_spec_digest",
    "load_build_manifest",
    "validate_build_manifest",
]
