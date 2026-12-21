"""Application-facing wrappers for the image-owned source content contract."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Mapping

from perpetua_runtime_support.errors import RuntimeContractError
from perpetua_runtime_support.fingerprints import inspect_source_contract as _inspect

SourceKind = Literal["pipeline", "infinigen"]
SourceCompatibilityError = RuntimeContractError


def inspect_source_contract(
    repository: str | Path,
    *,
    expected_digests: Mapping[str, str],
    target_commit: str | None = None,
    kind: SourceKind,
) -> dict[str, object]:
    """Require a clean, stable checkout matching image-coupled fingerprints."""

    return _inspect(
        repository,
        expected_digests=expected_digests,
        target_commit=target_commit,
        kind=kind,
    )


__all__ = [
    "SourceCompatibilityError",
    "SourceKind",
    "inspect_source_contract",
]
