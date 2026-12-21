"""Portable static UV lookup caches for the one-time wardrobe classifier."""

from __future__ import annotations

import io
import json
import os
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_VIEW_COUNT = 3


@dataclass(frozen=True)
class WardrobeUvLookup:
    version: str
    uv_grid: np.ndarray
    visible: np.ndarray
    metadata: Mapping[str, Any]


def validate_uv_lookup(lookup: WardrobeUvLookup) -> None:
    """Validate cache shape, normalized coordinates, and canonical background."""

    if not isinstance(lookup.version, str) or not lookup.version:
        raise ValueError("lookup version must be a non-empty string")
    grid = np.asarray(lookup.uv_grid)
    visible = np.asarray(lookup.visible)
    if grid.ndim != 4 or grid.shape[0] != _VIEW_COUNT or grid.shape[-1] != 2:
        raise ValueError("lookup grid must have three views with shape (3, H, W, 2)")
    if grid.dtype != np.float32:
        raise ValueError("lookup grid dtype must be float32")
    if visible.shape != grid.shape[:3] or visible.dtype != bool:
        raise ValueError("lookup visibility mask must be bool with shape (3, H, W)")
    if not np.isfinite(grid).all():
        raise ValueError("lookup grid coordinates must be finite")
    if np.any(grid < 0.0) or np.any(grid > 1.0):
        raise ValueError("lookup grid coordinates must be normalized to [0, 1]")
    if not isinstance(lookup.metadata, Mapping):
        raise ValueError("lookup metadata must be a mapping")
    try:
        json.dumps(dict(lookup.metadata), sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise ValueError("lookup metadata must be JSON serializable") from error


def _npy_bytes(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.lib.format.write_array(stream, array, allow_pickle=False)
    return stream.getvalue()


def _zip_write(destination: Path, files: Mapping[str, bytes]) -> None:
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content in files.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def write_uv_lookup(path: str | Path, lookup: WardrobeUvLookup) -> None:
    """Atomically write deterministic lookup bytes for cross-process reuse."""

    validate_uv_lookup(lookup)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata.json": json.dumps(
            {"metadata": dict(lookup.metadata), "version": lookup.version},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        "uv_grid.npy": _npy_bytes(np.asarray(lookup.uv_grid)),
        "visible.npy": _npy_bytes(np.asarray(lookup.visible)),
    }
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        _zip_write(temporary, payload)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_uv_lookup(path: str | Path) -> WardrobeUvLookup:
    """Read a deterministic lookup cache and validate it before use."""

    try:
        with zipfile.ZipFile(Path(path)) as archive:
            document = json.loads(archive.read("metadata.json"))
            grid = np.load(io.BytesIO(archive.read("uv_grid.npy")), allow_pickle=False)
            visible = np.load(io.BytesIO(archive.read("visible.npy")), allow_pickle=False)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, json.JSONDecodeError) as error:
        raise ValueError(f"could not read UV lookup cache: {path}") from error
    lookup = WardrobeUvLookup(
        version=document.get("version"),
        uv_grid=grid,
        visible=visible,
        metadata=document.get("metadata"),
    )
    validate_uv_lookup(lookup)
    return lookup


__all__ = ["WardrobeUvLookup", "load_uv_lookup", "validate_uv_lookup", "write_uv_lookup"]
