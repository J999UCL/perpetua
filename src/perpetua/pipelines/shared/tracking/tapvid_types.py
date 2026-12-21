# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Shared TAPVid array contracts, query selection, and validated value types."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

QUERY_SELECTION_SEED = 42

ROOT_ARRAY_FILES = frozenset({"tracks_xyz.npy", "queries_xytv.npy"})
VIEW_ARRAY_FILES = frozenset(
    {
        "images_jpeg_bytes.npy",
        "intrinsics.npy",
        "extrinsics_w2c.npy",
        "visibility.npy",
        "depth.npy",
        "foreground_mask.npy",
    }
)
FORBIDDEN_RAW_SUFFIXES = frozenset({".mp4", ".mov", ".avi", ".npz", ".exr"})
FORBIDDEN_RAW_NAME_TOKENS = frozenset({"overlay", "trajectory", "trajectories"})

Float32Array = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


__all__ = [
    "FORBIDDEN_RAW_NAME_TOKENS",
    "FORBIDDEN_RAW_SUFFIXES",
    "QUERY_SELECTION_SEED",
    "ROOT_ARRAY_FILES",
    "TAPVidSequenceInfo",
    "TAPVidValidationError",
    "TAPVidView",
    "VIEW_ARRAY_FILES",
    "select_queries_xytv",
]


class TAPVidValidationError(ValueError):
    """Raised when data does not satisfy the strict raw TAPVid contract."""


@dataclass(frozen=True)
class TAPVidView:
    """Inputs for one view, consumed and persisted before the next view."""

    jpeg_paths: Iterable[str | Path]
    intrinsics: np.ndarray
    extrinsics_w2c: np.ndarray
    visibility: np.ndarray
    depth: Any
    foreground_mask: Any


@dataclass(frozen=True)
class TAPVidSequenceInfo:
    """Validated dimensions of a raw TAPVid sequence."""

    path: Path
    frame_count: int
    point_count: int
    view_count: int
    width: int
    height: int


def _integer(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _image_size(value: object) -> tuple[int, int]:
    if isinstance(value, (str, bytes)):
        raise TypeError("image_size must be a (width, height) pair")
    try:
        width, height = value  # type: ignore[misc]
    except (TypeError, ValueError) as exc:
        raise TypeError("image_size must be a (width, height) pair") from exc
    return _integer(width, "image width"), _integer(height, "image height")


def _require_ndarray(
    value: object,
    name: str,
    *,
    dtype: np.dtype[Any] | type[Any],
    shape: tuple[int, ...] | None = None,
    ndim: int | None = None,
) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array")
    expected_dtype = np.dtype(dtype)
    if value.dtype != expected_dtype:
        raise TypeError(f"{name} must have dtype {expected_dtype}; got {value.dtype}")
    if shape is not None and value.shape != shape:
        raise TAPVidValidationError(
            f"{name} must have shape {shape}; got {value.shape}"
        )
    if ndim is not None and value.ndim != ndim:
        raise TAPVidValidationError(f"{name} must be {ndim}D; got {value.ndim}D")
    return value


def _require_finite_by_frame(array: np.ndarray, name: str) -> None:
    if array.ndim == 0:
        chunks: Iterable[np.ndarray] = (array,)
    else:
        chunks = (array[index] for index in range(array.shape[0]))
    for index, chunk in enumerate(chunks):
        if not np.isfinite(chunk).all():
            raise TAPVidValidationError(
                f"{name} contains non-finite values in frame/chunk {index}"
            )


def _validate_tracks(tracks_xyz: object) -> tuple[np.ndarray, int, int]:
    tracks = _require_ndarray(tracks_xyz, "tracks_xyz", dtype=np.float32, ndim=3)
    if tracks.shape[0] == 0 or tracks.shape[2] != 3:
        raise TAPVidValidationError(
            "tracks_xyz must have shape (frames, points, 3) with at least one frame; "
            f"got {tracks.shape}"
        )
    _require_finite_by_frame(tracks, "tracks_xyz")
    return tracks, tracks.shape[0], tracks.shape[1]


def _validate_intrinsics(intrinsics: object, label: str) -> np.ndarray:
    array = _require_ndarray(
        intrinsics, f"{label} intrinsics", dtype=np.float32, shape=(4,)
    )
    if not np.isfinite(array).all():
        raise TAPVidValidationError(f"{label} intrinsics must be finite")
    if array[0] <= 0.0 or array[1] <= 0.0:
        raise TAPVidValidationError(f"{label} focal lengths must be positive")
    return array


def _validate_extrinsics(
    extrinsics_w2c: object, frame_count: int, label: str
) -> np.ndarray:
    array = _require_ndarray(
        extrinsics_w2c,
        f"{label} extrinsics_w2c",
        dtype=np.float32,
        shape=(frame_count, 4, 4),
    )
    expected_last_row = np.array([0.0, 0.0, 0.0, 1.0])
    for frame_index in range(frame_count):
        matrix = array[frame_index]
        if not np.isfinite(matrix).all():
            raise TAPVidValidationError(
                f"{label} extrinsics_w2c is non-finite at frame {frame_index}"
            )
        if not np.allclose(matrix[3], expected_last_row, rtol=0.0, atol=1e-5):
            raise TAPVidValidationError(
                f"{label} extrinsics_w2c has an invalid homogeneous row at "
                f"frame {frame_index}"
            )
    return array


def _validate_visibility(
    visibility: object, frame_count: int, point_count: int, label: str
) -> np.ndarray:
    return _require_ndarray(
        visibility,
        f"{label} visibility",
        dtype=np.bool_,
        shape=(frame_count, point_count),
    )


def select_queries_xytv(
    projected_xy: np.ndarray,
    visibility: np.ndarray,
    *,
    seed: int = QUERY_SELECTION_SEED,
    image_size: tuple[int, int] | None = None,
) -> Float32Array:
    """Select one visible ``(view, frame)`` pair per track deterministically."""

    visible = _require_ndarray(visibility, "visibility", dtype=np.bool_, ndim=3)
    if visible.shape[0] == 0 or visible.shape[1] == 0:
        raise TAPVidValidationError(
            "visibility must have non-empty shape (views, frames, points)"
        )
    if not isinstance(projected_xy, np.ndarray) or projected_xy.dtype.kind != "f":
        raise TypeError("projected_xy must be a floating-point numpy array")
    expected_projection_shape = (*visible.shape, 2)
    if projected_xy.shape != expected_projection_shape:
        raise TAPVidValidationError(
            f"projected_xy must have shape {expected_projection_shape}; "
            f"got {projected_xy.shape}"
        )
    rng_seed = _integer(seed, "seed", minimum=0)
    bounds = _image_size(image_size) if image_size is not None else None
    queries = np.empty((visible.shape[2], 4), dtype=np.float32)
    rng = np.random.default_rng(rng_seed)
    for point_index in range(visible.shape[2]):
        visible_pairs = np.argwhere(visible[:, :, point_index])
        if len(visible_pairs) == 0:
            raise TAPVidValidationError(f"track {point_index} is never visible")
        view_index, frame_index = visible_pairs[
            int(rng.integers(0, len(visible_pairs)))
        ]
        x, y = projected_xy[view_index, frame_index, point_index]
        if not np.isfinite((x, y)).all():
            raise TAPVidValidationError(
                f"selected query for track {point_index} is non-finite"
            )
        queries[point_index] = (x, y, frame_index, view_index)
    return queries


def _queries_from_camera_arrays(
    tracks_xyz: np.ndarray,
    visibilities: Sequence[np.ndarray],
    intrinsics: Sequence[np.ndarray],
    extrinsics_w2c: Sequence[np.ndarray],
    image_size: tuple[int, int],
    seed: int,
) -> Float32Array:
    frame_count, point_count = tracks_xyz.shape[:2]
    view_count = len(visibilities)
    if len(intrinsics) != view_count or len(extrinsics_w2c) != view_count:
        raise TAPVidValidationError("camera array view counts do not match")
    rng = np.random.default_rng(seed)
    queries = np.empty((point_count, 4), dtype=np.float32)
    point_h = np.ones(4, dtype=np.float32)
    for point_index in range(point_count):
        visible_frames = [
            np.flatnonzero(visibilities[view_index][:, point_index])
            for view_index in range(view_count)
        ]
        total = sum(len(frames) for frames in visible_frames)
        if total == 0:
            raise TAPVidValidationError(f"track {point_index} is never visible")
        selected = int(rng.integers(0, total))
        for view_index, frames in enumerate(visible_frames):
            if selected < len(frames):
                frame_index = int(frames[selected])
                break
            selected -= len(frames)
        else:  # pragma: no cover - protected by the total count above
            raise AssertionError("visible-pair selection did not resolve")

        point_h[:3] = tracks_xyz[frame_index, point_index]
        camera_point = extrinsics_w2c[view_index][frame_index] @ point_h
        z = camera_point[2]
        camera_intrinsics = intrinsics[view_index]
        x = camera_intrinsics[0] * camera_point[0] / z + camera_intrinsics[2]
        y = camera_intrinsics[1] * camera_point[1] / z + camera_intrinsics[3]
        queries[point_index] = (x, y, frame_index, view_index)
    return queries
