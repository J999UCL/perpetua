# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Pure, deterministic candidate sampling primitives for point tracking."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real
from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Provenance = TypeVar("Provenance")

__all__ = [
    "deduplicate_metric_points",
    "metric_deduplication_indices",
    "minute_anchor_frames",
    "sample_triangle_surface",
    "stable_valid_pixel_mask",
    "stratified_sample_pixels",
]


def _integer(value: object, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _finite_real(value: object, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _seeded_rng(seed: object) -> np.random.Generator:
    return np.random.default_rng(_integer(seed, "seed", minimum=0))


def minute_anchor_frames(
    start_frame: int,
    stop_frame: int,
    fps: float,
    interval_seconds: float = 60.0,
) -> IntArray:
    """Return regularly spaced anchors for ``[start_frame, stop_frame)``.

    The first frame is always the first anchor. Each timestamp is rounded
    independently so fractional frame rates do not accumulate timing drift.
    """

    start = _integer(start_frame, "start_frame")
    stop = _integer(stop_frame, "stop_frame")
    fps_value = _finite_real(fps, "fps")
    if fps_value <= 0.0:
        raise ValueError("fps must be positive")
    interval = _finite_real(interval_seconds, "interval_seconds")
    if interval <= 0.0:
        raise ValueError("interval_seconds must be positive")
    if stop < start:
        raise ValueError("stop_frame must be greater than or equal to start_frame")
    if stop == start:
        return np.empty(0, dtype=np.int64)

    anchors: list[int] = []
    interval_index = 0
    while True:
        frame = start + round(interval_index * interval * fps_value)
        if frame >= stop:
            break
        if not anchors or frame > anchors[-1]:
            anchors.append(frame)
        interval_index += 1
    return np.asarray(anchors, dtype=np.int64)


def stable_valid_pixel_mask(
    camera_forward_depth: ArrayLike,
    object_labels: ArrayLike,
    *,
    border: int = 1,
) -> BoolArray:
    """Identify valid pixels away from object and image boundaries.

    A valid pixel has positive finite camera-forward depth and a positive object
    label. Its complete 3x3 neighborhood must share that label and contain valid
    depths. ``border`` excludes additional image-edge pixels and must therefore
    be at least one.
    """

    depth = np.asarray(camera_forward_depth)
    labels = np.asarray(object_labels)
    if depth.ndim != 2:
        raise ValueError("camera_forward_depth must be 2D")
    if labels.shape != depth.shape:
        raise ValueError(
            "object_labels must have the same shape as camera_forward_depth"
        )
    if depth.dtype.kind not in "fiu":
        raise TypeError("camera_forward_depth must contain real numbers")
    if labels.dtype.kind not in "iu":
        raise TypeError("object_labels must contain integers")

    border_width = _integer(border, "border", minimum=1)
    depth = np.asarray(depth, dtype=np.float64)

    point_valid = np.isfinite(depth) & (depth > 0.0) & (labels > 0)
    full_valid_neighborhood = minimum_filter(
        point_valid,
        size=3,
        mode="constant",
        cval=False,
    )
    label_min = minimum_filter(labels, size=3, mode="nearest")
    label_max = maximum_filter(labels, size=3, mode="nearest")

    valid = (
        point_valid
        & full_valid_neighborhood
        & (label_min == labels)
        & (label_max == labels)
    )
    valid[:border_width, :] = False
    valid[-border_width:, :] = False
    valid[:, :border_width] = False
    valid[:, -border_width:] = False
    return valid


def stratified_sample_pixels(
    valid_mask: ArrayLike,
    sample_count: int,
    *,
    seed: int = 0,
) -> IntArray:
    """Sample valid ``(row, column)`` pixels with deterministic image strata.

    One pixel is drawn from each non-empty stratum first. Empty strata are
    compensated by drawing from valid pixels not already selected.
    """

    mask = np.asarray(valid_mask)
    if mask.ndim != 2:
        raise ValueError("valid_mask must be 2D")
    if mask.dtype.kind != "b":
        raise TypeError("valid_mask must contain booleans")
    count = _integer(sample_count, "sample_count", minimum=0)
    rng = _seeded_rng(seed)
    height, width = mask.shape
    valid_flat = np.flatnonzero(mask.reshape(-1)).astype(np.int64, copy=False)
    if count == 0 or len(valid_flat) == 0:
        return np.empty((0, 2), dtype=np.int64)
    if count >= len(valid_flat):
        rows, columns = np.divmod(valid_flat, width)
        return np.column_stack((rows, columns)).astype(np.int64, copy=False)

    columns = int(np.ceil(np.sqrt(count * width / height)))
    rows = int(np.ceil(count / columns))
    row_edges = np.linspace(0, height, rows + 1, dtype=np.int64)
    column_edges = np.linspace(0, width, columns + 1, dtype=np.int64)

    selected_flat: list[int] = []
    for row_index in range(rows):
        row_start, row_stop = row_edges[row_index : row_index + 2]
        for column_index in range(columns):
            column_start, column_stop = column_edges[column_index : column_index + 2]
            stratum = mask[row_start:row_stop, column_start:column_stop]
            in_stratum = np.flatnonzero(stratum.reshape(-1))
            if len(in_stratum):
                local_flat = int(in_stratum[rng.integers(len(in_stratum))])
                local_row, local_column = divmod(local_flat, column_stop - column_start)
                selected_flat.append(
                    (row_start + local_row) * width + column_start + local_column
                )

    selected_array = np.asarray(selected_flat, dtype=np.int64)
    if len(selected_array) > count:
        selected_array = selected_array[
            np.sort(rng.choice(len(selected_array), count, replace=False))
        ]
    elif len(selected_array) < count:
        available = mask.reshape(-1).copy()
        available[selected_array] = False
        remainder = np.flatnonzero(available)
        fill = rng.choice(remainder, count - len(selected_array), replace=False)
        selected_array = np.concatenate((selected_array, fill))

    selected_rows, selected_columns = np.divmod(selected_array, width)
    return np.column_stack((selected_rows, selected_columns)).astype(
        np.int64, copy=False
    )


def sample_triangle_surface(
    vertices: ArrayLike,
    triangles: ArrayLike,
    sample_count: int,
    *,
    seed: int = 0,
) -> tuple[IntArray, FloatArray]:
    """Area-weight triangle faces and sample uniform barycentric coordinates."""

    vertex_array = np.asarray(vertices)
    triangle_array = np.asarray(triangles)
    if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
        raise ValueError("vertices must have shape (vertex_count, 3)")
    if vertex_array.dtype.kind not in "fiu":
        raise TypeError("vertices must contain real numbers")
    vertex_array = np.asarray(vertex_array, dtype=np.float64)
    if not np.all(np.isfinite(vertex_array)):
        raise ValueError("vertices must contain only finite values")
    if triangle_array.ndim != 2 or triangle_array.shape[1] != 3:
        raise ValueError("triangles must have shape (face_count, 3)")
    if triangle_array.dtype.kind not in "iu":
        raise TypeError("triangles must contain integer vertex indices")
    triangle_array = np.asarray(triangle_array, dtype=np.int64)
    if np.any(triangle_array < 0) or np.any(triangle_array >= len(vertex_array)):
        raise ValueError("triangles contain an out-of-range vertex index")

    count = _integer(sample_count, "sample_count", minimum=0)
    if count == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float64)
    if len(triangle_array) == 0:
        raise ValueError("cannot sample a mesh without triangles")

    corners = vertex_array[triangle_array]
    doubled_areas = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
        axis=1,
    )
    total_area = float(np.sum(doubled_areas))
    if not np.isfinite(total_area) or total_area <= 0.0:
        raise ValueError("triangles must contain positive total surface area")

    rng = _seeded_rng(seed)
    cumulative_area = np.cumsum(doubled_areas)
    face_indices = np.searchsorted(
        cumulative_area,
        rng.random(count) * total_area,
        side="right",
    ).astype(np.int64, copy=False)

    root_u = np.sqrt(rng.random(count))
    v = rng.random(count)
    barycentric = np.column_stack((1.0 - root_u, root_u * (1.0 - v), root_u * v))
    return face_indices, barycentric


def metric_deduplication_indices(
    points: ArrayLike,
    radius: float,
) -> IntArray:
    """Return greedy first-wins indices separated by more than ``radius``."""

    point_array = np.asarray(points)
    if point_array.ndim != 2:
        raise ValueError("points must have shape (point_count, dimensions)")
    if point_array.shape[1] == 0:
        raise ValueError("points must have at least one dimension")
    if point_array.dtype.kind not in "fiu":
        raise TypeError("points must contain real numbers")
    point_array = np.asarray(point_array, dtype=np.float64)
    if not np.all(np.isfinite(point_array)):
        raise ValueError("points must contain only finite values")
    threshold = _finite_real(radius, "radius", minimum=0.0)
    if len(point_array) == 0:
        return np.empty(0, dtype=np.int64)

    neighborhoods = cKDTree(point_array).query_ball_point(
        point_array,
        threshold,
        return_sorted=True,
    )
    keep = np.ones(len(point_array), dtype=bool)
    for index, neighbors in enumerate(neighborhoods):
        if not keep[index]:
            continue
        later_neighbors = np.asarray(neighbors, dtype=np.int64)
        keep[later_neighbors[later_neighbors > index]] = False
    return np.flatnonzero(keep).astype(np.int64, copy=False)


def deduplicate_metric_points(
    points: ArrayLike,
    provenance: Sequence[Provenance],
    radius: float,
) -> tuple[FloatArray, tuple[Provenance, ...]]:
    """Deduplicate points while retaining each first point's provenance."""

    point_array = np.asarray(points)
    if len(provenance) != len(point_array):
        raise ValueError("provenance must have one entry per point")
    indices = metric_deduplication_indices(point_array, radius)
    return (
        np.asarray(point_array, dtype=np.float64)[indices].copy(),
        tuple(provenance[int(index)] for index in indices),
    )
