# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Depth- and object-consistent point visibility without Blender dependencies."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from perpetua.pipelines.shared.tracking.geometry import (
    integer_center_in_bounds,
)

BoolArray = NDArray[np.bool_]

__all__ = ["depth_consistent_visibility", "evaluate_visibility", "project_visibility_points"]

DEPTH_ABSOLUTE_TOLERANCE = 0.005
DEPTH_RELATIVE_TOLERANCE = 0.001


def project_visibility_points(
    world_points: Any, intrinsics: Any, world_to_camera: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Project in float32 with the same operation order as the Warp kernel."""

    points = np.asarray(world_points, dtype=np.float32)
    matrix = np.asarray(world_to_camera, dtype=np.float32)
    camera_k = np.asarray(intrinsics, dtype=np.float32)
    camera = np.stack([
        matrix[row, 0] * points[..., 0] + matrix[row, 1] * points[..., 1]
        + matrix[row, 2] * points[..., 2] + matrix[row, 3]
        for row in range(3)
    ], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = np.stack([
            (camera_k[row, 0] * camera[..., 0] + camera_k[row, 1] * camera[..., 1]
             + camera_k[row, 2] * camera[..., 2]) / camera[..., 2]
            for row in range(2)
        ], axis=-1)
    return pixels, camera[..., 2]


def _numeric_array(value: Any, name: str) -> np.ndarray:
    try:
        return np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain real numbers") from exc


def _broadcast_to_points(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value)
    try:
        return np.broadcast_to(array, shape)
    except ValueError as exc:
        raise ValueError(f"{name} must broadcast to the point shape {shape}") from exc


def evaluate_visibility(
    pixels_xy: Any,
    predicted_depth: Any,
    point_object_ids: Any,
    rendered_depth: Any,
    rendered_object_ids: Any,
    *,
    depth_absolute_tolerance: float = DEPTH_ABSOLUTE_TOLERANCE,
    depth_relative_tolerance: float = DEPTH_RELATIVE_TOLERANCE,
) -> tuple[BoolArray, BoolArray]:
    """Return visibility and data validity for each projected point.

    Any of the four surrounding pixels may support visibility, but depth and
    object identity must agree in the same pixel. Missing data is distinct
    from an evaluated occlusion. Outside/behind-camera observations need no
    image data and remain valid. Integer coordinates denote pixel centers;
    floor/floor+1 neighbors are clipped at image edges.
    """

    pixels = _numeric_array(pixels_xy, "pixels_xy")
    if pixels.ndim == 0 or pixels.shape[-1] != 2:
        raise ValueError("pixels_xy must have shape (..., 2)")
    point_shape = pixels.shape[:-1]

    predicted = _numeric_array(predicted_depth, "predicted_depth")
    try:
        predicted = np.broadcast_to(predicted, point_shape)
    except ValueError as exc:
        raise ValueError(
            f"predicted_depth must broadcast to the point shape {point_shape}"
        ) from exc
    point_ids = _broadcast_to_points(point_object_ids, point_shape, "point_object_ids")
    absolute_tolerance = float(depth_absolute_tolerance)
    relative_tolerance = float(depth_relative_tolerance)
    if not np.isfinite(absolute_tolerance) or absolute_tolerance < 0.0:
        raise ValueError("depth_absolute_tolerance must be finite and non-negative")
    if not np.isfinite(relative_tolerance) or relative_tolerance < 0.0:
        raise ValueError("depth_relative_tolerance must be finite and non-negative")

    depth_image = _numeric_array(rendered_depth, "rendered_depth")
    object_image = np.asarray(rendered_object_ids)
    if depth_image.ndim != 2:
        raise ValueError("rendered_depth must have shape (H, W)")
    if object_image.shape != depth_image.shape:
        raise ValueError(
            "rendered_object_ids must have the same (H, W) shape as rendered_depth"
        )

    height, width = depth_image.shape
    valid = (np.isfinite(predicted) & np.isfinite(point_ids) & (point_ids > 0)
             & ((predicted <= 0) | np.all(np.isfinite(pixels), axis=-1)))
    in_frame = integer_center_in_bounds(pixels, width, height) & (predicted > 0)
    visible = np.zeros(point_shape, dtype=bool)
    flat_visible = visible.reshape(-1)
    flat_valid = valid.reshape(-1)
    candidate_indices = np.flatnonzero((valid & in_frame).reshape(-1))
    if candidate_indices.size == 0:
        return visible, valid

    flat_pixels = pixels.reshape(-1, 2)
    lower_xy = np.floor(flat_pixels[candidate_indices]).astype(np.int64)
    point_depth = predicted.reshape(-1)[candidate_indices]
    expected_ids = point_ids.reshape(-1)[candidate_indices]
    tolerance = np.float32(absolute_tolerance) + np.float32(relative_tolerance) * point_depth
    usable = np.zeros(len(candidate_indices), dtype=bool)
    supported = np.zeros(len(candidate_indices), dtype=bool)
    for offset_y, offset_x in ((0, 0), (0, 1), (1, 0), (1, 1)):
        columns = np.clip(lower_xy[:, 0] + offset_x, 0, width - 1)
        rows = np.clip(lower_xy[:, 1] + offset_y, 0, height - 1)
        sampled_depth = depth_image[rows, columns]
        sampled_ids = object_image[rows, columns]
        sample_valid = (np.isfinite(sampled_depth) & (sampled_depth > 0)
                        & np.isfinite(sampled_ids) & (sampled_ids > 0))
        usable |= sample_valid
        supported |= (sample_valid & (sampled_ids == expected_ids)
                      & (point_depth <= sampled_depth + tolerance))
    flat_visible[candidate_indices] = supported
    flat_valid[candidate_indices] = usable
    return visible, valid


def depth_consistent_visibility(
    pixels_xy: Any,
    predicted_depth: Any,
    point_object_ids: Any,
    rendered_depth: Any,
    rendered_object_ids: Any,
    *,
    depth_absolute_tolerance: float = DEPTH_ABSOLUTE_TOLERANCE,
    depth_relative_tolerance: float = DEPTH_RELATIVE_TOLERANCE,
) -> BoolArray:
    """Return the visible subset, including for source-candidate selection."""

    visible, _ = evaluate_visibility(
        pixels_xy, predicted_depth, point_object_ids, rendered_depth,
        rendered_object_ids, depth_absolute_tolerance=depth_absolute_tolerance,
        depth_relative_tolerance=depth_relative_tolerance,
    )
    return visible
