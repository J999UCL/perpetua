# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Pure NumPy camera geometry in right-down-forward CV convention."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

__all__ = [
    "c2w_to_w2c",
    "integer_center_in_bounds",
    "nearest_pixel_indices",
    "project_world_points",
    "unproject_pixels",
]

_RIGID_ATOL = 1e-6


def _float_array(value: Any, name: str) -> FloatArray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain real numbers") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _rigid_transform(value: Any, name: str) -> FloatArray:
    transform = _float_array(value, name)
    if transform.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4); got {transform.shape}")
    if not np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0), atol=_RIGID_ATOL, rtol=0.0):
        raise ValueError(f"{name} must have homogeneous bottom row [0, 0, 0, 1]")

    return transform


def _intrinsics_matrix(value: Any) -> FloatArray:
    intrinsics = _float_array(value, "intrinsics")
    if intrinsics.shape != (3, 3):
        raise ValueError(f"intrinsics must have shape (3, 3); got {intrinsics.shape}")
    if not np.allclose(intrinsics[2], (0.0, 0.0, 1.0), atol=_RIGID_ATOL, rtol=0.0):
        raise ValueError("intrinsics must have homogeneous bottom row [0, 0, 1]")
    if abs(np.linalg.det(intrinsics)) <= np.finfo(np.float64).eps:
        raise ValueError("intrinsics must be invertible")
    return intrinsics


def _points(value: Any, name: str, coordinates: int) -> FloatArray:
    points = _float_array(value, name)
    if points.ndim == 0 or points.shape[-1] != coordinates:
        raise ValueError(f"{name} must have shape (..., {coordinates})")
    return points


def _image_dimension(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def c2w_to_w2c(c2w: Any) -> FloatArray:
    """Invert a rigid camera-to-world transform without a general matrix inverse."""

    c2w_array = _rigid_transform(c2w, "c2w")
    rotation = c2w_array[:3, :3]
    translation = c2w_array[:3, 3]

    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = rotation.T
    w2c[:3, 3] = -(rotation.T @ translation)
    return w2c


def unproject_pixels(
    pixels_xy: Any,
    depth: Any,
    intrinsics: Any,
    c2w: Any,
) -> FloatArray:
    """Unproject integer-center pixel coordinates using camera-forward Z depth.

    ``pixels_xy`` may have any leading shape. ``depth`` must broadcast to that
    leading shape, which lets callers pass either a scalar or a point chunk.
    """

    pixels = _points(pixels_xy, "pixels_xy", 2)
    depth_array = _float_array(depth, "depth")
    try:
        depths = np.broadcast_to(depth_array, pixels.shape[:-1])
    except ValueError as exc:
        raise ValueError(
            "depth must broadcast to the leading shape of pixels_xy"
        ) from exc

    intrinsics_array = _intrinsics_matrix(intrinsics)
    c2w_array = _rigid_transform(c2w, "c2w")

    homogeneous_pixels = np.concatenate(
        (pixels, np.ones((*pixels.shape[:-1], 1), dtype=np.float64)), axis=-1
    )
    camera_rays = homogeneous_pixels @ np.linalg.inv(intrinsics_array).T
    camera_rays /= camera_rays[..., 2:3]
    camera_points = camera_rays * depths[..., None]
    return camera_points @ c2w_array[:3, :3].T + c2w_array[:3, 3]


def project_world_points(
    world_points: Any,
    intrinsics: Any,
    w2c: Any,
) -> tuple[FloatArray, FloatArray]:
    """Project world points and return ``(pixels_xy, camera_forward_depth)``."""

    points = _points(world_points, "world_points", 3)
    intrinsics_array = _intrinsics_matrix(intrinsics)
    w2c_array = _rigid_transform(w2c, "w2c")

    camera_points = points @ w2c_array[:3, :3].T + w2c_array[:3, 3]
    homogeneous_pixels = camera_points @ intrinsics_array.T
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = homogeneous_pixels[..., :2] / homogeneous_pixels[..., 2:3]
    return pixels, camera_points[..., 2]


def nearest_pixel_indices(pixels_xy: Any) -> IntArray:
    """Return nearest ``(x, y)`` indices using ``floor(coordinate + 0.5)``."""

    pixels = _points(pixels_xy, "pixels_xy", 2)
    return np.floor(pixels + 0.5).astype(np.int64)


def integer_center_in_bounds(
    pixels_xy: Any,
    image_width: int,
    image_height: int,
) -> BoolArray:
    """Test bounds under the convention that integer coordinates are centers."""

    try:
        pixels = np.asarray(pixels_xy, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("pixels_xy must contain real numbers") from exc
    if pixels.ndim == 0 or pixels.shape[-1] != 2:
        raise ValueError("pixels_xy must have shape (..., 2)")
    width = _image_dimension(image_width, "image_width")
    height = _image_dimension(image_height, "image_height")
    return (
        np.all(np.isfinite(pixels), axis=-1)
        & (pixels[..., 0] >= -0.5)
        & (pixels[..., 0] < width - 0.5)
        & (pixels[..., 1] >= -0.5)
        & (pixels[..., 1] < height - 0.5)
    )
