"""CPU orthographic rasterization for static wardrobe UV lookup generation."""

from __future__ import annotations

from typing import Literal

import numpy as np

ViewName = Literal["front", "side", "back"]


def _project(vertices: np.ndarray, view: ViewName) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if view == "front":
        return vertices[:, 0], vertices[:, 2], vertices[:, 1]
    if view == "side":
        return vertices[:, 1], vertices[:, 2], -vertices[:, 0]
    if view == "back":
        return -vertices[:, 0], vertices[:, 2], -vertices[:, 1]
    raise ValueError(f"unknown orthographic view: {view}")


def rasterize_orthographic_uvs(
    vertices: np.ndarray,
    triangles: np.ndarray,
    uv_corners: np.ndarray,
    *,
    view: ViewName,
    resolution: int,
    padding: float = 0.075,
) -> tuple[np.ndarray, np.ndarray]:
    """Project triangulated geometry and return its visible UV grid and mask.

    ``uv_corners`` follows triangle corners, so seams preserve their distinct
    texture coordinates. Smaller projected depth wins, matching a camera
    positioned opposite each view direction.
    """

    positions = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(triangles, dtype=np.int64)
    corner_uvs = np.asarray(uv_corners, dtype=np.float32)
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("triangles must have shape (T, 3)")
    if corner_uvs.shape != (len(faces), 3, 2):
        raise ValueError("uv_corners must have shape (T, 3, 2)")
    if np.any(faces < 0) or np.any(faces >= len(positions)):
        raise ValueError("triangles reference an invalid vertex")
    if not 0.0 <= padding < 0.5:
        raise ValueError("padding must be in [0, 0.5)")

    horizontal, vertical, depth = _project(positions, view)
    x_min, x_max = float(horizontal.min()), float(horizontal.max())
    y_min, y_max = float(vertical.min()), float(vertical.max())
    span = max(x_max - x_min, y_max - y_min, np.finfo(np.float32).eps)
    x_center, y_center = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
    half_span = span * (0.5 + padding)
    x_min, x_max = x_center - half_span, x_center + half_span
    y_min, y_max = y_center - half_span, y_center + half_span
    scale = (resolution - 1) / (2.0 * half_span)
    screen_x = (horizontal - x_min) * scale
    screen_y = (y_max - vertical) * scale

    grid = np.zeros((resolution, resolution, 2), dtype=np.float32)
    visible = np.zeros((resolution, resolution), dtype=bool)
    z_buffer = np.full((resolution, resolution), np.inf, dtype=np.float32)
    for face_index, (first, second, third) in enumerate(faces):
        x0, x1, x2 = screen_x[[first, second, third]]
        y0, y1, y2 = screen_y[[first, second, third]]
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) < 1e-8:
            continue
        left = max(0, int(np.ceil(min(x0, x1, x2))))
        right = min(resolution - 1, int(np.floor(max(x0, x1, x2))))
        top = max(0, int(np.ceil(min(y0, y1, y2))))
        bottom = min(resolution - 1, int(np.floor(max(y0, y1, y2))))
        if left > right or top > bottom:
            continue
        xs, ys = np.meshgrid(
            np.arange(left, right + 1, dtype=np.float32),
            np.arange(top, bottom + 1, dtype=np.float32),
        )
        first_weight = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denominator
        second_weight = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denominator
        third_weight = 1.0 - first_weight - second_weight
        inside = (first_weight >= -1e-6) & (second_weight >= -1e-6) & (third_weight >= -1e-6)
        face_depth = (
            first_weight * depth[first]
            + second_weight * depth[second]
            + third_weight * depth[third]
        )
        existing = z_buffer[top : bottom + 1, left : right + 1]
        replace = inside & (face_depth < existing)
        if not np.any(replace):
            continue
        weights = np.stack((first_weight, second_weight, third_weight), axis=-1)
        sampled_uvs = weights @ corner_uvs[face_index]
        target_grid = grid[top : bottom + 1, left : right + 1]
        target_grid[replace] = sampled_uvs[replace]
        existing[replace] = face_depth[replace]
        visible[top : bottom + 1, left : right + 1][replace] = True
    return grid, visible


__all__ = ["ViewName", "rasterize_orthographic_uvs"]
