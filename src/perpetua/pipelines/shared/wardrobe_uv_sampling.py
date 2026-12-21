"""Coordinate conventions shared by the static wardrobe lookup consumers."""

from __future__ import annotations

import numpy as np


def grid_sample_coordinates(uv_grid: np.ndarray) -> np.ndarray:
    """Convert bottom-left normalized UVs to top-left grid-sample coordinates."""

    coordinates = np.asarray(uv_grid, dtype=np.float32)
    if coordinates.ndim < 1 or coordinates.shape[-1] != 2:
        raise ValueError("uv_grid must end in a two-component coordinate")
    if not np.isfinite(coordinates).all() or np.any(coordinates < 0.0) or np.any(coordinates > 1.0):
        raise ValueError("uv_grid coordinates must be finite and normalized to [0, 1]")
    result = coordinates.copy()
    result[..., 0] = result[..., 0] * 2.0 - 1.0
    result[..., 1] = 1.0 - result[..., 1] * 2.0
    return result


__all__ = ["grid_sample_coordinates"]
