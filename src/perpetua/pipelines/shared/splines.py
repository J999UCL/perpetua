"""Small shared spline helpers used by trajectory seed generation."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

__all__ = ["natural_cubic_basis"]


def natural_cubic_basis(frame_count: int, knot_count: int) -> np.ndarray:
    """Return a natural cubic interpolation matrix for evenly spaced controls."""

    if frame_count <= 0 or knot_count < 2:
        raise ValueError("frame_count must be positive and knot_count must be at least 2")
    knots = np.linspace(0.0, 1.0, knot_count)
    samples = np.linspace(0.0, 1.0, frame_count)
    return CubicSpline(
        knots,
        np.eye(knot_count),
        axis=0,
        bc_type="natural",
    )(samples)
