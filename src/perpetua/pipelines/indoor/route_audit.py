"""Final validity audits for optimized indoor routes."""

from __future__ import annotations

import numpy as np


def _audit(
    trajectories: np.ndarray,
    *,
    clearance: np.ndarray,
    planning_mask: np.ndarray,
    origin: tuple[float, float],
    cell_size: float,
    separation: float,
) -> dict[str, float | bool]:
    dense = np.concatenate(
        (trajectories, 0.5 * (trajectories[:, :-1] + trajectories[:, 1:])), axis=1
    )
    cols = np.rint((dense[..., 0] - origin[0]) / cell_size).astype(int)
    rows = np.rint((dense[..., 1] - origin[1]) / cell_size).astype(int)
    inside = (
        (rows >= 0)
        & (rows < planning_mask.shape[0])
        & (cols >= 0)
        & (cols < planning_mask.shape[1])
    )
    valid = np.zeros_like(inside)
    sampled = np.full(inside.shape, -np.inf, dtype=float)
    valid[inside] = planning_mask[rows[inside], cols[inside]]
    sampled[inside] = clearance[rows[inside], cols[inside]]
    pair_minimum = np.inf
    for first in range(len(trajectories)):
        for second in range(first + 1, len(trajectories)):
            pair_minimum = min(
                pair_minimum,
                float(
                    np.linalg.norm(
                        dense[first, :, :2] - dense[second, :, :2], axis=1
                    ).min()
                ),
            )
    return {
        "valid": bool(np.all(valid) and pair_minimum >= separation),
        "minimum_static_clearance_m": float(np.min(sampled)),
        "minimum_actor_separation_m": float(pair_minimum),
    }


def _audit_motion(
    speed: np.ndarray,
    along_acceleration: np.ndarray,
    lateral_acceleration: np.ndarray,
    *,
    max_speed: float,
    max_along_acceleration: float,
    max_lateral_acceleration: float,
) -> dict[str, float | bool]:
    maximum_speed = float(speed.max())
    maximum_along = float(along_acceleration.max())
    maximum_lateral = float(lateral_acceleration.max())
    return {
        "motion_valid": bool(
            maximum_speed <= max_speed
            and maximum_along <= max_along_acceleration
            and maximum_lateral <= max_lateral_acceleration
        ),
        "maximum_speed_mps": maximum_speed,
        "maximum_along_acceleration_mps2": maximum_along,
        "maximum_lateral_acceleration_mps2": maximum_lateral,
    }

