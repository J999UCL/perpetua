"""Diagnostics for comparing generated actor roots with Adam routes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from perpetua.pipelines.indoor.actor.navigation import world_to_cell


@dataclass(frozen=True)
class RootPathDiagnostics:
    support_points: np.ndarray
    clearance: np.ndarray
    headroom: np.ndarray
    inside_navigation: np.ndarray
    broad_phase_risk: np.ndarray

    def to_document(self) -> dict[str, Any]:
        finite_headroom = self.headroom[np.isfinite(self.headroom)]
        return {
            "support_points": self.support_points.tolist(),
            "clearance_metres": self.clearance.tolist(),
            "headroom_metres": [
                None if not math.isfinite(value) else float(value)
                for value in self.headroom
            ],
            "inside_navigation": self.inside_navigation.tolist(),
            "broad_phase_risk": self.broad_phase_risk.tolist(),
            "minimum_clearance_metres": float(np.min(self.clearance)),
            "minimum_headroom_metres": (
                None if not len(finite_headroom) else float(np.min(finite_headroom))
            ),
        }


def route_alignment_report(
    amass_path: Path,
    expected_world: np.ndarray,
) -> dict[str, Any]:
    with np.load(amass_path, allow_pickle=False) as data:
        observed = np.asarray(data["trans"], dtype=np.float64)[:, :2]
    expected = np.asarray(expected_world, dtype=np.float64)[:, :2]
    if observed.shape != expected.shape:
        raise ValueError("generated and planned roots have different frame counts")
    errors = np.linalg.norm(observed - expected, axis=1)
    return {
        "maximum_error_metres": float(np.max(errors)),
        "mean_error_metres": float(np.mean(errors)),
        "waypoint_errors_metres": errors.tolist(),
    }


def root_path_diagnostics(
    root_xy: Sequence[Sequence[float]] | np.ndarray,
    support_height: float | Sequence[float] | np.ndarray,
    navigation: Any,
    *,
    horizontal_reach: Sequence[float] | np.ndarray,
    support_relative_top: Sequence[float] | np.ndarray,
) -> RootPathDiagnostics:
    root_xy = np.asarray(root_xy, dtype=np.float64)
    support = np.asarray(support_height, dtype=np.float64)
    if support.ndim == 0:
        support = np.full(len(root_xy), float(support))
    reach = np.asarray(horizontal_reach, dtype=np.float64)
    top = np.asarray(support_relative_top, dtype=np.float64)
    if root_xy.shape != (len(support), 2) or reach.shape != support.shape or top.shape != support.shape:
        raise ValueError("root diagnostics inputs must be finite and frame-aligned")
    support_points = np.column_stack((root_xy, support))
    clearance = np.zeros(len(support_points), dtype=np.float64)
    headroom = np.zeros(len(support_points), dtype=np.float64)
    inside = np.zeros(len(support_points), dtype=np.bool_)
    for index, point in enumerate(support_points):
        row, col = world_to_cell(navigation.grid, point)
        if not (0 <= row < navigation.grid.shape[1] and 0 <= col < navigation.grid.shape[2]):
            continue
        nodes = [
            (layer, row, col)
            for layer in range(navigation.grid.num_layers)
            if navigation.grid.walkable[layer, row, col]
            and abs(float(navigation.grid.heights[layer, row, col]) - point[2])
            <= navigation.grid.config.path_surface_tolerance
        ]
        if not nodes:
            continue
        node = min(nodes, key=lambda candidate: abs(float(navigation.grid.heights[candidate]) - point[2]))
        inside[index] = True
        clearance[index] = float(navigation.grid.clearance[node])
        headroom[index] = float(navigation.grid.headroom[node])
    margin = math.sqrt(2.0) * navigation.grid.config.cell_size
    risk = ~inside
    risk |= clearance <= reach + margin
    risk |= np.isfinite(headroom) & (headroom <= top + margin)
    return RootPathDiagnostics(support_points, clearance, headroom, inside, risk)
