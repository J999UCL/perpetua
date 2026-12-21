"""Persist the slice of a navigation build that the Adam route planner reads.

Building the grid needs Blender to open the scene, so it can only happen on a machine
with the scene and the runtime. The planner itself needs none of that - four arrays and
two scalars, plus the layout that already sits on disk as ``scene_layout.json``. Dumping
those once turns objective work into something that runs anywhere, against a real room
rather than the box the unit tests use.

A cache is one scene frozen at one commit. It is the right tool for iterating on weights
and loss shapes; it says nothing about how the planner behaves on a scene it has not seen,
so a live sweep stays the acceptance test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from perpetua.pipelines.indoor.actor.navigation_sampling import (
    NavigationBuild,
)

__all__ = ["dump_navigation_cache", "load_navigation_cache"]

_SCHEMA = 2


def dump_navigation_cache(navigation: NavigationBuild, destination: Path) -> Path:
    """Write every layer's clearance and height, plus the grid's origin and cell size."""

    grid = navigation.grid
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        schema=np.asarray(_SCHEMA),
        cell_size=np.asarray(float(grid.config.cell_size)),
        origin=np.asarray(grid.config.origin, dtype=np.float64),
        clearance=np.asarray(grid.clearance, dtype=np.float32),
        heights=np.asarray(grid.heights, dtype=np.float32),
        # Walkability is not recoverable from clearance: it folds in slope and step
        # height as well, so it has to travel with the rest.
        walkable=np.asarray(grid.walkable, dtype=bool),
    )
    return destination


class _CachedConfig:
    def __init__(self, origin: np.ndarray, cell_size: float) -> None:
        self.origin = tuple(float(value) for value in origin)
        self.cell_size = cell_size


class _CachedGrid:
    """The read-only face of ``NavigationGrid`` that ``plan_adam_routes`` touches."""

    def __init__(self, payload: Any) -> None:
        self.config = _CachedConfig(payload["origin"], float(payload["cell_size"]))
        self.clearance = payload["clearance"]
        self.heights = payload["heights"]
        self.walkable = payload["walkable"]

    @property
    def num_layers(self) -> int:
        return int(self.walkable.shape[0])


def load_navigation_cache(source: Path) -> NavigationBuild:
    """Rebuild enough of a ``NavigationBuild`` to plan routes, and nothing more.

    Sampling bounds, the Blender environment manager and the obstacle probes are all
    absent: the planner reads none of them, and a loader that faked them would invite
    callers to rely on a cache that cannot answer.
    """

    with np.load(source) as payload:
        if int(payload["schema"]) != _SCHEMA:
            raise ValueError(
                f"navigation cache schema {int(payload['schema'])} != {_SCHEMA}"
            )
        grid = _CachedGrid({key: payload[key] for key in payload.files})
    return NavigationBuild(bounds=None, samples=None, grid=grid)
