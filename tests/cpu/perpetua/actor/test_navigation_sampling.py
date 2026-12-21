# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from perpetua.pipelines.indoor.actor.navigation import NavigationConfig
from perpetua.pipelines.indoor.actor.navigation_sampling import (
    SamplingBounds,
    sample_bvh_navigation,
)


class LayeredPlaneBVH:
    def __init__(self, planes):
        self.planes = tuple(planes)

    def ray_cast(self, origin, direction, distance):
        origin = np.asarray(origin, dtype=float)
        direction = np.asarray(direction, dtype=float)
        assert np.allclose(direction, (0.0, 0.0, -1.0))
        candidates = [plane for plane in self.planes if origin[2] >= plane[0]]
        if not candidates:
            return None, None, None, None
        z, normal, face = max(candidates, key=lambda plane: plane[0])
        travel = origin[2] - z
        if travel > distance:
            return None, None, None, None
        return np.array((origin[0], origin[1], z)), np.asarray(normal), face, travel


def test_layered_bvh_sampling_keeps_floor_below_blocked_ceiling():
    bvh = LayeredPlaneBVH(
        (
            (3.0, (0.0, 0.0, -1.0), 0),
            (0.0, (0.0, 0.0, 1.0), 1),
        )
    )
    bounds = SamplingBounds((0.0, 0.0, -1.0), (2.0, 2.0, 4.0))
    config = NavigationConfig(cell_size=1.0, minimum_headroom=2.0)

    result = sample_bvh_navigation(
        bvh,
        bounds,
        config,
        face_classifier=lambda face: (
            ("ceiling", True) if face == 0 else ("floor", False)
        ),
        max_layers=2,
    )

    assert result.grid.shape == (1, 3, 3)
    assert result.grid.walkable[0].all()
    assert np.allclose(result.grid.headroom[0], 3.0)


def test_obstacle_probe_marks_cells_before_radius_inflation():
    bvh = LayeredPlaneBVH(((0.0, (0.0, 0.0, 1.0), 0),))
    bounds = SamplingBounds((0.0, 0.0, -1.0), (2.0, 2.0, 2.0))

    result = sample_bvh_navigation(
        bvh,
        bounds,
        NavigationConfig(cell_size=1.0, minimum_headroom=1.0),
        obstacle_probe=lambda center, _size: np.allclose(center[:2], (1.0, 1.0)),
        max_layers=1,
    )

    assert result.grid.blocked[0, 1, 1]
    assert not result.grid.walkable[0, 1, 1]
    assert result.grid.walkable[0, 0, 0]
