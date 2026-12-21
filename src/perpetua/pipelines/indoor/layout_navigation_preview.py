"""Layout-only navigation and connected route-seed previews."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from perpetua.pipelines.indoor.actor.navigation_grid import (
    NavigationConfig,
)
from perpetua.pipelines.indoor.actor.navigation_sampling import (
    NavigationBuild,
)
from perpetua.pipelines.indoor.layout_contract import (
    LayoutObstacle,
    SceneLayout,
)
from perpetua.pipelines.indoor.polygon_navigation import (
    build_polygon_navigation,
    rectangle_navigation_obstacles,
)
from perpetua.pipelines.indoor.route_domain import (
    RouteSeedDomain,
    prepare_route_seed_domain,
)
from perpetua.pipelines.indoor.route_seed import (
    sample_connected_route_seed,
)

__all__ = ["LayoutNavigationPreview", "create_layout_navigation_preview"]


@dataclass(frozen=True)
class LayoutNavigationPreview:
    obstacles: tuple[LayoutObstacle, ...]
    navigation: NavigationBuild
    domain: RouteSeedDomain
    start_cells: np.ndarray
    trajectories_xy: np.ndarray
    controls_xy: np.ndarray
    diagnostics: Mapping[str, Any]


def create_layout_navigation_preview(
    layout: SceneLayout,
    room_id: str,
    *,
    seed: int,
    navigation_cell_size: float,
    navigation_radius: float,
    controlled_motion_clearance: float,
    actor_count: int,
    total_frames: int,
    frames_per_second: float,
    spline_knots: int,
    seed_speed_metres_per_second: float,
    minimum_step_scale: float,
    maximum_step_scale: float,
    exploration_bonus: float,
) -> LayoutNavigationPreview:
    """Build one exact grid and sample the routes that will be drawn on it."""

    room = layout.room_by_id(room_id)
    obstacles = rectangle_navigation_obstacles(room)
    navigation = build_polygon_navigation(
        layout,
        room_id,
        obstacles,
        NavigationConfig(
            cell_size=navigation_cell_size,
            minimum_headroom=0.0,
            agent_radius=navigation_radius,
        ),
    )
    domain = prepare_route_seed_domain(
        navigation,
        layout,
        controlled_motion_clearance=controlled_motion_clearance,
        room_ids=(room_id,),
    )
    starts, trajectories, sampling = sample_connected_route_seed(
        safe_mask=domain.safe_mask,
        origin=domain.origin,
        cell_size=domain.cell_size,
        actor_count=actor_count,
        total_frames=total_frames,
        spline_knots=spline_knots,
        frames_per_second=frames_per_second,
        seed_speed_metres_per_second=seed_speed_metres_per_second,
        minimum_step_scale=minimum_step_scale,
        maximum_step_scale=maximum_step_scale,
        exploration_bonus=exploration_bonus,
        seed=seed,
    )
    controls = np.asarray(sampling["spline_controls"], dtype=np.float32)
    diagnostics = {
        **sampling,
        "preview_interpolation": "piecewise_cubic_bezier",
    }
    return LayoutNavigationPreview(
        obstacles=obstacles,
        navigation=navigation,
        domain=domain,
        start_cells=starts,
        trajectories_xy=trajectories,
        controls_xy=controls,
        diagnostics=diagnostics,
    )
