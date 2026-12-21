from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from perpetua.pipelines.indoor.actor.navigation_grid import (
    NavigationConfig,
)
from perpetua.pipelines.indoor.actor.navigation_map import (
    write_adam_navigation_floorplan,
    write_route_seed_navigation_floorplan,
)
from perpetua.pipelines.indoor.layout_contract import (
    LayoutPolygon,
    LayoutRoom,
    SceneLayout,
)
from perpetua.pipelines.indoor.layout_navigation_preview import (
    create_layout_navigation_preview,
)
from perpetua.pipelines.indoor.polygon_navigation import (
    build_polygon_navigation,
    rectangle_navigation_obstacles,
)
from perpetua.pipelines.indoor.route_planner import plan_adam_routes
from perpetua.pipelines.indoor.route_types import (
    AdamRouteConfig,
    AdamRouteSweep,
)


def _layout() -> SceneLayout:
    room = LayoutRoom(
        id="living-room_0/0",
        object_name="living-room_0/0",
        room_type="living-room",
        level=0,
        polygon=LayoutPolygon(
            exterior=((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)),
            holes=(),
        ),
        floor_z=0.0,
        ceiling_z=3.0,
    )
    return SceneLayout(
        rooms=(room,),
        portals=(),
        obstacles=(),
        source_path=Path("scene_layout.json"),
        sha256="test",
        furnished_room_ids=(room.id,),
    )


def test_exact_polygon_navigation_clearance_and_obstacles() -> None:
    layout = _layout()
    room = layout.rooms[0]
    obstacles = rectangle_navigation_obstacles(room)
    navigation = build_polygon_navigation(
        layout,
        room.id,
        obstacles,
        NavigationConfig(cell_size=1.0, agent_radius=0.35, minimum_headroom=0.0),
    )

    assert len(obstacles) == 3
    assert navigation.grid.shape == (1, 11, 11)
    assert navigation.grid.config.origin == (0.0, 0.0)
    assert navigation.grid.clearance[0, 5, 1] == pytest.approx(1.0)
    assert navigation.grid.clearance[0, 2, 2] == pytest.approx(1.2)
    assert navigation.grid.blocked[0, 5, 5]
    assert navigation.grid.clearance[0, 5, 5] == 0.0
    assert navigation.grid.walkable[0, 5, 1]
    assert not navigation.grid.walkable[0, 5, 0]
    assert np.isfinite(navigation.grid.heights[0]).all()


def test_polygon_navigation_accepts_exact_orthogonal_room() -> None:
    layout = _layout()
    room = layout.rooms[0]
    orthogonal = LayoutRoom(
        **{
            **room.__dict__,
            "polygon": LayoutPolygon(
                exterior=(
                    (0.0, 0.0),
                    (10.0, 0.0),
                    (10.0, 10.0),
                    (5.0, 10.0),
                    (5.0, 5.0),
                    (0.0, 5.0),
                ),
                holes=(),
            ),
        }
    )

    assert len(rectangle_navigation_obstacles(orthogonal)) == 3


def test_polygon_navigation_accepts_diagonal_room() -> None:
    layout = _layout()
    room = layout.rooms[0]
    invalid = LayoutRoom(
        **{
            **room.__dict__,
            "polygon": LayoutPolygon(
                exterior=(
                    (0.0, 0.0),
                    (10.0, 0.0),
                    (10.0, 5.0),
                    (5.0, 10.0),
                    (0.0, 10.0),
                ),
                holes=(),
            ),
        }
    )

    obstacles = rectangle_navigation_obstacles(invalid)
    navigation = build_polygon_navigation(
        SceneLayout(
            **{
                **layout.__dict__,
                "rooms": (invalid,),
                "furnished_room_ids": (invalid.id,),
            }
        ),
        invalid.id,
        obstacles,
        NavigationConfig(cell_size=0.5, agent_radius=0.35, minimum_headroom=0.0),
    )

    assert len(obstacles) == 3
    assert navigation.grid.walkable.any()


def test_route_seed_preview_uses_navigation_build_and_writes_png(tmp_path: Path) -> None:
    layout = _layout()
    room = layout.rooms[0]
    preview = create_layout_navigation_preview(
        layout,
        room.id,
        seed=42,
        navigation_cell_size=0.25,
        navigation_radius=0.35,
        controlled_motion_clearance=0.70,
        actor_count=1,
        total_frames=60,
        frames_per_second=30.0,
        spline_knots=4,
        seed_speed_metres_per_second=0.60,
        minimum_step_scale=0.50,
        maximum_step_scale=1.50,
        exploration_bonus=2.0,
    )

    assert preview.navigation.grid.num_layers == 1
    assert preview.trajectories_xy.shape == (1, 60, 2)
    assert preview.controls_xy.shape == (1, 4, 2)
    assert preview.diagnostics["preview_interpolation"] == "piecewise_cubic_bezier"
    output = write_route_seed_navigation_floorplan(
        preview.navigation,
        trajectories_xy=preview.trajectories_xy,
        controls_xy=preview.controls_xy,
        layer=preview.domain.layer,
        room_polygon=box(0.0, 0.0, 10.0, 10.0),
        obstacle_polygons=tuple(
            obstacle.footprint.geometry for obstacle in preview.obstacles
        ),
        controlled_motion_clearance=0.70,
        expressive_motion_clearance=1.25,
        planning_mask=preview.domain.region,
        title="LivingRoom route seeds",
        output_path=tmp_path / "living_room.png",
    )

    assert output.is_file()
    assert output.stat().st_size > 0


def test_polygon_navigation_runs_through_production_adam_and_writes_png(
    tmp_path: Path,
) -> None:
    layout = _layout()
    room = layout.rooms[0]
    obstacles = rectangle_navigation_obstacles(room)
    navigation = build_polygon_navigation(
        layout,
        room.id,
        obstacles,
        NavigationConfig(cell_size=0.25, agent_radius=0.35, minimum_headroom=0.0),
    )
    result = plan_adam_routes(
        navigation,
        layout,
        AdamRouteConfig(
            actor_count=1,
            total_frames=60,
            iterations=2,
            seed_batch_size=1,
            blur_seconds=(0.25,),
            max_attempts=1,
            seed=42,
            device="cpu",
        ),
        controlled_motion_clearance=0.70,
        frames_per_second=30.0,
        planning_room_ids=(room.id,),
        allow_invalid=True,
    )
    plan = result.best_plan if isinstance(result, AdamRouteSweep) else result
    if plan is None:
        plan = result.trials[0]

    output = write_adam_navigation_floorplan(
        navigation,
        trajectories_world=plan.trajectories_world,
        layer=plan.layer,
        navigation_radius=0.35,
        controlled_motion_clearance=0.70,
        expressive_motion_clearance=1.25,
        diagnostics=plan.diagnostics,
        planning_mask=plan.planning_mask,
        output_path=tmp_path / "living_room_adam.png",
    )

    assert plan.trajectories_world.shape == (1, 60, 3)
    assert output.is_file()
    assert output.stat().st_size > 0
