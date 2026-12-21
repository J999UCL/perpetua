from pathlib import Path

import numpy as np

from perpetua.pipelines.indoor.actor.navigation import (
    NavigationConfig,
    NavigationGrid,
)
from perpetua.pipelines.indoor.actor.navigation_sampling import (
    NavigationBuild,
    SamplingBounds,
)
from perpetua.pipelines.indoor.adam_contract import AdamActorRoutes
from perpetua.pipelines.indoor.layout_contract import (
    LayoutPolygon,
    LayoutRoom,
    SceneLayout,
)
from perpetua.pipelines.indoor.route_audit import (
    _audit,
    _audit_motion,
)
from perpetua.pipelines.indoor.route_domain import (
    _largest_connected_region,
    prepare_route_seed_domain,
)
from perpetua.pipelines.indoor.route_planner import (
    _attempt_seed,
    _sampling_zones,
)
from perpetua.pipelines.indoor.route_types import AdamRouteConfig


def _room(room_id: str, left: float, right: float) -> LayoutRoom:
    return LayoutRoom(
        id=room_id,
        object_name=room_id,
        room_type="LivingRoom",
        level=0,
        polygon=LayoutPolygon(
            exterior=((left, 0.0), (right, 0.0), (right, 3.0), (left, 3.0)),
            holes=(),
        ),
        floor_z=0.0,
        ceiling_z=3.0,
    )


def _layout() -> SceneLayout:
    furnished = _room("furnished", 0.0, 3.0)
    neighbour = _room("neighbour", 3.0, 6.0)
    return SceneLayout(
        rooms=(furnished, neighbour),
        portals=(),
        obstacles=(),
        source_path=Path("layout.json"),
        sha256="test",
        furnished_room_ids=("furnished",),
    )


def test_single_room_sampling_scope_excludes_unfurnished_neighbour() -> None:
    zones = _sampling_zones(
        _layout(),
        region=np.ones((4, 7), dtype=bool),
        clearance=np.ones((4, 7), dtype=np.float32),
        origin=np.array((0.0, 0.0), dtype=np.float32),
        cell_size=1.0,
        controlled_motion_clearance=0.7,
        room_ids=("furnished",),
    )

    assert len(zones) == 1
    assert zones[0].room_ids == ("furnished",)
    assert np.all(zones[0].cells[:, 1] <= 3)


def test_adam_audit_requires_every_sample_and_midpoint_in_planning_mask() -> None:
    trajectories = np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    clearance = np.full((1, 3), 2.0, dtype=np.float32)
    planning_mask = np.array([[True, False, True]], dtype=bool)

    audit = _audit(
        trajectories,
        clearance=clearance,
        planning_mask=planning_mask,
        origin=(0.0, 0.0),
        cell_size=1.0,
        separation=1.2,
    )

    assert not audit["valid"]


def test_adam_audit_rejects_a_route_whose_final_frame_leaves_the_mask() -> None:
    """The last frame is a sample like any other; midpoints alone cannot cover it."""

    trajectories = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])
    clearance = np.full((1, 4), 2.0, dtype=np.float32)
    planning_mask = np.array([[True, True, True, False]], dtype=bool)

    audit = _audit(
        trajectories,
        clearance=clearance,
        planning_mask=planning_mask,
        origin=(0.0, 0.0),
        cell_size=1.0,
        separation=1.2,
    )

    assert not audit["valid"]


def test_adam_motion_audit_uses_permissive_hard_caps() -> None:
    config = AdamRouteConfig()
    audit = _audit_motion(
        np.array([config.hard_max_route_speed_mps]),
        np.array([config.hard_max_acceleration_mps2]),
        np.array([config.hard_max_lateral_acceleration_mps2]),
        max_speed=config.hard_max_route_speed_mps,
        max_along_acceleration=config.hard_max_acceleration_mps2,
        max_lateral_acceleration=config.hard_max_lateral_acceleration_mps2,
    )

    assert audit["motion_valid"]

    for speed, along, lateral in (
        (config.hard_max_route_speed_mps + 0.01, 0.0, 0.0),
        (0.0, config.hard_max_acceleration_mps2 + 0.01, 0.0),
        (0.0, 0.0, config.hard_max_lateral_acceleration_mps2 + 0.01),
    ):
        rejected = _audit_motion(
            np.array([speed]),
            np.array([along]),
            np.array([lateral]),
            max_speed=config.hard_max_route_speed_mps,
            max_along_acceleration=config.hard_max_acceleration_mps2,
            max_lateral_acceleration=config.hard_max_lateral_acceleration_mps2,
        )

        assert not rejected["motion_valid"]


def test_adam_domain_keeps_only_its_largest_reachable_island() -> None:
    planning_mask = np.array(
        [
            [True, True, False, True],
            [True, True, False, False],
        ],
        dtype=bool,
    )

    connected = _largest_connected_region(planning_mask)

    np.testing.assert_array_equal(
        connected,
        np.array([[True, True, False, False], [True, True, False, False]]),
    )


def test_adam_domain_selects_component_after_room_and_clearance_filtering() -> None:
    selected = _room("selected", 5.0, 7.0)
    larger_neighbour = _room("larger-neighbour", 0.0, 3.0)
    layout = SceneLayout(
        rooms=(selected, larger_neighbour),
        portals=(),
        obstacles=(),
        source_path=Path("layout.json"),
        sha256="test",
        furnished_room_ids=(selected.id,),
    )
    heights = np.zeros((3, 8), dtype=float)
    heights[:, 4] = np.nan
    normals = np.zeros((3, 8, 3), dtype=float)
    normals[..., 2] = 1.0
    grid = NavigationGrid.from_samples(
        heights,
        normals,
        config=NavigationConfig(
            cell_size=1.0,
            origin=(0.0, 0.0),
            minimum_headroom=0.0,
        ),
    )
    navigation = NavigationBuild(
        bounds=SamplingBounds(
            minimum=np.array((0.0, 0.0, -1.0)),
            maximum=np.array((7.0, 2.0, 1.0)),
        ),
        samples=grid.samples,
        grid=grid,
    )

    domain = prepare_route_seed_domain(
        navigation,
        layout,
        controlled_motion_clearance=0.4,
        room_ids=(selected.id,),
    )

    expected = np.zeros((3, 8), dtype=bool)
    expected[:, 5:] = True
    np.testing.assert_array_equal(domain.region, expected)
    assert domain.room_ids == (selected.id,)


def test_adam_attempts_use_fresh_deterministic_seeds() -> None:
    seeds = tuple(_attempt_seed(41, attempt) for attempt in range(1, 4))
    assert seeds == tuple(_attempt_seed(41, attempt) for attempt in range(1, 4))
    assert len(set(seeds)) == 3
    assert 41 not in seeds


def test_adam_contract_builds_a_dense_actor_route_without_legacy_policy_inputs() -> None:
    routes = AdamActorRoutes(
        trajectories_world=np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]),
        clearance_metres=np.array([[0.70, 1.25]]),
        layer=0,
        diagnostics={},
    )

    route = routes.actor_route(0)

    np.testing.assert_allclose(route.positions_world, routes.trajectories_world[0])
    np.testing.assert_allclose(route.clearance_metres, routes.clearance_metres[0])
    assert route.frames == (0, 1)
