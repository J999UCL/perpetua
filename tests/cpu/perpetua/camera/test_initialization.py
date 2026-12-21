from types import SimpleNamespace

import numpy as np

from perpetua.pipelines.indoor.camera import initialization
from perpetua.pipelines.indoor.camera.actor_focus import (
    ActorFocusConfig,
)
from perpetua.pipelines.indoor.camera.config import (
    CameraPlannerConfig,
    SingleRoomSDFAdamConfig,
)
from perpetua.pipelines.indoor.camera.initialization import (
    _project_initial_poses,
)
from perpetua.pipelines.indoor.camera.sdf import SingleRoomSDF
from perpetua.pipelines.indoor.camera.types import MultiActorMotion


def test_actor_aware_controls_are_available_to_production_initialization(
    monkeypatch,
    tmp_path,
) -> None:
    sdf = SingleRoomSDF(
        room_id="room_0/0",
        origin=np.zeros(3, dtype=np.float32),
        voxel_size=0.5,
        values=np.ones((3, 12, 12), dtype=np.float32),
    )
    navigation = SimpleNamespace(
        grid=SimpleNamespace(
            num_layers=1,
            clearance=np.ones((1, 12, 12), dtype=np.float32),
            config=SimpleNamespace(cell_size=0.5, origin=(0.25, 0.25)),
        )
    )
    routes = SimpleNamespace(
        layer=0,
        trajectories_world=np.zeros((1, 60, 3), dtype=np.float32),
    )
    monkeypatch.setattr(
        "perpetua.pipelines.indoor.navigation_cache.load_navigation_cache",
        lambda _path: navigation,
    )
    monkeypatch.setattr(initialization.AdamActorRoutes, "load", lambda _path: routes)

    centres = np.full((1, 60, 3), (3.0, 3.0, 0.5), dtype=np.float32)
    actor_population = MultiActorMotion(centres - 0.1, centres + 0.1)
    domain, shared_diagnostics = initialization._prepare_actor_aware_seed_domain(
        sdf,
        CameraPlannerConfig(
            end_frame=60,
            view_count=1,
            spline_knots=4,
            device="cuda:0",
        ),
        SingleRoomSDFAdamConfig(seed_candidate_count=256),
        navigation_cache_path=tmp_path / "navigation_cache.npz",
        route_plan_path=tmp_path / "adam_route_plan.json",
        actor_population=actor_population,
    )
    controls, knot_frames, focus, diagnostics = (
        initialization._actor_aware_seed_controls(
            domain,
            CameraPlannerConfig(
                end_frame=60,
                view_count=1,
                spline_knots=4,
                device="cuda:0",
            ),
            SingleRoomSDFAdamConfig(seed_candidate_count=256),
            actor_focus=ActorFocusConfig(),
            initial_actor_per_view=None,
            progress_callback=None,
        )
    )

    assert shared_diagnostics["strategy"] == (
        "joint_actor_focus_navigation_grid_spline_controls"
    )
    assert shared_diagnostics["post_selection_validation"] == "disabled"
    assert len(shared_diagnostics["reachability_edge_count_per_interval"]) == 3
    assert len(shared_diagnostics["reachability_mean_degree_per_interval"]) == 3
    assert shared_diagnostics["actor_navigation_los_check_count"] > 0
    assert shared_diagnostics["transition_navigation_los_check_count"] > 0
    assert shared_diagnostics["shared_preparation_ms"] >= 0.0
    assert controls.shape == (1, 4, 3)
    assert focus.shape == (1, 4)
    assert knot_frames.tolist() == [0, 20, 39, 59]
    assert diagnostics["strategy"] == (
        "joint_actor_focus_navigation_grid_spline_controls"
    )
    assert diagnostics["selected_candidate_indices"]


def test_shared_seed_preparation_loads_route_geometry_once(monkeypatch, tmp_path) -> None:
    sdf = SingleRoomSDF(
        room_id="room_0/0",
        origin=np.zeros(3, dtype=np.float32),
        voxel_size=0.5,
        values=np.ones((3, 12, 12), dtype=np.float32),
    )
    navigation = SimpleNamespace(
        grid=SimpleNamespace(
            num_layers=1,
            clearance=np.ones((1, 12, 12), dtype=np.float32),
            config=SimpleNamespace(cell_size=0.5, origin=(0.25, 0.25)),
        )
    )
    routes = SimpleNamespace(
        layer=0,
        trajectories_world=np.zeros((1, 60, 3), dtype=np.float32),
    )
    loads = {"navigation": 0, "route": 0}

    def load_navigation(_path):
        loads["navigation"] += 1
        return navigation

    def load_routes(_path):
        loads["route"] += 1
        return routes

    monkeypatch.setattr(
        "perpetua.pipelines.indoor.navigation_cache.load_navigation_cache",
        load_navigation,
    )
    monkeypatch.setattr(initialization.AdamActorRoutes, "load", load_routes)
    centres = np.full((1, 60, 3), (3.0, 3.0, 0.5), dtype=np.float32)

    domain, _diagnostics = initialization._prepare_actor_aware_seed_domain(
        sdf,
        CameraPlannerConfig(
            end_frame=60,
            view_count=1,
            spline_knots=4,
            device="cuda:0",
        ),
        SingleRoomSDFAdamConfig(seed_candidate_count=256),
        navigation_cache_path=tmp_path / "navigation_cache.npz",
        route_plan_path=tmp_path / "adam_route_plan.json",
        actor_population=MultiActorMotion(centres - 0.1, centres + 0.1),
    )

    for seed in range(16):
        initialization._actor_aware_seed_controls(
            domain,
            CameraPlannerConfig(
                end_frame=60,
                view_count=1,
                spline_knots=4,
                device="cuda:0",
                seed=seed,
            ),
            SingleRoomSDFAdamConfig(seed_candidate_count=256),
            actor_focus=ActorFocusConfig(),
            initial_actor_per_view=None,
            progress_callback=None,
        )

    assert loads == {"navigation": 1, "route": 1}


def test_camera_seed_projection_handles_the_whole_population_at_once() -> None:
    sdf = SingleRoomSDF(
        room_id="room_0/0",
        origin=np.zeros(3, dtype=np.float32),
        voxel_size=0.5,
        values=np.ones((3, 3, 3), dtype=np.float32),
    )
    poses = np.zeros((16, 4, 8, 6), dtype=np.float32)
    poses[..., :3] = 0.5

    projected = _project_initial_poses(poses, sdf, 0.5)

    assert projected.shape == poses.shape
    np.testing.assert_array_equal(projected, poses)


def test_focus_assignments_expand_independently_per_seed() -> None:
    focus_at_knots = np.array(
        (
            ((0, 1, 1),),
            ((2, 2, 0),),
        )
    )

    assignment = initialization._expand_focus_assignments(
        focus_at_knots,
        (0, 2, 5),
        6,
    )

    np.testing.assert_array_equal(
        assignment,
        (
            ((0, 0, 1, 1, 1, 1),),
            ((2, 2, 2, 2, 2, 0),),
        ),
    )
