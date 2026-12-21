from __future__ import annotations

import numpy as np
import pytest

import perpetua.pipelines.indoor.camera.objective as camera_adam
from perpetua.pipelines.indoor.camera.config import (
    CameraPlannerConfig,
    SingleRoomSDFAdamConfig,
)
from perpetua.pipelines.indoor.camera.objective import (
    _objective,
    _population_objective,
    _stable_power_norm,
)
from perpetua.pipelines.indoor.camera.sdf import SingleRoomSDF


@pytest.fixture(scope="module")
def torch():
    return pytest.importorskip("torch")


def _planner(frame_count: int) -> CameraPlannerConfig:
    return CameraPlannerConfig(
        start_frame=1,
        end_frame=frame_count,
        spline_knots=4,
        device="cuda:0",
    )


def _components(torch, poses, *, config=None):
    frame_count = poses.shape[1]
    sdf = SingleRoomSDF(
        "room",
        np.full(3, -8.0, dtype=np.float32),
        1.0,
        np.ones((20, 20, 20), dtype=np.float32),
    )
    view_count = poses.shape[0]
    lower = torch.tensor((-0.25, -0.25, 0.0)).repeat(view_count, frame_count, 1)
    upper = torch.tensor((0.25, 0.25, 2.0)).repeat(view_count, frame_count, 1)
    return _objective(
        torch,
        torch.nn.functional,
        poses,
        lower,
        upper,
        torch.as_tensor(sdf.values)[None, None],
        sdf,
        _planner(frame_count),
        SingleRoomSDFAdamConfig(iterations=1) if config is None else config,
        all_bounds_min=lower[:1],
        all_bounds_max=upper[:1],
    )


def _poses_from_positions(torch, positions):
    poses = torch.zeros((*positions.shape[:-1], 6), dtype=positions.dtype)
    poses[..., :3] = positions
    poses[..., 3] = torch.atan2(-positions[..., 1], -positions[..., 0])
    return poses


def _require_component(components, name):
    assert name in components, f"the objective must report {name!r}"
    return components[name]


def test_stable_power_norm_has_finite_near_zero_backward(torch):
    values = torch.tensor(
        ((3.0e-6, 2.0e-6, 0.0), (0.0, 0.0, 0.0)),
        requires_grad=True,
    )

    result = _stable_power_norm(torch, values, order=4.0, dim=1)
    result.sum().backward()

    expected = torch.linalg.vector_norm(values.detach(), ord=4.0, dim=1)
    torch.testing.assert_close(result, expected)
    assert torch.isfinite(values.grad).all()
    assert result[1] == 0.0


def test_population_objective_keeps_camera_candidates_independent(torch):
    frame_count = 16
    planner = _planner(frame_count)
    config = SingleRoomSDFAdamConfig(
        iterations=1,
        temporal_blur_seconds=0.01,
    )
    sdf = SingleRoomSDF(
        "room",
        np.full(3, -8.0, dtype=np.float32),
        1.0,
        np.ones((20, 20, 20), dtype=np.float32),
    )
    lower = torch.tensor((-0.25, -0.25, 0.0)).repeat(4, frame_count, 1)
    upper = torch.tensor((0.25, 0.25, 2.0)).repeat(4, frame_count, 1)
    positions = torch.tensor(
        (
            (3.0, 0.0, 1.0),
            (0.0, 3.0, 1.0),
            (-3.0, 0.0, 1.0),
            (0.0, -3.0, 1.0),
        )
    )[:, None].expand(-1, frame_count, -1)
    poses = _poses_from_positions(torch, positions)
    population = torch.stack((poses, poses.clone()))
    focused_lower = lower[None].repeat(2, 1, 1, 1)
    focused_upper = upper[None].repeat(2, 1, 1, 1)
    focused_lower[1, ..., 2] += 4.0
    focused_upper[1, ..., 2] += 4.0

    totals, components, geometry = _population_objective(
        torch,
        torch.nn.functional,
        population,
        focused_lower,
        focused_upper,
        torch.as_tensor(sdf.values)[None, None],
        sdf,
        planner,
        config,
        all_bounds_min=lower[:1],
        all_bounds_max=upper[:1],
    )

    assert totals.shape == (2,)
    assert all(value.shape == (2,) for value in components.values())
    assert geometry["positions"].shape == (2, 4, frame_count, 3)
    torch.testing.assert_close(
        geometry["actor_centers"][0],
        (lower + upper) * 0.5,
    )
    torch.testing.assert_close(
        geometry["actor_centers"][1],
        (lower + upper) * 0.5 + torch.tensor((0.0, 0.0, 4.0)),
    )
    assert totals[0] != totals[1]


def test_population_objective_rejects_shared_focused_actor_bounds(torch):
    frame_count = 4
    poses = torch.zeros((2, 4, frame_count, 6))
    bounds = torch.zeros((4, frame_count, 3))
    sdf = SingleRoomSDF(
        "room",
        np.full(3, -8.0, dtype=np.float32),
        1.0,
        np.ones((20, 20, 20), dtype=np.float32),
    )

    with pytest.raises(
        ValueError,
        match="focused actor bounds must have shape",
    ):
        _population_objective(
            torch,
            torch.nn.functional,
            poses,
            bounds,
            bounds,
            torch.as_tensor(sdf.values)[None, None],
            sdf,
            _planner(frame_count),
            SingleRoomSDFAdamConfig(iterations=1),
            all_bounds_min=bounds[:1],
            all_bounds_max=bounds[:1],
        )


def test_roll_losses_prefer_upright_and_temporally_smooth_trajectories(torch):
    frame_count = 120
    positions = torch.tensor(
        (
            (3.0, 0.0, 1.0),
            (0.0, 3.0, 1.0),
            (-3.0, 0.0, 1.0),
            (0.0, -3.0, 1.0),
        ),
    )[:, None].expand(-1, frame_count, -1)
    upright = _poses_from_positions(torch, positions)
    persistent_roll = upright.clone()
    persistent_roll[..., 5] = np.deg2rad(8.0)

    upright_total, upright_components, _ = _components(torch, upright)
    persistent_total, persistent_components, _ = _components(
        torch, persistent_roll
    )

    assert torch.isfinite(upright_total)
    assert torch.isfinite(persistent_total)
    assert _require_component(
        persistent_components, "roll_level"
    ) > _require_component(upright_components, "roll_level")
    assert persistent_total > upright_total

    constant_roll = upright.clone()
    constant_roll[..., 5] = np.deg2rad(3.0)
    oscillating_roll = constant_roll.clone()
    oscillating_roll[..., 5] *= torch.where(
        torch.arange(frame_count) % 2 == 0,
        1.0,
        -1.0,
    )
    roll_config = SingleRoomSDFAdamConfig(
        iterations=1,
        temporal_blur_seconds=0.01,
    )
    constant_total, constant_components, _ = _components(
        torch, constant_roll, config=roll_config
    )
    oscillating_total, oscillating_components, _ = _components(
        torch, oscillating_roll, config=roll_config
    )

    assert torch.isfinite(constant_total)
    assert torch.isfinite(oscillating_total)
    assert _require_component(
        oscillating_components, "roll_smoothness"
    ) > _require_component(constant_components, "roll_smoothness")
    assert oscillating_total > constant_total


def test_clearance_is_quadratic_and_keeps_multiple_samples(torch, monkeypatch):
    config = SingleRoomSDFAdamConfig(
        iterations=1,
        sdf_clearance_calibration_metres=0.0,
        temporal_blur_seconds=0.01,
    )
    sampled_clearance = torch.ones((4, 4))
    monkeypatch.setattr(
        camera_adam,
        "_sample_sdf",
        lambda functional, field, points, sdf: sampled_clearance.to(points),
    )
    positions = torch.tensor((((3.0, 0.0, 1.0),) * 4,) * 4)
    poses = _poses_from_positions(torch, positions)

    sampled_clearance[0, 0] = 0.15
    _, shallow, _ = _components(torch, poses, config=config)
    sampled_clearance[0, 0] = 0.10
    _, deep, _ = _components(torch, poses, config=config)
    sampled_clearance[0, 1] = 0.10
    _, two_deep, _ = _components(torch, poses, config=config)

    torch.testing.assert_close(
        deep["clearance"],
        4.0 * shallow["clearance"],
        rtol=1.0e-4,
        atol=1.0e-6,
    )
    assert two_deep["clearance"] > deep["clearance"]


def test_clearance_loss_stays_finite_for_a_deep_violation(torch, monkeypatch):
    config = SingleRoomSDFAdamConfig(
        iterations=1,
        sdf_clearance_calibration_metres=0.0,
        temporal_blur_seconds=0.01,
    )
    monkeypatch.setattr(
        camera_adam,
        "_sample_sdf",
        lambda functional, field, points, sdf: torch.full(
            (4, 4), -5.0, device=points.device
        ),
    )
    positions = torch.tensor((((3.0, 0.0, 1.0),) * 4,) * 4)

    _, components, _ = _components(
        torch,
        _poses_from_positions(torch, positions),
        config=config,
    )

    assert torch.isfinite(components["clearance"])


def test_clearance_loss_keeps_pressure_on_multiple_bad_samples(torch, monkeypatch):
    config = SingleRoomSDFAdamConfig(
        iterations=1,
        sdf_clearance_calibration_metres=0.0,
        temporal_blur_seconds=0.01,
    )
    sampled_clearance = torch.ones((4, 4))
    sampled_clearance[0, 0] = 0.10
    monkeypatch.setattr(
        camera_adam,
        "_sample_sdf",
        lambda functional, field, points, sdf: sampled_clearance.to(points),
    )
    positions = torch.tensor((((3.0, 0.0, 1.0),) * 4,) * 4)
    poses = _poses_from_positions(torch, positions)

    _, one_bad, _ = _components(torch, poses, config=config)
    sampled_clearance[0, 1] = 0.10
    _, two_bad, _ = _components(torch, poses, config=config)

    assert two_bad["clearance"] > one_bad["clearance"]


def test_focused_actor_distance_replaces_projected_area(torch):
    config = SingleRoomSDFAdamConfig(
        iterations=1,
        temporal_blur_seconds=0.01,
    )

    def component_at(distance):
        positions = torch.zeros((4, 8, 3))
        positions[..., 0] = distance
        positions[..., 2] = 1.0
        _, components, _ = _components(
            torch,
            _poses_from_positions(torch, positions),
            config=config,
        )
        return components

    inside = component_at(3.0)
    too_close = component_at(0.5)
    too_far = component_at(7.0)

    assert "shot_area" not in inside
    assert "focused_actor_distance" in inside
    assert inside["focused_actor_distance"] < too_close["focused_actor_distance"]
    assert inside["focused_actor_distance"] < too_far["focused_actor_distance"]


@pytest.mark.parametrize(
    "component_name",
    (
        "motion_translation",
        "motion_rotation",
        "motion_direction_change",
    ),
)
def test_motion_target_is_penalized_per_view(torch, component_name):
    frame_count = 16
    frames = torch.arange(frame_count, dtype=torch.float32)
    positions = torch.tensor(
        (
            (3.0, 0.0, 1.0),
            (0.0, 3.0, 1.0),
            (-3.0, 0.0, 1.0),
            (0.0, -3.0, 1.0),
        ),
    )[:, None].expand(-1, frame_count, -1).clone()
    positions[..., 0] += 0.05 * frames
    compliant_poses = torch.zeros((4, frame_count, 6), dtype=torch.float32)
    compliant_poses[..., :3] = positions
    compliant_poses[..., 3] = torch.where(
        frames % 2 == 0,
        1.0,
        -1.0,
    )

    partly_static_poses = compliant_poses.clone()
    partly_static_poses[2:] = partly_static_poses[2:, :1]
    config = SingleRoomSDFAdamConfig(
        iterations=1,
        temporal_blur_seconds=0.01,
        direction_lag_seconds=0.01,
    )

    _, compliant_components, _ = _components(
        torch, compliant_poses, config=config
    )
    _, partly_static_components, _ = _components(
        torch, partly_static_poses, config=config
    )

    assert (
        partly_static_components[component_name]
        > compliant_components[component_name] + 0.4
    )
