import numpy as np
import pytest

from perpetua.pipelines.indoor.camera.config import (
    CameraPlannerConfig,
    SingleRoomSDFAdamConfig,
)
from perpetua.pipelines.indoor.camera.objective import (
    _objective,
    _stable_power_norm,
)
from perpetua.pipelines.indoor.camera.sdf import SingleRoomSDF


@pytest.fixture(scope="module")
def cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA PyTorch is unavailable")
    return torch, torch.device("cuda:0")


def _planner(frame_count=120):
    return CameraPlannerConfig(
        start_frame=1,
        end_frame=frame_count,
        spline_knots=4,
        device="cuda:0",
    )


def _safe_sdf():
    values = np.ones((20, 20, 20), dtype=np.float32)
    return SingleRoomSDF(
        "room",
        np.full(3, -8.0, dtype=np.float32),
        1.0,
        values,
    )


def _actor_bounds(torch, device, frame_count, view_count=4):
    lower = torch.tensor((-0.25, -0.25, 0.0), device=device)
    upper = torch.tensor((0.25, 0.25, 2.0), device=device)
    return (
        lower.repeat(view_count, frame_count, 1),
        upper.repeat(view_count, frame_count, 1),
    )


def _poses_from_positions(torch, positions):
    poses = torch.zeros(
        (*positions.shape[:-1], 6),
        dtype=positions.dtype,
        device=positions.device,
    )
    poses[..., :3] = positions
    poses[..., 3] = torch.atan2(-positions[..., 1], -positions[..., 0])
    return poses


def _components(torch, poses, *, field=None, config=None):
    planner = _planner(poses.shape[1])
    sdf = _safe_sdf()
    bounds_min, bounds_max = _actor_bounds(
        torch, poses.device, poses.shape[1]
    )
    if field is None:
        field = torch.as_tensor(sdf.values, device=poses.device)[None, None]
    total, components, geometry = _objective(
        torch,
        torch.nn.functional,
        poses,
        bounds_min,
        bounds_max,
        field,
        sdf,
        planner,
        SingleRoomSDFAdamConfig(iterations=1) if config is None else config,
        all_bounds_min=bounds_min[:1],
        all_bounds_max=bounds_max[:1],
    )
    return total, components, geometry


def _require_component(components, name):
    assert name in components, (
        f"the six-term objective must report the {name!r} component"
    )
    return components[name]


def test_stable_order_four_norm_fixes_near_zero_cuda_backward(cuda):
    torch, device = cuda
    values = torch.tensor(
        ((3.0e-6, 2.0e-6, 0.0), (0.0, 0.0, 0.0)),
        device=device,
        requires_grad=True,
    )

    result = _stable_power_norm(torch, values, order=4.0, dim=1)
    result.sum().backward()

    assert torch.isfinite(result).all()
    assert torch.isfinite(values.grad).all()


def test_six_term_objective_has_finite_dense_gradients_and_stationary_direction_deficit(
    cuda,
):
    torch, device = cuda
    frame_count = 120
    time = torch.linspace(0.0, 2.0 * torch.pi, frame_count, device=device)
    phases = torch.arange(4, device=device)[:, None] * (0.5 * torch.pi)
    positions = torch.stack(
        (
            3.0 * torch.cos(time[None] + phases),
            3.0 * torch.sin(time[None] + phases),
            1.5 + 0.2 * torch.sin(2.0 * time)[None].expand(4, -1),
        ),
        dim=-1,
    )
    poses = torch.nn.Parameter(_poses_from_positions(torch, positions))
    with torch.no_grad():
        poses[..., 3] += 0.08 * torch.sin(3.0 * time)
        poses[..., 4] = 0.04 * torch.cos(2.0 * time)
        poses[..., 5] = 0.05 * torch.sin(time)

    total, components, _ = _components(torch, poses)
    required = {
        "shot",
        "motion",
        "motion_translation",
        "motion_rotation",
        "motion_direction_change",
        "motion_footprint",
        "motion_revisit",
        "diversity",
        "clearance",
    }
    assert required <= components.keys()
    total.backward()

    assert torch.isfinite(total)
    assert torch.isfinite(poses.grad).all()
    assert poses.grad[..., :3].abs().sum() > 0.0
    assert poses.grad[..., 3:].abs().sum() > 0.0

    stationary = poses.detach()[:, :1].expand(-1, frame_count, -1).clone()
    _, stationary_components, _ = _components(torch, stationary)
    direction_deficit = _require_component(
        stationary_components, "motion_direction_change"
    )
    assert torch.isfinite(direction_deficit)
    assert direction_deficit > 0.0


def test_motion_rewards_broad_low_frequency_motion_and_direction_change(cuda):
    torch, device = cuda
    frame_count = 120
    time = torch.linspace(0.0, 1.0, frame_count, device=device)

    broad_x = 3.0 + 0.8 * torch.sin(2.0 * torch.pi * time)
    jitter_x = 3.0 + 0.8 * torch.where(
        torch.arange(frame_count, device=device) % 2 == 0,
        1.0,
        -1.0,
    )
    broad_positions = torch.stack(
        (broad_x, torch.zeros_like(time), torch.ones_like(time)), dim=-1
    )[None].expand(4, -1, -1)
    jitter_positions = torch.stack(
        (jitter_x, torch.zeros_like(time), torch.ones_like(time)), dim=-1
    )[None].expand(4, -1, -1)

    _, broad, _ = _components(
        torch, _poses_from_positions(torch, broad_positions)
    )
    _, jitter, jitter_geometry = _components(
        torch, _poses_from_positions(torch, jitter_positions)
    )
    assert _require_component(broad, "motion_translation") < _require_component(
        jitter, "motion_translation"
    )
    raw_step = torch.linalg.vector_norm(
        jitter_positions[:, 1:] - jitter_positions[:, :-1],
        dim=-1,
    ).amax()
    output_step = torch.linalg.vector_norm(
        jitter_geometry["positions"][:, 1:]
        - jitter_geometry["positions"][:, :-1],
        dim=-1,
    ).amax()
    assert output_step < 0.1 * raw_step

    straight_positions = torch.stack(
        (
            2.0 + 4.0 * time,
            torch.zeros_like(time),
            torch.ones_like(time),
        ),
        dim=-1,
    )[None].expand(4, -1, -1)
    angle = 2.0 * torch.pi * time
    curved_positions = torch.stack(
        (
            3.0 + torch.cos(angle),
            torch.sin(angle),
            torch.ones_like(time),
        ),
        dim=-1,
    )[None].expand(4, -1, -1)
    _, straight, _ = _components(
        torch, _poses_from_positions(torch, straight_positions)
    )
    _, curved, _ = _components(
        torch, _poses_from_positions(torch, curved_positions)
    )
    assert _require_component(
        curved, "motion_direction_change"
    ) < _require_component(straight, "motion_direction_change")


def test_motion_footprint_penalizes_stationary_views_independently(cuda):
    torch, device = cuda
    frame_count = 120
    time = torch.linspace(0.0, 2.0 * torch.pi, frame_count, device=device)
    phases = torch.arange(4, device=device)[:, None] * (0.5 * torch.pi)
    moving_positions = torch.stack(
        (
            3.0 + 1.5 * torch.cos(time[None] + phases),
            1.5 * torch.sin(time[None] + phases),
            torch.ones((4, frame_count), device=device),
        ),
        dim=-1,
    )
    stationary_positions = moving_positions[:, :1].expand(-1, frame_count, -1)
    one_stationary_positions = moving_positions.clone()
    one_stationary_positions[0] = stationary_positions[0]

    _, moving, _ = _components(
        torch, _poses_from_positions(torch, moving_positions)
    )
    _, one_stationary, _ = _components(
        torch, _poses_from_positions(torch, one_stationary_positions)
    )
    _, stationary, _ = _components(
        torch, _poses_from_positions(torch, stationary_positions)
    )

    assert _require_component(moving, "motion_footprint") < _require_component(
        one_stationary, "motion_footprint"
    )
    assert _require_component(
        one_stationary, "motion_footprint"
    ) < _require_component(stationary, "motion_footprint")


def test_motion_revisit_penalizes_repeated_loops_with_the_same_footprint(cuda):
    torch, device = cuda
    frame_count = 120
    time = torch.linspace(0.0, 1.0, frame_count, device=device)
    angle = 2.0 * torch.pi * time

    broad_positions = torch.stack(
        (
            3.0 + 1.5 * torch.cos(angle),
            1.5 * torch.sin(angle),
            torch.ones_like(angle),
        ),
        dim=-1,
    )[None].expand(4, -1, -1)
    repeated_positions = torch.stack(
        (
            3.0 + 1.5 * torch.cos(4.0 * angle),
            1.5 * torch.sin(4.0 * angle),
            torch.ones_like(angle),
        ),
        dim=-1,
    )[None].expand(4, -1, -1)

    _, broad, broad_geometry = _components(
        torch,
        _poses_from_positions(torch, broad_positions),
        config=SingleRoomSDFAdamConfig(iterations=1, temporal_blur_seconds=0.01),
    )
    _, repeated, repeated_geometry = _components(
        torch,
        _poses_from_positions(torch, repeated_positions),
        config=SingleRoomSDFAdamConfig(iterations=1, temporal_blur_seconds=0.01),
    )

    assert torch.allclose(
        broad_geometry["spatial_footprint_metres"],
        repeated_geometry["spatial_footprint_metres"],
        rtol=0.05,
    )
    assert _require_component(repeated, "motion_revisit") > _require_component(
        broad, "motion_revisit"
    )


def test_clearance_uses_worst_frame_and_diversity_repels_duplicate_views(cuda):
    torch, device = cuda
    frame_count = 120
    safe_field = torch.ones(
        (1, 1, 20, 20, 20), dtype=torch.float32, device=device
    )
    unsafe_field = safe_field.clone()
    unsafe_field[..., 9] = -1.0

    safe_positions = torch.zeros((4, frame_count, 3), device=device)
    safe_positions[..., 2] = 1.0
    localized_unsafe = safe_positions.clone()
    localized_unsafe[:, 45:76, 0] = 1.0
    all_unsafe = safe_positions.clone()
    all_unsafe[..., 0] = 1.0

    _, localized_unsafe_components, _ = _components(
        torch,
        _poses_from_positions(torch, localized_unsafe),
        field=unsafe_field,
    )
    _, all_unsafe_components, _ = _components(
        torch,
        _poses_from_positions(torch, all_unsafe),
        field=unsafe_field,
    )
    localized_loss = _require_component(
        localized_unsafe_components, "clearance"
    )
    all_frames_loss = _require_component(all_unsafe_components, "clearance")
    assert localized_loss > 0.05 * all_frames_loss

    duplicate_positions = torch.tensor(
        (3.0, 0.0, 1.0), device=device
    ).expand(4, frame_count, 3)
    separated_positions = torch.tensor(
        (
            (3.0, 0.0, 1.0),
            (0.0, 3.0, 1.0),
            (-3.0, 0.0, 1.0),
            (0.0, -3.0, 1.0),
        ),
        device=device,
    )[:, None].expand(-1, frame_count, -1)
    _, duplicate, _ = _components(
        torch,
        _poses_from_positions(torch, duplicate_positions),
        field=safe_field,
    )
    _, separated, _ = _components(
        torch,
        _poses_from_positions(torch, separated_positions),
        field=safe_field,
    )
    assert _require_component(duplicate, "diversity") > _require_component(
        separated, "diversity"
    )


def test_clearance_barrier_sharply_repels_positions_inside_twenty_centimetres(
    cuda,
):
    torch, device = cuda
    frame_count = 120
    positions = torch.zeros((4, frame_count, 3), device=device)
    positions[..., 2] = 1.0
    config = SingleRoomSDFAdamConfig(
        iterations=1,
        clearance_metres=0.20,
        sdf_clearance_calibration_metres=0.0,
    )

    def clearance_at(distance):
        field = torch.full(
            (1, 1, 20, 20, 20),
            distance,
            dtype=torch.float32,
            device=device,
        )
        _, components, _ = _components(
            torch,
            _poses_from_positions(torch, positions),
            field=field,
            config=config,
        )
        return _require_component(components, "clearance")

    outside = clearance_at(0.30)
    halfway_inside = clearance_at(0.15)
    close_to_surface = clearance_at(0.10)

    assert outside < 0.1 * halfway_inside
    assert close_to_surface > 3.0 * halfway_inside


def test_clearance_calibration_compensates_for_sdf_overestimation(cuda):
    torch, device = cuda
    frame_count = 120
    positions = torch.zeros((4, frame_count, 3), device=device)
    positions[..., 2] = 1.0
    field = torch.full(
        (1, 1, 20, 20, 20),
        0.33,
        dtype=torch.float32,
        device=device,
    )

    def clearance_with(calibration):
        _, components, _ = _components(
            torch,
            _poses_from_positions(torch, positions),
            field=field,
            config=SingleRoomSDFAdamConfig(
                iterations=1,
                clearance_metres=0.20,
                sdf_clearance_calibration_metres=calibration,
            ),
        )
        return _require_component(components, "clearance")

    uncalibrated = clearance_with(0.0)
    calibrated = clearance_with(0.30)

    assert calibrated > 100.0 * uncalibrated
