from __future__ import annotations

import numpy as np
import pytest

from perpetua.pipelines.indoor.camera.config import (
    CameraPlannerConfig,
    SingleRoomSDFAdamConfig,
)
from perpetua.pipelines.indoor.camera.objective import _objective
from perpetua.pipelines.indoor.camera.sdf import SingleRoomSDF


@pytest.fixture(scope="module")
def torch():
    return pytest.importorskip("torch")


def test_actor_clearance_penalizes_camera_inside_actor_bounds(torch):
    frame_count = 8
    planner = CameraPlannerConfig(
        start_frame=1,
        end_frame=frame_count,
        spline_knots=4,
        device="cuda:0",
    )
    config = SingleRoomSDFAdamConfig(iterations=1, temporal_blur_seconds=0.01)
    assert config.actor_clearance_metres == 0.50
    assert config.actor_clearance_weight == 12.0

    positions = torch.zeros((4, frame_count, 3))
    positions[..., 0] = 3.0
    positions[..., 2] = 1.0
    poses = torch.zeros((4, frame_count, 6))
    poses[..., :3] = positions
    poses[..., 3] = np.pi
    focus_lower = torch.tensor((-0.25, -0.25, 0.0)).repeat(4, frame_count, 1)
    focus_upper = torch.tensor((0.25, 0.25, 2.0)).repeat(4, frame_count, 1)
    sdf = SingleRoomSDF(
        "room",
        np.full(3, -8.0, dtype=np.float32),
        1.0,
        np.ones((20, 20, 20), dtype=np.float32),
    )

    def evaluate(actor_x: float):
        center = torch.zeros((1, frame_count, 3))
        center[..., 0] = actor_x
        center[..., 2] = 1.0
        return _objective(
            torch,
            torch.nn.functional,
            poses,
            focus_lower,
            focus_upper,
            torch.as_tensor(sdf.values)[None, None],
            sdf,
            planner,
            config,
            all_bounds_min=center - 0.3,
            all_bounds_max=center + 0.3,
        )

    colliding_total, colliding_components, _ = evaluate(3.0)
    clear_total, clear_components, _ = evaluate(10.0)

    assert colliding_components["actor_clearance"] > clear_components["actor_clearance"]
    assert clear_components["actor_clearance"] < 1.0e-3
    assert colliding_total > clear_total

    _, shallow, _ = evaluate(3.7)
    _, deep, _ = evaluate(3.6)
    torch.testing.assert_close(
        deep["actor_clearance"],
        4.0 * shallow["actor_clearance"],
        rtol=1.0e-4,
        atol=1.0e-6,
    )
