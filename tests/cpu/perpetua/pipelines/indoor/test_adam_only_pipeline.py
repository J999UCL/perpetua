from pathlib import Path

import pytest

from perpetua.pipelines.indoor.actor.config import ActorPipelineConfig
from perpetua.pipelines.indoor.actor.runtime_io import (
    split_segment_frames,
)
from perpetua.pipelines.indoor.config import (
    RouteConfig,
    load_indoor_manifest_config,
)
from perpetua.pipelines.indoor.route_types import AdamRouteConfig


def test_indoor_route_and_actor_configs_expose_only_current_adam_inputs():
    route_fields = set(RouteConfig.__dataclass_fields__)
    actor_fields = set(ActorPipelineConfig.__dataclass_fields__)

    assert "planner" not in route_fields
    assert "room_transition_rate_per_second" not in route_fields
    assert "route_pass_distance_metres" not in actor_fields
    assert "explore_house_layout" not in actor_fields
    assert {
        "navigation_cell_size",
        "navigation_radius",
        "controlled_motion_clearance",
        "expressive_motion_clearance",
        "maximum_navigation_layers",
    } <= route_fields


def test_adam_route_total_frames_and_prompt_frames_split_independently():
    route = AdamRouteConfig(total_frames=650)
    assert split_segment_frames(route.total_frames, 120) == (109, 109, 108, 108, 108, 108)


def test_indoor_manifest_ends_at_actor_with_camera_config_unselected(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("PERPETUA_DATA_ROOT", "/data")
    config = load_indoor_manifest_config(
        Path("configs/runs/indoor/single-room-workbench-360.toml"),
        run_root=Path("/tmp/perpetua-adam-manifest-test"),
    )
    assert config.run.stages == ("environment", "route", "actor")
    assert config.frame_count == 360
    assert config.adam_route is not None and config.adam_route.total_frames == 360
    assert config.adam_route.seed_batch_size == 16
    assert config.adam_route.seed_batch_size * len(config.adam_route.trial_grid()) == 64
    assert config.camera is not None
