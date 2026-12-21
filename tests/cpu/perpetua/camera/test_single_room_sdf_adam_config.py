from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from perpetua.pipelines.indoor.camera.config import (
    SingleRoomSDFAdamConfig,
)

ROOT = Path(__file__).resolve().parents[4]


def test_default_seed_sampling_config_is_exposed_and_validated() -> None:
    defaults_path = (
        ROOT
        / "configs"
        / "defaults"
        / "indoor"
        / "camera"
        / "single-room-sdf-adam.toml"
    )
    section = tomllib.loads(defaults_path.read_text(encoding="utf-8"))[
        "single_room_sdf_adam"
    ]
    expected = {
        "seed_batch_size": 16,
        "seed_candidate_count": 4096,
        "seed_bearing_bin_count": 16,
        "seed_speed_metres_per_second": 0.60,
        "seed_minimum_step_scale": 0.50,
        "seed_maximum_step_scale": 1.50,
        "seed_navigation_samples_per_cell": 4.0,
    }

    assert expected.keys() <= section.keys()
    assert {name: section[name] for name in expected} == expected
    config = SingleRoomSDFAdamConfig(**section)
    assert {name: getattr(config, name) for name in expected} == expected
    assert config.clearance_norm_order == 4.0
    assert config.focused_actor_min_distance_metres == 1.25
    assert config.focused_actor_max_distance_metres == 6.0
    assert config.focused_actor_distance_scale_metres == 1.0
    assert config.actor_clearance_scale_metres == 0.10
    assert "minimum_area_fraction" not in section
    assert "maximum_area_fraction" not in section
    assert "actor_clearance_exponential_scale_metres" not in section

    for name in expected:
        with pytest.raises(ValueError, match=name):
            SingleRoomSDFAdamConfig(**{name: 0})

    for minimum, maximum in ((1.0, 1.0), (1.1, 1.0)):
        with pytest.raises(ValueError):
            SingleRoomSDFAdamConfig(
                seed_minimum_step_scale=minimum,
                seed_maximum_step_scale=maximum,
            )
