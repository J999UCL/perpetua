from __future__ import annotations

import pytest

from perpetua.pipelines.indoor.camera.config import SingleRoomSDFAdamConfig
from perpetua.pipelines.indoor.config import (
    _single_room_sdf_adam_config,
)
from perpetua.pipelines.indoor.types import IndoorPipelineConfig


def _indoor(*, room_type: str | None) -> IndoorPipelineConfig:
    return IndoorPipelineConfig(seed=1, room_type=room_type)


def test_multi_room_never_gets_a_config_even_if_absent():
    assert _single_room_sdf_adam_config(None, _indoor(room_type=None)) is None


def test_multi_room_rejects_an_explicit_single_room_sdf_adam_table():
    with pytest.raises(ValueError, match="only supported for single_room"):
        _single_room_sdf_adam_config({}, _indoor(room_type=None))


def test_single_room_defaults_when_no_table_is_provided():
    config = _single_room_sdf_adam_config(None, _indoor(room_type="LivingRoom"))
    assert config == SingleRoomSDFAdamConfig()


def test_single_room_applies_table_overrides():
    config = _single_room_sdf_adam_config(
        {"iterations": 42}, _indoor(room_type="LivingRoom")
    )
    assert config is not None
    assert config.iterations == 42
    assert config.learning_rate == SingleRoomSDFAdamConfig().learning_rate


def test_single_room_rejects_unknown_table_fields():
    with pytest.raises(ValueError):
        _single_room_sdf_adam_config(
            {"not_a_real_field": 1}, _indoor(room_type="LivingRoom")
        )
