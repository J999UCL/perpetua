import sys
from dataclasses import replace
from pathlib import Path

import pytest
from infinigen2.exporters.render_cycles import DenoiseMode

from perpetua.pipelines.shared.render.config import RenderConfig
from perpetua.pipelines.shared.render.metadata import (
    config_record,
    record_digest,
)


def _config(tmp_path: Path, **kwargs) -> RenderConfig:
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    values = dict(
        scene_path=scene_path,
        output_root=tmp_path / "renders",
        camera_names=("camera",),
        start_frame=1,
        end_frame=1,
        fps=30,
        width=640,
        height=360,
        samples=1,
        exr_reader_python=Path(sys.executable),
        denoise_mode=DenoiseMode.OPTIX,
    )
    values.update(kwargs)
    return RenderConfig(**values)


def test_persistent_data_defaults_to_enabled(tmp_path: Path) -> None:
    config = _config(tmp_path)

    assert config.persistent_data is True
    assert config.device_type == "OPTIX"


def test_persistent_data_can_be_disabled(tmp_path: Path) -> None:
    config = _config(tmp_path, persistent_data=False)

    assert config.persistent_data is False


def test_static_preprocess_defaults_are_explicit(tmp_path: Path) -> None:
    config = _config(tmp_path)

    assert config.static_preprocess is True
    assert config.static_culling == "tagged"
    assert isinstance(config.culling_margin_m, float)
    assert config.culling_margin_m >= 0.0


@pytest.mark.parametrize(
    "field, value",
    [
        ("persistent_data", False),
        ("static_preprocess", False),
        ("static_culling", "off"),
        ("culling_margin_m", 0.25),
    ],
)
def test_render_config_digest_includes_preprocess_options(
    tmp_path: Path, field: str, value: object
) -> None:
    config = _config(tmp_path)
    changed = replace(config, **{field: value})

    assert record_digest(config_record(config)) != record_digest(config_record(changed))
