from pathlib import Path
from types import SimpleNamespace

import pytest

from perpetua.pipelines.shared.render import worker
from perpetua.pipelines.shared.render.config import RenderConfig


def _config(tmp_path: Path, **overrides: object) -> RenderConfig:
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    values = {
        "scene_path": scene_path,
        "output_root": tmp_path / "render",
        "camera_names": ("Camera_View0", "Camera_View1"),
        "start_frame": 3,
        "end_frame": 4,
        "fps": 30,
        "width": 520,
        "height": 520,
        "samples": 1,
        "exr_reader_python": None,
        "output_passes": ("rgb",),
    }
    values.update(overrides)
    return RenderConfig(**values)


def test_render_multiview_calls_native_renderer_once_for_all_cameras(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = _config(tmp_path)
    camera_objects = tuple(SimpleNamespace(name=name) for name in config.camera_names)
    cameras = tuple(SimpleNamespace(item=lambda obj=obj: obj) for obj in camera_objects)
    calls = []
    progress = []

    def fake_render(**kwargs) -> None:
        calls.append(kwargs)
        for frame in range(kwargs["frame_start"], kwargs["frame_end"] + 1):
            kwargs["on_frame_complete"](frame, {})

    monkeypatch.setattr(worker, "render_rgbd_multiview_sequence", fake_render)

    worker.render_multiview(
        config,
        cameras,
        completed_offset=2,
        total_units=4,
        progress_callback=progress.append,
    )

    assert len(calls) == 1
    assert calls[0]["cameras"] == camera_objects
    assert calls[0]["device"] == "OPTIX"
    assert [event["completed"] for event in progress] == [3, 4]


def test_render_config_rejects_non_optix_backend(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be OPTIX"):
        _config(tmp_path, device_type="CUDA")
