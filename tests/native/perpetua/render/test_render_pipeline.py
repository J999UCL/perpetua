from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
import procfunc as pf
import pytest
from infinigen2.exporters.render_cycles import DenoiseMode

from perpetua.pipelines.shared.render import (
    blender_scene,
    output,
    pipeline,
    worker,
)
from perpetua.pipelines.shared.render.pipeline import RenderConfig


def _configure_scene() -> tuple[pf.MeshObject, pf.CameraObject]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = pf.ops.primitives.mesh_cube()
    camera = pf.ops.primitives.perspective_camera(focal_length_mm=35)
    camera.item().name = "camera_0_0"
    bpy.context.scene.camera = camera.item()
    return mesh, camera


def _config(tmp_path: Path, scene_path: Path, **kwargs) -> RenderConfig:
    values = dict(
        scene_path=scene_path,
        output_root=tmp_path / "renders",
        camera_names=("camera_0_0",),
        start_frame=1,
        end_frame=2,
        fps=30,
        width=640,
        height=360,
        samples=4,
        exr_reader_python=Path(sys.executable),
        min_samples=1,
        device_type="OPTIX",
        denoise_mode=DenoiseMode.OPTIX,
    )
    values.update(kwargs)
    return RenderConfig(**values)


def _write_rgb_and_camera(kwargs) -> None:
    root = Path(kwargs["output_root"])
    start, end = kwargs["frame_start"], kwargs["frame_end"]
    height, width = kwargs["resolution"][1], kwargs["resolution"][0]
    frames = np.arange(start, end + 1, dtype=np.float32)
    k = np.repeat(np.eye(3, dtype=np.float32)[None], len(frames), axis=0)
    t = np.repeat(np.eye(4, dtype=np.float32)[None], len(frames), axis=0)
    t[:, 0, 3] = frames
    hw = np.repeat(
        np.array([[height, width]], dtype=np.int32),
        len(frames),
        axis=0,
    )
    for camera in kwargs["cameras"]:
        directory = root / camera.name
        directory.mkdir(parents=True, exist_ok=True)
        if "rgb" in kwargs["output_passes"]:
            for frame in range(start, end + 1):
                (directory / f"{frame:04d}.jpg").write_bytes(b"jpeg")
        np.savez(directory / "camera.npz", K=k, T=t, HW=hw)


def _write_raw_ground_truth(kwargs) -> None:
    root = Path(kwargs["output_root"])
    for camera in kwargs["cameras"]:
        directory = root / camera.name
        for frame in range(kwargs["frame_start"], kwargs["frame_end"] + 1):
            if "depth" in kwargs["output_passes"]:
                (directory / f"depth_{frame:04d}.exr").write_bytes(b"depth")
            if "object_index" in kwargs["output_passes"]:
                (directory / f"object_{frame:04d}.exr").write_bytes(b"object")
    if "object_index" in kwargs["output_passes"]:
        (root / "object-index-table.json").write_text(
            json.dumps(["none", "Cube"])
        )


def _fake_postprocess(config: RenderConfig, _clip_ends: dict[str, float]) -> None:
    for camera_name in config.camera_names:
        directory = config.output_root / camera_name
        for frame in range(config.start_frame, config.end_frame + 1):
            if "depth" in config.output_passes:
                np.save(
                    directory / f"depth_{frame:04d}.npy",
                    np.ones((config.height, config.width), dtype=np.float32),
                )
                (directory / f"depth_{frame:04d}.exr").unlink()
            if "object_index" in config.output_passes:
                np.save(
                    directory / f"object_{frame:04d}.npy",
                    np.ones((config.height, config.width), dtype=np.uint32),
                )
                (directory / f"object_{frame:04d}.exr").unlink()


def _install_fake_renderers(monkeypatch, calls: list[tuple[str, int, int]]) -> None:
    monkeypatch.setattr(pipeline, "open_scene", lambda _path: None)

    def fake_render(**kwargs):
        calls.append(("render", kwargs["frame_start"], kwargs["frame_end"]))
        _write_rgb_and_camera(kwargs)
        _write_raw_ground_truth(kwargs)
        for frame in range(kwargs["frame_start"], kwargs["frame_end"] + 1):
            kwargs["on_frame_complete"](frame, {})
        return {}

    monkeypatch.setattr(worker, "render_rgbd_multiview_sequence", fake_render)
    monkeypatch.setattr(worker, "run_external_postprocessing", _fake_postprocess)


def test_render_saved_scene_uses_original_infinigen_renderer(
    monkeypatch, tmp_path: Path
) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(tmp_path, scene_path)
    calls = []
    captured_passes = []
    _install_fake_renderers(monkeypatch, calls)
    original_render = worker.render_rgbd_multiview_sequence

    def capture_render(**kwargs):
        captured_passes.append(kwargs["output_passes"])
        return original_render(**kwargs)

    monkeypatch.setattr(worker, "render_rgbd_multiview_sequence", capture_render)

    result = pipeline.render_saved_scene(config)

    assert result.frame_count == 2
    assert calls == [("render", 1, 2)]
    assert captured_passes == [("rgb", "depth", "object_index")]
    output.validate_camera_output(config, "camera_0_0")


def test_rgb_and_depth_share_one_cycles_render(monkeypatch, tmp_path: Path) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(
        tmp_path,
        scene_path,
        output_passes=("rgb", "depth"),
    )
    calls = []
    captured_passes = []
    _install_fake_renderers(monkeypatch, calls)
    original_render = worker.render_rgbd_multiview_sequence

    def capture_rgb(**kwargs):
        captured_passes.append(set(kwargs["output_passes"]))
        return original_render(**kwargs)

    monkeypatch.setattr(worker, "render_rgbd_multiview_sequence", capture_rgb)
    pipeline.render_saved_scene(config)

    assert calls == [("render", 1, 2)]
    assert captured_passes == [
        {"rgb", "depth"}
    ]
    output.validate_camera_output(config, "camera_0_0")


def test_rgb_only_skips_ground_truth_and_exr_postprocessing(
    monkeypatch, tmp_path: Path
) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(
        tmp_path,
        scene_path,
        output_passes=("rgb",),
        exr_reader_python=None,
    )
    calls = []
    _install_fake_renderers(monkeypatch, calls)
    monkeypatch.setattr(
        worker,
        "run_external_postprocessing",
        lambda *_args: pytest.fail("RGB-only render started EXR postprocessing"),
    )

    pipeline.render_saved_scene(config)

    assert calls == [("render", 1, 2)]
    directory = config.output_root / "camera_0_0"
    assert (directory / "0001.jpg").is_file()
    assert (directory / "camera.npz").is_file()
    assert not (directory / "depth_0001.npy").exists()
    assert not (directory / "object_0001.npy").exists()
    assert not (directory / "object-index-table.json").exists()


@pytest.mark.parametrize(
    ("selected_pass", "expected_file", "absent_file"),
    [
        ("depth", "depth_0001.npy", "object_0001.npy"),
        ("object_index", "object_0001.npy", "depth_0001.npy"),
    ],
)
def test_ground_truth_passes_are_independently_selectable(
    monkeypatch,
    tmp_path: Path,
    selected_pass: str,
    expected_file: str,
    absent_file: str,
) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(tmp_path, scene_path, output_passes=(selected_pass,))
    calls = []
    _install_fake_renderers(monkeypatch, calls)

    pipeline.render_saved_scene(config)

    assert calls == [("render", 1, 2)]
    directory = config.output_root / "camera_0_0"
    assert (directory / expected_file).is_file()
    assert not (directory / absent_file).exists()
    assert not (directory / "0001.jpg").exists()


def test_chunk_boundaries_and_camera_concatenation(monkeypatch, tmp_path: Path) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(tmp_path, scene_path, end_frame=7, chunk_size=3)
    calls = []
    _install_fake_renderers(monkeypatch, calls)

    pipeline.render_saved_scene(config)

    assert calls == [
        ("render", 1, 3),
        ("render", 4, 6),
        ("render", 7, 7),
    ]
    with np.load(config.output_root / "camera_0_0" / "camera.npz") as archive:
        assert archive["K"].shape == (7, 3, 3)
        assert archive["T"].shape == (7, 4, 4)
        np.testing.assert_array_equal(
            archive["K"],
            np.repeat(np.eye(3, dtype=np.float32)[None], 7, axis=0),
        )
        np.testing.assert_array_equal(archive["T"][:, 0, 3], np.arange(1, 8))


def test_resume_validates_and_skips_accepted_chunks(
    monkeypatch, tmp_path: Path
) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(tmp_path, scene_path, end_frame=7, chunk_size=3)
    calls = []
    _install_fake_renderers(monkeypatch, calls)
    original_render = worker.render_rgbd_multiview_sequence

    def fail_second_chunk(**kwargs):
        if kwargs["frame_start"] == 4:
            raise RuntimeError("interrupted")
        return original_render(**kwargs)

    monkeypatch.setattr(worker, "render_rgbd_multiview_sequence", fail_second_chunk)
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.render_saved_scene(config)
    assert (
        config.output_root / ".render-chunks" / "000001-000003" / "chunk.json"
    ).is_file()

    resumed_calls = []
    _install_fake_renderers(monkeypatch, resumed_calls)
    pipeline.render_saved_scene(replace(config, resume=True))

    assert resumed_calls == [
        ("render", 4, 6),
        ("render", 7, 7),
    ]


def test_resume_skips_chunks_after_scene_package_metadata_changes(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    package_manifest = tmp_path / "scene_package.json"
    package_manifest.write_text('{"schema_version": 3}\n', encoding="utf-8")
    config = _config(
        tmp_path,
        scene_path,
        end_frame=4,
        chunk_size=2,
        scene_package_manifest=package_manifest,
    )
    calls = []
    _install_fake_renderers(monkeypatch, calls)
    pipeline.render_saved_scene(config)
    assert calls == [("render", 1, 2), ("render", 3, 4)]

    package_manifest.write_text('{"schema_version": 4}\n', encoding="utf-8")
    resumed_calls = []
    _install_fake_renderers(monkeypatch, resumed_calls)
    monkeypatch.setattr(
        pipeline,
        "open_scene",
        lambda _path: pytest.fail("complete render resume opened the scene"),
    )
    pipeline.render_saved_scene(replace(config, resume=True))

    assert resumed_calls == []


def test_rgb_only_resume_skips_accepted_chunks(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(
        tmp_path,
        scene_path,
        end_frame=4,
        chunk_size=2,
        output_passes=("rgb",),
        exr_reader_python=None,
    )
    calls = []
    _install_fake_renderers(monkeypatch, calls)
    original_render = worker.render_rgbd_multiview_sequence

    def stop_after_first(**kwargs):
        if kwargs["frame_start"] == 3:
            raise RuntimeError("interrupted")
        return original_render(**kwargs)

    monkeypatch.setattr(worker, "render_rgbd_multiview_sequence", stop_after_first)
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.render_saved_scene(config)

    resumed_calls = []
    _install_fake_renderers(monkeypatch, resumed_calls)
    pipeline.render_saved_scene(replace(config, resume=True))

    assert resumed_calls == [("render", 3, 4)]


def test_mpeg4_encoding_runs_after_all_rgb_chunks(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(
        tmp_path,
        scene_path,
        end_frame=4,
        chunk_size=2,
        output_passes=("rgb",),
        exr_reader_python=None,
        encode_mpeg4=True,
        ffmpeg_path=sys.executable,
    )
    calls = []
    _install_fake_renderers(monkeypatch, calls)
    encoded = []

    def fake_encode(**kwargs):
        directory = kwargs["directory"]
        assert all(
            (directory / f"{frame:04d}.jpg").is_file() for frame in range(1, 5)
        )
        encoded.append(kwargs["camera_name"])
        (directory / "video.mp4").write_bytes(b"video")
        return directory / "video.mp4"

    monkeypatch.setattr(output, "encode_mpeg4", fake_encode)

    pipeline.render_saved_scene(config)

    assert calls == [("render", 1, 2), ("render", 3, 4)]
    assert encoded == ["camera_0_0"]
    assert (config.output_root / "camera_0_0" / "video.mp4").is_file()


def test_resume_rejects_configuration_mismatch(monkeypatch, tmp_path: Path) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(tmp_path, scene_path, end_frame=4, chunk_size=2)
    calls = []
    _install_fake_renderers(monkeypatch, calls)
    original_render = worker.render_rgbd_multiview_sequence

    def stop_after_first(**kwargs):
        if kwargs["frame_start"] == 3:
            raise RuntimeError("interrupted")
        return original_render(**kwargs)

    monkeypatch.setattr(worker, "render_rgbd_multiview_sequence", stop_after_first)
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.render_saved_scene(config)

    with pytest.raises(ValueError, match="configuration does not match"):
        pipeline.render_saved_scene(replace(config, resume=True, samples=8))


def test_resume_rejects_corrupt_completed_chunk(monkeypatch, tmp_path: Path) -> None:
    _configure_scene()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(tmp_path, scene_path, end_frame=4, chunk_size=2)
    calls = []
    _install_fake_renderers(monkeypatch, calls)
    original_render = worker.render_rgbd_multiview_sequence

    def stop_after_first(**kwargs):
        if kwargs["frame_start"] == 3:
            raise RuntimeError("interrupted")
        return original_render(**kwargs)

    monkeypatch.setattr(worker, "render_rgbd_multiview_sequence", stop_after_first)
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.render_saved_scene(config)
    corrupt = (
        config.output_root
        / ".render-chunks"
        / "000001-000002"
        / "camera_0_0"
        / "depth_0001.npy"
    )
    np.save(corrupt, np.zeros((1, 1), dtype=np.float32))

    with pytest.raises(ValueError, match="must have shape"):
        pipeline.render_saved_scene(replace(config, resume=True))


def test_external_postprocess_failure_has_no_fallback(
    monkeypatch,
    tmp_path: Path,
) -> None:
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = _config(tmp_path, scene_path)
    config.output_root.mkdir()
    monkeypatch.setattr(
        worker.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=9,
            stdout="reader output",
            stderr="reader failure",
        ),
    )

    with pytest.raises(RuntimeError, match="exit code 9"):
        worker.run_external_postprocessing(config, {"camera_0_0": 100.0})


def test_rejects_animated_intrinsics(tmp_path: Path) -> None:
    _, camera = _configure_scene()
    bpy.context.scene.render.resolution_x = 640
    bpy.context.scene.render.resolution_y = 360
    bpy.context.scene.render.resolution_percentage = 100
    camera.item().data.lens = 35
    camera.item().data.keyframe_insert(data_path="lens", frame=1)
    camera.item().data.lens = 50
    camera.item().data.keyframe_insert(data_path="lens", frame=2)

    with pytest.raises(ValueError, match="animated intrinsics"):
        blender_scene.validate_fixed_intrinsics(camera, 1, 2)


def test_intrinsics_validation_preserves_packaged_sensor_width() -> None:
    _, camera = _configure_scene()
    bpy.context.scene.render.resolution_x = 520
    bpy.context.scene.render.resolution_y = 520
    camera.item().data.sensor_width = 36.0

    blender_scene.validate_fixed_intrinsics(camera, 1, 2)

    assert camera.item().data.sensor_width == 36.0


def test_rejects_animated_lens_shift(tmp_path: Path) -> None:
    _, camera = _configure_scene()
    bpy.context.scene.render.resolution_x = 640
    bpy.context.scene.render.resolution_y = 360
    bpy.context.scene.render.resolution_percentage = 100
    camera.item().data.shift_x = 0
    camera.item().data.keyframe_insert(data_path="shift_x", frame=1)
    camera.item().data.shift_x = 0.1
    camera.item().data.keyframe_insert(data_path="shift_x", frame=2)

    with pytest.raises(ValueError, match="lens shift at frame 2"):
        blender_scene.validate_fixed_intrinsics(camera, 1, 2)


def test_config_rejects_implicit_backend_fallback(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be OPTIX"):
        _config(
            tmp_path,
            tmp_path / "scene.blend",
            device_type="BEST_AVAILABLE",
        )


def test_scene_configuration_disables_motion_blur(tmp_path: Path) -> None:
    _configure_scene()
    config = _config(tmp_path, tmp_path / "scene.blend")
    bpy.context.scene.render.use_motion_blur = True

    blender_scene.configure_scene(config)

    assert bpy.context.scene.render.use_motion_blur is False
