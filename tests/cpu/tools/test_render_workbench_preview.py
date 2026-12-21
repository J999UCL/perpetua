from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).parents[3]


def _module():
    path = ROOT / "tools" / "render_workbench_preview.py"
    spec = importlib.util.spec_from_file_location("render_workbench_preview", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_workbench_preview_arguments_include_builtin_mp4_encoding() -> None:
    preview = _module()

    arguments = preview._arguments(
        [
            "--camera-name",
            "Camera_View0",
            "--output-dir",
            "/tmp/preview",
            "--start-frame",
            "1",
            "--end-frame",
            "300",
            "--fps",
            "30",
            "--video-codec",
            "h264_nvenc",
            "--video-bitrate",
            "2M",
        ]
    )

    assert arguments.fps == 30
    assert arguments.video_codec == "h264_nvenc"
    assert arguments.video_bitrate == "2M"


def test_workbench_preview_uses_nvenc_when_ffmpeg_advertises_it(
    monkeypatch,
    tmp_path: Path,
) -> None:
    preview = _module()
    output = tmp_path / "preview"
    output.mkdir()
    arguments = preview._arguments(
        [
            "--camera-name",
            "Camera_View0",
            "--output-dir",
            str(output),
            "--start-frame",
            "1",
            "--end-frame",
            "300",
            "--video-codec",
            "h264_nvenc",
            "--video-bitrate",
            "2M",
        ]
    )
    observed = {"commands": []}

    monkeypatch.setattr(preview.shutil, "which", lambda _value: "/usr/bin/ffmpeg")

    def fake_run(command, check, **_kwargs):
        observed["commands"].append(command)
        if command[-1] == "-encoders":
            return SimpleNamespace(stdout=" V..... h264_nvenc NVIDIA NVENC H.264 encoder\n")
        observed.update(command=command, check=check)
        (output / ".video.tmp.mp4").write_bytes(b"mp4")

    monkeypatch.setattr(preview.subprocess, "run", fake_run)
    video = preview._encode_mp4(arguments, output, fps=30)

    assert video == output / "video.mp4"
    assert video.read_bytes() == b"mp4"
    assert observed["check"] is True
    assert ["/usr/bin/ffmpeg", "-hide_banner", "-encoders"] in observed["commands"]
    assert "-loglevel" in observed["command"]
    assert observed["command"][observed["command"].index("-loglevel") + 1] == "error"
    assert observed["command"][observed["command"].index("-c:v") + 1] == "h264_nvenc"


def test_workbench_preview_falls_back_to_libx264_when_nvenc_is_unavailable(
    monkeypatch,
    tmp_path: Path,
) -> None:
    preview = _module()
    output = tmp_path / "preview"
    output.mkdir()
    arguments = preview._arguments(
        [
            "--camera-name",
            "Camera_View0",
            "--output-dir",
            str(output),
            "--start-frame",
            "1",
            "--end-frame",
            "300",
            "--video-codec",
            "h264_nvenc",
        ]
    )
    observed = {"commands": []}

    monkeypatch.setattr(preview.shutil, "which", lambda _value: "/usr/bin/ffmpeg")

    def fake_run(command, check, **_kwargs):
        observed["commands"].append(command)
        if command[-1] == "-encoders":
            return SimpleNamespace(stdout=" V..... libx264 libx264 H.264 encoder\n")
        observed.update(command=command, check=check)
        (output / ".video.tmp.mp4").write_bytes(b"mp4")

    monkeypatch.setattr(preview.subprocess, "run", fake_run)
    preview._encode_mp4(arguments, output, fps=30)

    assert ["/usr/bin/ffmpeg", "-hide_banner", "-encoders"] in observed["commands"]
    assert observed["command"][observed["command"].index("-c:v") + 1] == "libx264"


def test_workbench_preview_keeps_an_explicit_non_nvenc_codec(
    monkeypatch,
    tmp_path: Path,
) -> None:
    preview = _module()
    output = tmp_path / "preview"
    output.mkdir()
    arguments = preview._arguments(
        [
            "--camera-name",
            "Camera_View0",
            "--output-dir",
            str(output),
            "--start-frame",
            "1",
            "--end-frame",
            "300",
            "--video-codec",
            "libaom-av1",
        ]
    )
    observed = {}

    monkeypatch.setattr(preview.shutil, "which", lambda _value: "/usr/bin/ffmpeg")

    def fake_run(command, check, **_kwargs):
        observed.update(command=command, check=check)
        (output / ".video.tmp.mp4").write_bytes(b"mp4")

    monkeypatch.setattr(preview.subprocess, "run", fake_run)
    preview._encode_mp4(arguments, output, fps=30)

    assert observed["command"][observed["command"].index("-c:v") + 1] == "libaom-av1"


def test_workbench_preview_renders_image_textures(monkeypatch, tmp_path: Path) -> None:
    preview = _module()
    scene = SimpleNamespace(
        render=SimpleNamespace(
            fps=30,
            fps_base=1,
            image_settings=SimpleNamespace(),
        ),
        display=SimpleNamespace(shading=SimpleNamespace()),
        frame_set=lambda _frame: None,
    )
    fake_bpy = SimpleNamespace(
        context=SimpleNamespace(view_layer=SimpleNamespace(update=lambda: None), scene=scene),
        data=SimpleNamespace(
            objects={"Camera_View0": SimpleNamespace(type="CAMERA")},
        ),
        ops=SimpleNamespace(
            render=SimpleNamespace(render=lambda **_kwargs: {"FINISHED"}),
        ),
    )
    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setattr(
        preview,
        "_encode_mp4",
        lambda _args, output, _fps: output / "video.mp4",
    )

    preview.main(
        [
            "--camera-name",
            "Camera_View0",
            "--output-dir",
            str(tmp_path / "preview"),
            "--start-frame",
            "1",
            "--end-frame",
            "1",
        ]
    )

    assert scene.display.shading.color_type == "TEXTURE"
