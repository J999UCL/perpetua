import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from infinigen2.exporters.render_cycles import DenoiseMode
from infinigen2.exporters.util.blender_render import DisplacementMode

from perpetua.pipelines.shared.render import cli
from perpetua.pipelines.shared.render.cli import (
    build_parser,
    script_arguments,
)
from perpetua.pipelines.shared.render.pipeline import RenderConfig


def test_parser_accepts_simple_two_frame_smoke() -> None:
    args = build_parser().parse_args(
        [
            "--scene-package",
            "scene-package",
            "--output-root",
            "renders",
            "--width",
            "640",
            "--height",
            "360",
            "--samples",
            "4",
            "--exr-reader-python",
            sys.executable,
        ]
    )
    assert args.scene_package == Path("scene-package")
    assert args.device_type == "OPTIX"
    assert args.denoiser == "OPENIMAGEDENOISE"
    assert args.displacement_mode == "BUMP"
    assert args.chunk_size is None
    assert args.resume is False


def test_parser_accepts_chunked_resume() -> None:
    args = build_parser().parse_args(
        [
            "--scene-package",
            "scene-package",
            "--output-root",
            "renders",
            "--width",
            "640",
            "--height",
            "360",
            "--samples",
            "4",
            "--exr-reader-python",
            sys.executable,
            "--chunk-size",
            "120",
            "--resume",
        ]
    )
    assert args.chunk_size == 120
    assert args.resume is True


def test_parser_accepts_camera_pass_and_video_selection() -> None:
    args = build_parser().parse_args(
        [
            "--scene-package",
            "scene-package",
            "--output-root",
            "renders",
            "--camera-names",
            "Camera_View1",
            "Camera_View3",
            "--output-passes",
            "rgb",
            "--width",
            "640",
            "--height",
            "360",
            "--samples",
            "4",
            "--encode-mpeg4",
        ]
    )

    assert args.camera_names == ["Camera_View1", "Camera_View3"]
    assert args.output_passes == ["rgb"]
    assert args.encode_mpeg4 is True


def test_render_config_defaults_to_optix_oidn_and_bump(tmp_path: Path) -> None:
    config = RenderConfig(
        scene_path=tmp_path / "scene.blend",
        output_root=tmp_path / "renders",
        camera_names=("camera_0_0",),
        start_frame=1,
        end_frame=1,
        fps=30,
        width=640,
        height=360,
        samples=1,
        exr_reader_python=Path(sys.executable),
    )

    assert config.device_type == "OPTIX"
    assert config.denoise_mode is DenoiseMode.OPENIMAGEDENOISE
    assert config.displacement_mode is DisplacementMode.BUMP


def test_rgb_only_render_does_not_require_an_exr_reader(tmp_path: Path) -> None:
    config = RenderConfig(
        scene_path=tmp_path / "scene.blend",
        output_root=tmp_path / "renders",
        camera_names=("camera_0_0",),
        start_frame=1,
        end_frame=1,
        fps=30,
        width=640,
        height=360,
        samples=1,
        exr_reader_python=None,
        output_passes=("rgb",),
    )

    assert config.output_passes == ("rgb",)


def test_ground_truth_render_requires_an_exr_reader(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exr_reader_python"):
        RenderConfig(
            scene_path=tmp_path / "scene.blend",
            output_root=tmp_path / "renders",
            camera_names=("camera_0_0",),
            start_frame=1,
            end_frame=1,
            fps=30,
            width=640,
            height=360,
            samples=1,
            exr_reader_python=None,
            output_passes=("depth",),
        )


def test_script_arguments_strips_blender_prefix() -> None:
    assert script_arguments(
        [
            "--background",
            "--python",
            "render.py",
            "--",
            "--scene-package",
            "scene-package",
        ]
    ) == ["--scene-package", "scene-package"]


def test_cli_starts_fresh_when_resume_has_no_render_manifest(
    monkeypatch, tmp_path: Path
) -> None:
    scene = tmp_path / "scene.blend"
    recipe = tmp_path / "actor_recipe.json"
    validation = tmp_path / "actor_validation.json"
    manifest = tmp_path / "scene_package.json"
    for path in (scene, recipe, validation, manifest):
        path.touch()
    package = SimpleNamespace(
        scene=SimpleNamespace(path=scene),
        timeline=SimpleNamespace(start_frame=1, end_frame=1, fps=30.0),
        camera_names=("camera",),
        manifest_path=manifest,
        actor_recipe=SimpleNamespace(path=recipe),
        actor_validation=SimpleNamespace(path=validation),
        pipeline="indoor",
        request_digest="request",
    )
    observed = {}
    monkeypatch.setattr(cli, "load_scene_package", lambda _path: package)
    monkeypatch.setattr(
        cli,
        "render_saved_scene",
        lambda config, **_kwargs: observed.setdefault("config", config),
    )
    monkeypatch.setattr(cli, "log_stage_completion", lambda *_args: None)

    cli.main(
        [
            "--scene-package",
            str(tmp_path),
            "--output-root",
            str(tmp_path / "render"),
            "--width",
            "640",
            "--height",
            "360",
            "--samples",
            "1",
            "--output-passes",
            "rgb",
            "--resume",
        ]
    )

    assert observed["config"].resume is False
