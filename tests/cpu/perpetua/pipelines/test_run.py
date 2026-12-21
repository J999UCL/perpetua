import json
from pathlib import Path
from types import SimpleNamespace

from perpetua.pipelines import run, run_cli
from perpetua.pipelines.indoor.seeds import IndoorSeedPlan, derive_seed


def test_indoor_postprocess_inherits_run_owned_render_and_tracking_values(
    tmp_path: Path,
) -> None:
    render = tmp_path / "render.toml"
    render.write_text('[render]\nrenderer = "cycles"\n', encoding="utf-8")
    tracking = tmp_path / "tracking.toml"
    tracking.write_text("[tracking]\nshard_count = 1\n", encoding="utf-8")
    manifest = SimpleNamespace(
        kind="indoor",
        postprocess={"render": render, "tracking": tracking},
        image_width=520,
        image_height=520,
        render_samples=16,
        points_per_view=4096,
        actor_fraction=0.4,
        seed=17,
        seed_source="explicit",
    )

    render_config = run._postprocess_table(
        manifest,
        "render",
        "render",
        {"renderer", "width", "height", "samples"},
        overrides=(),
    )
    tracking_config = run._postprocess_table(
        manifest,
        "tracking",
        "tracking",
        {"shard_count", "points_per_view", "actor_fraction", "seed"},
        overrides=(),
    )

    assert render_config == {
        "renderer": "cycles",
        "width": 520,
        "height": 520,
        "samples": 16,
    }
    assert tracking_config == {
        "shard_count": 1,
        "points_per_view": 4096,
        "actor_fraction": 0.4,
        "seed": IndoorSeedPlan.from_master(17, source="explicit").tracking,
    }


def test_run_cli_forwards_resume_checkpoint(tmp_path: Path, monkeypatch) -> None:
    observed = {}
    manifest = tmp_path / "indoor.toml"
    checkpoint = tmp_path / "source" / "stages" / "actor"
    run_root = tmp_path / "resumed"
    result = SimpleNamespace(
        run_root=run_root,
        scene_package=SimpleNamespace(root=run_root / "scene"),
        render_root=None,
        tracking_root=None,
    )

    def fake_run_manifest(
        actual_manifest,
        *,
        run_root,
        resume_checkpoint,
        overrides,
        runtime_profile,
        dashboard,
    ):
        observed.update(
            manifest=actual_manifest,
            run_root=run_root,
            resume_checkpoint=resume_checkpoint,
            overrides=overrides,
            runtime_profile=runtime_profile,
            dashboard=dashboard,
        )
        return result

    monkeypatch.setattr(run_cli, "run_manifest", fake_run_manifest)

    assert run_cli.main(
        [
            str(manifest),
            "--run-root",
            str(run_root),
            "--resume-checkpoint",
            str(checkpoint),
            "--set",
            "pipeline.image_width=640",
            "--no-dashboard",
        ]
    ) == 0
    assert observed == {
        "manifest": manifest,
        "run_root": run_root,
        "resume_checkpoint": checkpoint,
        "overrides": ("pipeline.image_width=640",),
        "runtime_profile": "deployed",
        "dashboard": False,
    }


def test_preview_manifest_renders_one_rgb_view_and_encodes_video(
    tmp_path: Path,
    monkeypatch,
) -> None:
    manifest = SimpleNamespace(
        kind="indoor",
        post_stages=("render",),
        postprocess={
            "render": Path(
                "configs/defaults/shared/render/preview-one-view-rgb.toml"
            )
        },
        image_width=640,
        image_height=360,
        render_samples=8,
        seed=17,
        seed_source="explicit",
    )
    observed = {}

    def fake_blender(_blender, module, arguments, **options):
        observed.update(module=module, arguments=arguments, options=options)

    monkeypatch.setattr(run, "_run_blender_cli", fake_blender)
    run._render(
        manifest,
        SimpleNamespace(
            root=tmp_path / "scene",
            manifest_path=tmp_path / "scene_package.json",
            camera_names=tuple(f"Camera_View{index}" for index in range(4)),
        ),
        tmp_path,
        Path("/opt/blender/blender"),
        progress_path=None,
        pipeline_stages=("environment", "route", "actor", "camera", "package", "render"),
        completed_stages=("environment", "route", "actor", "camera", "package"),
        progress_profile="test",
        dashboard=False,
        overrides=(),
    )

    arguments = observed["arguments"]
    assert observed["module"] == "perpetua.pipelines.shared.render.cli"
    assert arguments[arguments.index("--scene-package") + 1] == str(tmp_path / "scene")
    assert arguments[arguments.index("--camera-names") + 1] == "Camera_View0"
    assert arguments[arguments.index("--seed") + 1] == str(
        derive_seed(
            IndoorSeedPlan.from_master(17, source="explicit").render,
            "cycles",
            bits=31,
        )
    )
    assert arguments[arguments.index("--output-passes") + 1] == "rgb"
    assert "--encode-mpeg4" in arguments
    assert arguments[arguments.index("--output-fps") + 1] == "30"
    assert "--persistent-data" in arguments
    assert "--static-preprocess" in arguments
    assert arguments[arguments.index("--static-culling") + 1] == "tagged"
    assert arguments[arguments.index("--culling-margin-m") + 1] == "0.5"
    assert arguments[arguments.index("--device-type") + 1] == "OPTIX"


def test_tracking_render_only_produces_tracking_inputs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    manifest = SimpleNamespace(
        kind="indoor",
        post_stages=("render", "track"),
        postprocess={},
        image_width=520,
        image_height=520,
        render_samples=4,
        seed=17,
        seed_source="explicit",
    )
    observed = {}
    monkeypatch.setattr(
        run,
        "_postprocess_table",
        lambda *_args, **_kwargs: {
            "renderer": "cycles",
            "width": 520,
            "height": 520,
            "samples": 4,
            "device_type": "OPTIX",
        },
    )
    monkeypatch.setattr(
        run,
        "_run_blender_cli",
        lambda _blender, module, arguments, **_kwargs: observed.update(
            module=module, arguments=arguments
        ),
    )

    run._render(
        manifest,
        SimpleNamespace(
            root=tmp_path / "scene",
            camera_names=("Camera_View0",),
        ),
        tmp_path,
        Path("/opt/blender/blender"),
        progress_path=None,
        pipeline_stages=("render", "track"),
        completed_stages=(),
        progress_profile="test",
        dashboard=False,
        overrides=(),
        tracking_config={
            "backend": "warp",
            "device": "cuda:0",
            "visibility_batch_frames": 8,
            "points_per_view": 5120,
            "actor_fraction": 0.3,
            "anchor_interval_seconds": 60.0,
            "seed": 17,
            "actor_oversample_factor": 2.0,
            "deduplication_radius_m": 0.005,
            "visibility_depth_abs_m": 0.005,
            "visibility_depth_relative": 0.001,
            "source_projection_tolerance_px": 0.25,
            "ignored_object_names": [],
            "shard_count": 1,
            "keep_work_arrays": False,
        },
    )

    arguments = observed["arguments"]
    assert observed["module"] == "perpetua.pipelines.shared.render.cli"
    assert "--static-baking" not in arguments
    request_path = Path(arguments[arguments.index("--tracking-request") + 1])
    request = json.loads(request_path.read_text())
    assert request["backend"] == "warp"
    assert request["output_root"] == str(tmp_path / "tracking")
    assert request["work_root"] == str(tmp_path / "tracking-work")


def test_injected_postprocess_runner_receives_render_track_key(tmp_path: Path) -> None:
    observed = {}

    def command_runner(stage, command, log_path):
        observed.update(stage=stage, command=command, log_path=log_path)
        return 0

    run._run_blender_cli(
        Path("/opt/blender/blender"),
        "perpetua.pipelines.shared.tracking.cli",
        ["all"],
        log_path=tmp_path / "logs" / "track.log",
        stage_key="render_track",
        command_runner=command_runner,
    )

    assert observed["stage"] == "render_track"
    assert observed["command"][0] == "/opt/blender/blender"
    assert observed["log_path"] == tmp_path / "logs" / "track.log"
    assert not observed["log_path"].exists()


def test_source_upgrade_reuses_authenticated_scene_package(
    tmp_path: Path,
    monkeypatch,
) -> None:
    package = SimpleNamespace(pipeline="indoor")
    output = tmp_path / "scene"
    observed = {}

    def load(path):
        observed["path"] = path
        return package

    monkeypatch.setattr(run, "load_scene_package", load)

    result = run._scene_package(
        SimpleNamespace(kind="indoor"),
        SimpleNamespace(run=SimpleNamespace(output_dir=output)),
        tmp_path,
        dashboard=False,
        progress_path=None,
        pipeline_stages=(),
        progress_profile="source-upgrade",
        command_runner=None,
        reuse_completed=True,
    )

    assert result is package
    assert observed["path"] == output


def test_workbench_preview_render_config_uses_packaged_blend_and_encodes_mp4(
    tmp_path: Path,
    monkeypatch,
) -> None:
    render_config = tmp_path / "cheap-preview.toml"
    render_config.write_text(
        """[render]
renderer = "workbench"
width = 640
height = 360
view_indices = [0]
output_fps = 360
""",
        encoding="utf-8",
    )
    manifest = SimpleNamespace(
        kind="indoor",
        seed=17,
        seed_source="explicit",
        image_width=640,
        image_height=360,
        render_samples=16,
        postprocess={"render": render_config},
        post_stages=("render",),
    )
    scene = tmp_path / "scene.blend"
    scene.write_bytes(b"blend")
    observed = {}

    def fake_blender(blender, blend, script, arguments, **options):
        observed.update(
            blender=blender,
            blend=blend,
            script=script,
            arguments=arguments,
            options=options,
        )

    monkeypatch.setattr(run, "_run_blender_script", fake_blender, raising=False)
    run._render(
        manifest,
        SimpleNamespace(
            scene=SimpleNamespace(path=scene),
            camera_names=("Camera_View0", "Camera_View1"),
            timeline=SimpleNamespace(start_frame=1, end_frame=3600, fps=30.0),
        ),
        tmp_path,
        Path("/opt/blender/blender"),
        progress_path=None,
        pipeline_stages=("environment", "route", "actor", "camera", "package", "render"),
        completed_stages=("environment", "route", "actor", "camera", "package"),
        progress_profile="test",
        dashboard=False,
        overrides=(),
    )

    assert observed["blend"] == scene
    assert observed["script"].name == "render_workbench_preview.py"
    assert observed["arguments"] == [
        "--camera-name",
        "Camera_View0",
        "--output-dir",
        str(tmp_path / "render" / "Camera_View0"),
        "--start-frame",
        "1",
        "--end-frame",
        "3600",
        "--width",
        "640",
        "--height",
        "360",
        "--fps",
        "360",
        "--ffmpeg-path",
        "ffmpeg",
        "--video-codec",
        "h264_nvenc",
        "--video-bitrate",
        "2M",
    ]


def test_combined_tracking_launch_receives_shared_dashboard_progress_arguments(
    tmp_path: Path,
    monkeypatch,
) -> None:
    observed = {}
    monkeypatch.setattr(
        run,
        "_postprocess_table",
        lambda *_args, **_kwargs: {
            "renderer": "cycles",
            "width": 512,
            "height": 512,
            "samples": 4,
            "device_type": "OPTIX",
        },
    )
    monkeypatch.setattr(
        run,
        "_run_blender_cli",
        lambda _blender, module, arguments, **options: observed.update(
            module=module, arguments=arguments, options=options
        ),
    )

    output = run._render(
        SimpleNamespace(
            kind="indoor",
            seed=17,
            seed_source="explicit",
            post_stages=("render", "track"),
            postprocess={},
        ),
        SimpleNamespace(
            root=tmp_path / "scene-package",
            camera_names=("Camera_View0",),
        ),
        tmp_path,
        Path("/opt/blender/blender"),
        progress_path=tmp_path / "progress.json",
        pipeline_stages=("environment", "render", "track"),
        completed_stages=("environment",),
        progress_profile="composed-run",
        dashboard=True,
        overrides=(),
        tracking_config={"backend": "warp"},
    )

    assert output == tmp_path / "render"
    assert observed["module"] == "perpetua.pipelines.shared.render.cli"
    arguments = observed["arguments"]
    assert arguments[arguments.index("--scene-package") + 1] == str(
        tmp_path / "scene-package"
    )
    assert arguments[arguments.index("--progress-path") + 1] == str(
        tmp_path / "progress.json"
    )
    assert arguments[arguments.index("--pipeline-stages") + 1 :][:3] == [
        "environment",
        "render",
        "track",
    ]
    assert "--tracking-request" in arguments
    assert observed["options"]["stage_key"] == "render_track"
    assert observed["options"]["dashboard"] is True
