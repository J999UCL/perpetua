"""Execute one composed indoor manifest through tracking output."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from perpetua.pipelines.shared.contracts.scene_package import (
    ScenePackage,
    load_scene_package,
)

from .shared import load_stage_config
from .shared.progress import PipelineDashboard

CommandRunner = Callable[[str, list[str], Path], int]


@dataclass(frozen=True)
class ComposedRunResult:
    run_root: Path
    scene_package: ScenePackage | None
    render_root: Path | None
    tracking_root: Path | None


def _load_manifest(
    path: str | Path,
    *,
    config_base: str | Path | None = None,
) -> Any:
    source = Path(path).expanduser().resolve(strict=True)
    document = tomllib.loads(source.read_text(encoding="utf-8"))
    pipeline = document.get("pipeline") if isinstance(document, dict) else None
    kind = pipeline.get("kind") if isinstance(pipeline, dict) else None
    if kind != "indoor":
        raise ValueError("pipeline.kind must be 'indoor'")
    from perpetua.pipelines.indoor.manifest import load_manifest

    return load_manifest(source, config_base=config_base)


def _postprocess_table(
    manifest: Any,
    name: str,
    section: str,
    allowed: set[str],
    *,
    overrides: tuple[str, ...],
) -> dict[str, Any]:
    try:
        source = manifest.postprocess[name]
    except KeyError as error:
        raise ValueError(f"missing shared {name} config") from error
    prefix = f"{section}."
    section_overrides = tuple(
        override for override in overrides if override.startswith(prefix)
    )
    config = load_stage_config(source, section, allowed, overrides=section_overrides)
    from perpetua.pipelines.indoor.seeds import IndoorSeedPlan

    seeds = IndoorSeedPlan.from_master(
        manifest.seed,
        source=manifest.seed_source,
    )
    inherited = (
        {
            "width": manifest.image_width,
            "height": manifest.image_height,
            "samples": manifest.render_samples,
        }
        if name == "render"
        else {
            "points_per_view": manifest.points_per_view,
            "actor_fraction": manifest.actor_fraction,
            "seed": seeds.tracking,
        }
    )
    config.update(inherited)
    return config


def _run_blender_cli(
    blender: Path,
    module: str,
    arguments: list[str],
    *,
    log_path: Path | None = None,
    progress_path: Path | None = None,
    dashboard: bool = False,
    stage_key: str,
    command_runner: CommandRunner | None = None,
) -> None:
    _run_blender_command(
        [
            str(blender),
            "--background",
            "--python-exit-code",
            "1",
            "--python-use-system-env",
            "--python-expr",
            f"from {module} import main; raise SystemExit(main())",
            "--",
            *arguments,
        ],
        log_path=log_path,
        progress_path=progress_path,
        dashboard=dashboard,
        stage_key=stage_key,
        command_runner=command_runner,
    )


def _run_blender_script(
    blender: Path,
    blend: Path,
    script: Path,
    arguments: list[str],
    *,
    log_path: Path | None = None,
    progress_path: Path | None = None,
    dashboard: bool = False,
    stage_key: str,
    command_runner: CommandRunner | None = None,
) -> None:
    _run_blender_command(
        [
            str(blender),
            "--background",
            str(blend),
            "--python-exit-code",
            "1",
            "--python-use-system-env",
            "--python",
            str(script),
            "--",
            *arguments,
        ],
        log_path=log_path,
        progress_path=progress_path,
        dashboard=dashboard,
        stage_key=stage_key,
        command_runner=command_runner,
    )


def _run_blender_command(
    command: list[str],
    *,
    log_path: Path | None = None,
    progress_path: Path | None = None,
    dashboard: bool = False,
    stage_key: str,
    command_runner: CommandRunner | None = None,
) -> None:
    """Run one Blender command, optionally streaming it through the dashboard."""
    if command_runner is not None:
        if dashboard:
            raise ValueError(
                "injected command execution does not support the local dashboard"
            )
        if log_path is None:
            raise ValueError("injected command execution requires a log path")
        returncode = command_runner(stage_key, command, log_path)
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
        return
    if not dashboard:
        subprocess.run(command, check=True)
        return
    if log_path is None or progress_path is None:
        raise ValueError("dashboard execution requires log and progress paths")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        with PipelineDashboard(
            progress_path,
            title="Perpetua",
            log_path=log_path,
        ) as live:
            returncode = live.watch_process(process)
            if returncode:
                live.failure(returncode)
        if returncode:
            raise subprocess.CalledProcessError(process.returncode, command)


def _scene_package(
    manifest: Any,
    config: Any,
    run_root: Path,
    *,
    dashboard: bool,
    progress_path: Path | None,
    pipeline_stages: tuple[str, ...],
    progress_profile: str,
    command_runner: CommandRunner | None,
    reuse_completed: bool = False,
) -> ScenePackage | None:
    if reuse_completed:
        package = load_scene_package(config.run.output_dir)
        if package.pipeline != "indoor":
            raise ValueError("existing scene package is not indoor")
        return package
    from perpetua.pipelines.indoor.pipeline import (
        run_indoor_pipeline,
    )

    result = run_indoor_pipeline(
        config,
        dashboard=dashboard,
        progress_path=progress_path,
        pipeline_stages=pipeline_stages,
        progress_profile=progress_profile,
        command_runner=command_runner,
    )
    route_output = result.stage_outputs.get("route")
    route_map = (
        None if route_output is None else route_output / "navigation_floorplan.png"
    )
    if route_map is not None and route_map.is_file():
        artifacts = run_root / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        shutil.copy2(route_map, artifacts / route_map.name)
    return result.package


def _load_scene_config(
    manifest: Any,
    run_root: Path,
    *,
    overrides: tuple[str, ...],
    runtime_profile: str,
    resume_checkpoint: Path | None,
) -> Any:
    from perpetua.pipelines.indoor.config import (
        load_indoor_manifest_config,
    )

    return load_indoor_manifest_config(
        manifest,
        run_root=run_root,
        overrides=overrides,
        runtime_profile=runtime_profile,
        resume_checkpoint=resume_checkpoint,
    )


def _render_workbench_preview(
    package: ScenePackage,
    output: Path,
    blender: Path,
    config: dict[str, Any],
    *,
    camera_names: tuple[str, ...],
    log_path: Path,
    progress_path: Path | None,
    pipeline_stages: tuple[str, ...],
    completed_stages: tuple[str, ...],
    progress_profile: str,
    dashboard: bool,
    command_runner: CommandRunner | None,
) -> None:
    if not package.timeline.fps.is_integer():
        raise ValueError("workbench previews require an integer scene-package fps")
    start_frame = package.timeline.start_frame
    end_frame = package.timeline.end_frame
    output_fps = config.get("output_fps", int(package.timeline.fps))
    if (
        isinstance(output_fps, bool)
        or not isinstance(output_fps, int)
        or output_fps <= 0
    ):
        raise ValueError("render.output_fps must be a positive integer")
    for name, value in (
        ("render.video_codec", config.get("video_codec", "h264_nvenc")),
        ("render.video_bitrate", config.get("video_bitrate", "2M")),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a nonempty string")
    script = (
        Path(__file__).resolve().parents[3] / "tools" / "render_workbench_preview.py"
    )
    total_frames = (end_frame - start_frame + 1) * len(camera_names)
    for camera_index, camera_name in enumerate(camera_names):
        arguments = [
            "--camera-name",
            camera_name,
            "--output-dir",
            str(output / camera_name),
            "--start-frame",
            str(start_frame),
            "--end-frame",
            str(end_frame),
            "--width",
            str(config["width"]),
            "--height",
            str(config["height"]),
            "--fps",
            str(output_fps),
            "--ffmpeg-path",
            str(config.get("ffmpeg_path", "ffmpeg")),
            "--video-codec",
            config.get("video_codec", "h264_nvenc"),
            "--video-bitrate",
            config.get("video_bitrate", "2M"),
        ]
        if progress_path is not None:
            arguments.extend(
                (
                    "--progress-path",
                    str(progress_path),
                    "--progress-log-path",
                    str(log_path),
                    "--pipeline-stages",
                    *pipeline_stages,
                    "--completed-stages",
                    *completed_stages,
                    "--timing-history",
                    str(output.parent / "stage_timings.jsonl"),
                    "--progress-profile",
                    progress_profile,
                    "--render-frame-offset",
                    str(camera_index * (end_frame - start_frame + 1)),
                    "--render-frame-total",
                    str(total_frames),
                )
            )
            if camera_index == len(camera_names) - 1:
                arguments.append("--render-final-camera")
        _run_blender_script(
            blender,
            package.scene.path,
            script,
            arguments,
            log_path=log_path,
            progress_path=progress_path,
            dashboard=dashboard,
            stage_key="render_track",
            command_runner=command_runner,
        )


def _render(
    manifest: Any,
    package: ScenePackage,
    run_root: Path,
    blender: Path,
    *,
    progress_path: Path | None,
    pipeline_stages: tuple[str, ...],
    completed_stages: tuple[str, ...],
    progress_profile: str,
    dashboard: bool,
    overrides: tuple[str, ...],
    tracking_config: dict[str, Any] | None = None,
    command_runner: CommandRunner | None = None,
    resume: bool = False,
) -> Path:
    config = _postprocess_table(
        manifest,
        "render",
        "render",
        {
            "renderer",
            "width",
            "height",
            "start_frame",
            "end_frame",
            "samples",
            "exr_reader_python",
            "min_samples",
            "chunk_size",
            "device_type",
            "denoiser",
            "displacement_mode",
            "view_indices",
            "output_passes",
            "encode_mpeg4",
            "ffmpeg_path",
            "mpeg4_quality",
            "video_codec",
            "video_bitrate",
            "output_fps",
            "persistent_data",
            "static_preprocess",
            "static_culling",
            "culling_margin_m",
            "resume",
            "overwrite",
        },
        overrides=overrides,
    )
    from perpetua.pipelines.indoor.seeds import (
        IndoorSeedPlan,
        derive_seed,
    )

    render_stage_seed = IndoorSeedPlan.from_master(
        manifest.seed,
        source=manifest.seed_source,
    ).render
    render_seed = derive_seed(render_stage_seed, "cycles", bits=31)
    renderer = config.get("renderer", "cycles")
    if resume:
        config["resume"] = True
    if renderer not in {"cycles", "workbench"}:
        raise ValueError("render.renderer must be 'cycles' or 'workbench'")
    if renderer == "workbench" and tracking_config is not None:
        raise ValueError(
            "render.renderer='workbench' cannot feed the track stage: it only "
            "produces an RGB preview video and omits the depth and object-index "
            "passes and render_manifest.json that tracking requires. Use "
            "renderer='cycles' for runs whose post_stages include 'track'."
        )
    if renderer == "cycles":
        config.setdefault("device_type", "OPTIX")
        if config["device_type"] != "OPTIX":
            raise ValueError("render.device_type must be 'OPTIX'")
    required = {"width", "height"}
    if renderer == "cycles":
        required.add("samples")
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"render component is missing: {', '.join(missing)}")
    output = run_root / "render"
    view_indices = tuple(config.get("view_indices", range(len(package.camera_names))))
    if not view_indices:
        raise ValueError("render.view_indices must select at least one camera")
    if any(
        isinstance(index, bool)
        or not isinstance(index, int)
        or not 0 <= index < len(package.camera_names)
        for index in view_indices
    ):
        raise ValueError("render.view_indices contains an invalid camera index")
    if len(set(view_indices)) != len(view_indices):
        raise ValueError("render.view_indices must be unique")
    camera_names = tuple(package.camera_names[index] for index in view_indices)
    if tracking_config is not None and camera_names != package.camera_names:
        raise ValueError("tracking requires every packaged camera to be rendered")
    log_path = run_root / "logs" / "render.log"
    if renderer == "workbench":
        _render_workbench_preview(
            package,
            output,
            blender,
            config,
            camera_names=camera_names,
            log_path=log_path,
            progress_path=progress_path,
            pipeline_stages=pipeline_stages,
            completed_stages=completed_stages,
            progress_profile=progress_profile,
            dashboard=dashboard,
            command_runner=command_runner,
        )
        return output
    output_passes = tuple(config.get("output_passes", ("rgb", "depth", "object_index")))
    if tracking_config is not None and not {"depth", "object_index"}.issubset(output_passes):
        raise ValueError("tracking requires depth and object_index outputs")
    arguments = [
        "--scene-package",
        str(package.root),
        "--output-root",
        str(output),
        "--width",
        str(config["width"]),
        "--height",
        str(config["height"]),
        "--samples",
        str(config["samples"]),
        "--seed",
        str(render_seed),
        "--camera-names",
        *camera_names,
        "--output-passes",
        *output_passes,
        "--exr-reader-python",
        str(config.get("exr_reader_python", "/opt/perpetua/bin/python")),
        "--telemetry-dir",
        str(run_root / "timing"),
    ]
    for key, option in (
        ("start_frame", "--start-frame"),
        ("end_frame", "--end-frame"),
        ("min_samples", "--min-samples"),
        ("chunk_size", "--chunk-size"),
        ("device_type", "--device-type"),
        ("denoiser", "--denoiser"),
        ("displacement_mode", "--displacement-mode"),
        ("static_culling", "--static-culling"),
        ("culling_margin_m", "--culling-margin-m"),
    ):
        if key in config:
            arguments.extend((option, str(config[key])))
    for key, option in (
        ("encode_mpeg4", "--encode-mpeg4"),
        ("resume", "--resume"),
        ("overwrite", "--overwrite"),
    ):
        if config.get(key, False):
            arguments.append(option)
    for key in ("persistent_data", "static_preprocess"):
        if key in config:
            option = key.replace("_", "-")
            arguments.append(f"--{option}" if config[key] else f"--no-{option}")
    for key, option in (
        ("ffmpeg_path", "--ffmpeg-path"),
        ("mpeg4_quality", "--mpeg4-quality"),
        ("output_fps", "--output-fps"),
    ):
        if key in config:
            arguments.extend((option, str(config[key])))
    if progress_path is not None:
        arguments.extend(
            (
                "--progress-path",
                str(progress_path),
                "--progress-log-path",
                str(log_path),
                "--pipeline-stages",
                *pipeline_stages,
                "--completed-stages",
                *completed_stages,
                "--timing-history",
                str(run_root / "stage_timings.jsonl"),
                "--progress-profile",
                progress_profile,
            )
        )
    if tracking_config is not None:
        tracking_request = run_root / "tracking-request.json"
        tracking_request.write_text(
            json.dumps(
                {
                    **tracking_config,
                    "work_root": str(run_root / "tracking-work"),
                    "output_root": str(run_root / "tracking"),
                    "overwrite_work": resume,
                    "overwrite_output": resume,
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        arguments.extend(("--tracking-request", str(tracking_request)))
    _run_blender_cli(
        blender,
        "perpetua.pipelines.shared.render.cli",
        arguments,
        log_path=log_path,
        progress_path=progress_path,
        dashboard=dashboard,
        stage_key="render_track",
        command_runner=command_runner,
    )
    return output


def _tracking_config(
    manifest: Any,
    overrides: tuple[str, ...],
) -> dict[str, Any]:
    return _postprocess_table(
        manifest,
        "tracking",
        "tracking",
        {
            "points_per_view",
            "actor_fraction",
            "anchor_interval_seconds",
            "seed",
            "actor_oversample_factor",
            "deduplication_radius_m",
            "visibility_depth_abs_m",
            "visibility_depth_relative",
            "source_projection_tolerance_px",
            "ignored_object_names",
            "shard_count",
            "keep_work_arrays",
            "backend",
            "device",
            "visibility_batch_frames",
        },
        overrides=overrides,
    )


def run_manifest(
    path: str | Path,
    *,
    run_root: str | Path,
    overrides: tuple[str, ...] = (),
    runtime_profile: str = "deployed",
    dashboard: bool = True,
    resume_checkpoint: str | Path | None = None,
    command_runner: CommandRunner | None = None,
    postprocess_resume: bool = False,
    reuse_completed_scene_package: bool = False,
    manifest_config_base: str | Path | None = None,
    resolved_seed_source: str | None = None,
    record_progress: bool = False,
) -> ComposedRunResult:
    """Run one domain scene pipeline and its selected downstream stages."""

    requested_overrides = overrides
    root = Path(run_root).expanduser().resolve()
    checkpoint = (
        None
        if resume_checkpoint is None
        else Path(resume_checkpoint).expanduser().resolve(strict=True)
    )
    manifest = _load_manifest(path, config_base=manifest_config_base)
    if command_runner is not None and dashboard:
        raise ValueError("injected command execution requires dashboard=False")
    from perpetua.pipelines.indoor.manifest import (
        apply_pipeline_overrides,
    )
    from perpetua.pipelines.indoor.seeds import IndoorSeedPlan

    manifest, overrides = apply_pipeline_overrides(manifest, overrides)
    if resolved_seed_source is not None:
        if resolved_seed_source not in ("random", "explicit"):
            raise ValueError("resolved_seed_source must be random or explicit")
        manifest = replace(manifest, seed_source=resolved_seed_source)
    if checkpoint is not None:
        if any(
            value.partition("=")[0] == "pipeline.seed"
            for value in requested_overrides
        ):
            raise ValueError("checkpoint resume inherits its original pipeline seed")
        source_seed_path = checkpoint.parents[3] / "seeds.json"
        if not source_seed_path.is_file():
            raise FileNotFoundError(source_seed_path)
        seed_plan = IndoorSeedPlan.from_document(
            json.loads(source_seed_path.read_text(encoding="utf-8"))
        )
        manifest, _ = apply_pipeline_overrides(
            manifest,
            (f"pipeline.seed={seed_plan.master}",),
        )
        manifest = replace(manifest, seed_source=seed_plan.source)
    else:
        seed_plan = IndoorSeedPlan.from_master(
            manifest.seed,
            source=manifest.seed_source,
        )
    scene_overrides = tuple(
        override
        for override in overrides
        if not override.startswith(("render.", "tracking."))
    )
    if checkpoint is not None:
        for override in scene_overrides:
            key = override.split("=", 1)[0]
            if key == "run.stages" or key.startswith("inputs."):
                raise ValueError(
                    "--resume-checkpoint derives scene stages and checkpoint inputs"
                )
    config = _load_scene_config(
        manifest,
        root,
        overrides=scene_overrides,
        runtime_profile=runtime_profile,
        resume_checkpoint=checkpoint,
    )
    root.mkdir(parents=True, exist_ok=True)
    settings_path = root / "resolved-settings.json"
    settings_payload = json.dumps(
        manifest.resolved_settings_document(),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    if settings_path.exists():
        if settings_path.read_text(encoding="utf-8") != settings_payload:
            raise ValueError("run root already contains different resolved settings")
    else:
        temporary = settings_path.with_name(f".{settings_path.name}.tmp")
        temporary.write_text(settings_payload, encoding="utf-8")
        temporary.replace(settings_path)
    seed_path = root / "seeds.json"
    seed_document = seed_plan.to_document()
    seed_payload = json.dumps(
        seed_document,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    if seed_path.exists():
        if seed_path.read_text(encoding="utf-8") != seed_payload:
            raise ValueError("run root already contains a different seed plan")
    else:
        temporary = seed_path.with_name(f".{seed_path.name}.tmp")
        temporary.write_text(seed_payload, encoding="utf-8")
        temporary.replace(seed_path)
    launch = {
        "kind": manifest.kind,
        "manifest": str(manifest.source),
        "manifest_sha256": hashlib.sha256(manifest.source.read_bytes()).hexdigest(),
        "overrides": list(requested_overrides),
        "runtime_profile": runtime_profile,
        "seed_manifest": "seeds.json",
        "master_seed": seed_plan.master,
    }
    if checkpoint is not None:
        metadata = json.loads(
            (checkpoint / "checkpoint.json").read_text(encoding="utf-8")
        )
        launch["resume"] = {
            "checkpoint": str(checkpoint),
            "completed_stage": metadata["stage"],
            "request_digest": metadata["request_digest"],
        }
    (root / "launch_manifest.json").write_text(
        json.dumps(
            launch,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    pipeline_stages = tuple((*config.run.stages, *manifest.post_stages))
    progress_path = root / "progress.json" if dashboard or record_progress else None
    progress_profile = hashlib.sha256(
        json.dumps(launch, sort_keys=True).encode("utf-8")
    ).hexdigest()
    package = _scene_package(
        manifest,
        config,
        root,
        dashboard=dashboard,
        progress_path=progress_path,
        pipeline_stages=tuple(config.run.stages),
        progress_profile=progress_profile,
        command_runner=command_runner,
        reuse_completed=reuse_completed_scene_package,
    )
    render_root = None
    tracking_root = None
    blender = Path("/opt/blender/blender")
    tracking_config = (
        _tracking_config(manifest, overrides)
        if "track" in manifest.post_stages
        else None
    )
    if "render" in manifest.post_stages:
        if package is None:
            raise ValueError("render requires scene stages to publish a scene package")
        render_root = _render(
            manifest,
            package,
            root,
            blender,
            progress_path=progress_path,
            pipeline_stages=pipeline_stages,
            completed_stages=manifest.scene_stages,
            progress_profile=progress_profile,
            dashboard=dashboard,
            overrides=overrides,
            tracking_config=tracking_config,
            command_runner=command_runner,
            resume=postprocess_resume,
        )
    if "track" in manifest.post_stages:
        if render_root is None:
            raise ValueError("tracking requires render in pipeline.post_stages")
        if package is None:
            raise ValueError("tracking requires scene stages to publish a scene package")
        tracking_root = root / "tracking"
    return ComposedRunResult(root, package, render_root, tracking_root)


__all__ = ["ComposedRunResult", "run_manifest"]
