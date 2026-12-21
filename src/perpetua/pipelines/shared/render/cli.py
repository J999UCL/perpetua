"""Command-line interface for rendering a validated scene package."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from infinigen2.exporters.render_cycles import DenoiseMode
from infinigen2.exporters.util.blender_render import DisplacementMode

from perpetua.pipelines.shared.contracts.scene_package import (
    load_scene_package,
)
from perpetua.pipelines.shared.observability import (
    log_stage_completion,
)
from perpetua.pipelines.shared.progress import PipelineProgressReporter
from perpetua.pipelines.shared.render.config import OUTPUT_PASSES
from perpetua.pipelines.shared.render.pipeline import (
    RenderConfig,
    render_saved_scene,
)
from perpetua.pipelines.shared.telemetry import RunTelemetry
from perpetua.pipelines.shared.tracking.manifest import (
    TrackingPipelinePaths,
)
from perpetua.pipelines.shared.tracking.pipeline import (
    run_tracking_pipeline,
)
from perpetua.pipelines.shared.tracking.render_data import RenderLayout
from perpetua.pipelines.shared.tracking.types import TrackingConfig


def script_arguments(argv: Sequence[str] | None = None) -> list[str]:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--" in arguments:
        return arguments[arguments.index("--") + 1 :]
    return arguments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perpetua render",
        description=(
            "Render tracking-ready RGB, camera-forward depth, object indices, "
            "and stacked camera calibration from a validated scene package."
        ),
    )
    parser.add_argument("--scene-package", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--camera-names",
        nargs="+",
        help="Explicit camera names to render; defaults to every packaged camera.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        help="First frame to render; defaults to the packaged scene timeline start.",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        help="Last frame to render (inclusive); defaults to the packaged scene timeline end.",
    )
    parser.add_argument(
        "--output-passes",
        nargs="+",
        choices=OUTPUT_PASSES,
        default=list(OUTPUT_PASSES),
    )
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--exr-reader-python",
        type=Path,
        help="External Python executable used for deferred EXR-to-NPY conversion.",
    )
    parser.add_argument(
        "--encode-mpeg4",
        action="store_true",
        help="Encode each completed RGB camera sequence as video.mp4.",
    )
    parser.add_argument(
        "--ffmpeg-path",
        default="ffmpeg",
        help="ffmpeg executable used by --encode-mpeg4.",
    )
    parser.add_argument(
        "--mpeg4-quality",
        type=int,
        default=5,
        help="MPEG-4 qscale quality from 1 (best) to 31 (worst).",
    )
    parser.add_argument(
        "--output-fps",
        type=int,
        help="MP4 playback rate; defaults to the packaged scene timeline FPS.",
    )
    parser.add_argument("--min-samples", type=int, default=1)
    parser.add_argument(
        "--persistent-data",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep Cycles scene data resident across the sequence.",
    )
    parser.add_argument(
        "--static-preprocess",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Audit static scene updates and apply tagged render preprocessing.",
    )
    parser.add_argument(
        "--static-culling",
        choices=("tagged", "off"),
        default="tagged",
        help="Cull only meshes tagged in PERPETUA_RENDER_CULL_SAFE, or disable culling.",
    )
    parser.add_argument("--culling-margin-m", type=float, default=0.5)
    parser.add_argument(
        "--chunk-size",
        type=int,
        help="Inclusive frames per independently validated render chunk.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Validate and skip accepted chunks from an interrupted matching run.",
    )
    parser.add_argument(
        "--device-type",
        choices=("OPTIX",),
        default="OPTIX",
        help=(
            "Exact Cycles compute backend. Select a physical NVIDIA GPU before "
            "process startup with CUDA_VISIBLE_DEVICES."
        ),
    )
    parser.add_argument(
        "--denoiser",
        choices=tuple(
            mode.name for mode in DenoiseMode if mode is not DenoiseMode.BEST
        ),
        default=DenoiseMode.OPENIMAGEDENOISE.name,
        help="Exact denoiser; no automatic fallback is used.",
    )
    parser.add_argument(
        "--displacement-mode",
        choices=tuple(mode.name for mode in DisplacementMode),
        default=DisplacementMode.BUMP.name,
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress-path", type=Path)
    parser.add_argument("--progress-log-path", type=Path)
    parser.add_argument("--pipeline-stages", nargs="+")
    parser.add_argument("--completed-stages", nargs="*")
    parser.add_argument("--timing-history", type=Path)
    parser.add_argument("--progress-profile")
    parser.add_argument("--telemetry-dir", type=Path)
    parser.add_argument(
        "--tracking-request",
        type=Path,
        help="Run the required Warp tracking backend after rendering in this process.",
    )
    return parser


def _release_cycles_session() -> None:
    """Release Cycles GPU allocations while keeping the current blend loaded."""

    import bpy

    scene = bpy.context.scene
    scene.render.use_persistent_data = False
    scene.render.engine = "BLENDER_EEVEE_NEXT"


def _tracking_config(
    request: dict[str, object],
    *,
    package,
    camera_names: tuple[str, ...],
) -> TrackingConfig:
    backend = request.get("backend")
    if backend != "warp":
        raise ValueError("integrated render/tracking requires backend='warp'")
    return TrackingConfig(
        start_frame=package.timeline.start_frame,
        end_frame=package.timeline.end_frame,
        fps=package.timeline.fps,
        camera_names=camera_names,
        points_per_view=int(request["points_per_view"]),
        actor_fraction=float(request["actor_fraction"]),
        anchor_interval_seconds=float(request["anchor_interval_seconds"]),
        seed=int(request["seed"]),
        actor_oversample_factor=float(request["actor_oversample_factor"]),
        deduplication_radius_m=float(request["deduplication_radius_m"]),
        visibility_depth_abs_m=float(request["visibility_depth_abs_m"]),
        visibility_depth_relative=float(request["visibility_depth_relative"]),
        source_projection_tolerance_px=float(
            request["source_projection_tolerance_px"]
        ),
        backend="warp",
        device=str(request["device"]),
        visibility_batch_frames=int(request["visibility_batch_frames"]),
    )


def _tracking_telemetry(
    telemetry: RunTelemetry | None,
    reporter: PipelineProgressReporter | None,
) -> RunTelemetry | None:
    """Leave telemetry ownership with the active progress reporter."""

    return telemetry if reporter is None else None


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        level=logging.INFO,
    )
    args = build_parser().parse_args(script_arguments(argv))
    tracking_request = None
    if args.tracking_request is not None:
        tracking_request = json.loads(
            args.tracking_request.read_text(encoding="utf-8")
        )
        if not isinstance(tracking_request, dict):
            raise ValueError("tracking request must contain a JSON object")
    telemetry = None
    reporter = None
    package = load_scene_package(args.scene_package)
    if args.telemetry_dir is not None:
        telemetry = RunTelemetry(
            args.telemetry_dir,
            domain=package.pipeline,
            run_id=package.request_digest,
            process="render",
        )
    if args.progress_path is not None:
        reporter = PipelineProgressReporter(
            args.progress_path,
            stages=tuple(args.pipeline_stages or ("render",)),
            completed_stages=tuple(args.completed_stages or ()),
            history_path=args.timing_history,
            profile=args.progress_profile,
            log_path=args.progress_log_path,
            telemetry=telemetry,
        )
        reporter.stage_started("render", log_path=args.progress_log_path)
    if not package.timeline.fps.is_integer():
        raise ValueError("rendering requires an integer scene-package fps")
    camera_names = (
        package.camera_names if args.camera_names is None else tuple(args.camera_names)
    )
    unknown_cameras = set(camera_names) - set(package.camera_names)
    if unknown_cameras:
        raise ValueError(
            f"camera names are absent from the scene package: {sorted(unknown_cameras)}"
        )
    start_frame = (
        package.timeline.start_frame if args.start_frame is None else args.start_frame
    )
    end_frame = package.timeline.end_frame if args.end_frame is None else args.end_frame
    if not (
        package.timeline.start_frame <= start_frame <= end_frame <= package.timeline.end_frame
    ):
        raise ValueError(
            f"--start-frame/--end-frame ({start_frame}..{end_frame}) must fall within "
            f"the packaged scene timeline ({package.timeline.start_frame}.."
            f"{package.timeline.end_frame})"
        )
    config = RenderConfig(
        scene_path=package.scene.path,
        output_root=args.output_root,
        camera_names=camera_names,
        start_frame=start_frame,
        end_frame=end_frame,
        fps=int(package.timeline.fps),
        width=args.width,
        height=args.height,
        samples=args.samples,
        seed=args.seed,
        exr_reader_python=args.exr_reader_python,
        scene_package_manifest=package.manifest_path,
        min_samples=args.min_samples,
        device_type=args.device_type,
        denoise_mode=DenoiseMode[args.denoiser],
        displacement_mode=DisplacementMode[args.displacement_mode],
        chunk_size=args.chunk_size,
        resume=args.resume and (args.output_root / "render_manifest.json").is_file(),
        overwrite=args.overwrite,
        output_passes=tuple(args.output_passes),
        encode_mpeg4=args.encode_mpeg4,
        ffmpeg_path=args.ffmpeg_path,
        mpeg4_quality=args.mpeg4_quality,
        output_fps=args.output_fps,
        persistent_data=args.persistent_data,
        static_preprocess=args.static_preprocess,
        static_culling=args.static_culling,
        culling_margin_m=args.culling_margin_m,
        actor_recipe_path=package.actor_recipe.path,
        actor_validation_path=package.actor_validation.path,
        capture_actor_surfaces=tracking_request is not None,
    )
    camera_indices = {name: index for index, name in enumerate(camera_names)}

    def video_progress(camera_name: str, completed: int, total: int) -> None:
        if reporter is not None:
            reporter.units(
                camera_indices[camera_name] * total + completed,
                len(camera_names) * total,
                "render · encoding MPEG-4",
                camera=camera_name,
            )

    try:
        render_result = render_saved_scene(
            config,
            video_progress_callback=video_progress if reporter is not None else None,
            progress_callback=None if reporter is None else reporter.event_callback,
        )
    except BaseException as error:
        if reporter is not None:
            reporter.failed(str(error))
        if telemetry is not None:
            telemetry.finalize(status="failed")
        raise
    if reporter is not None:
        reporter.stage_completed("render")
    log_stage_completion("render", render_result.output_root / "render_manifest.json")
    logging.info(
        "Rendered %d frame(s) for %d camera(s) under %s",
        render_result.frame_count,
        len(render_result.camera_names),
        render_result.output_root,
    )
    if tracking_request is not None:
        _release_cycles_session()
        from perpetua.pipelines.shared.package import package_dataset
        from perpetua.pipelines.shared.tracking.inputs import (
            archive_tracking_inputs,
            load_tracking_inputs,
            prepare_tracking_inputs,
        )

        run_root = Path(str(tracking_request["output_root"])).resolve().parent
        prepared_root = prepare_tracking_inputs(
            package.root, render_result.output_root, run_root / "tracking-inputs", copy_files=False,
        )
        prepared = load_tracking_inputs(prepared_root)
        archive_tracking_inputs(prepared_root, run_root / "tracking-inputs.tar")
        tracking_config = _tracking_config(
            tracking_request,
            package=package,
            camera_names=prepared.camera_names,
        )
        tracking_output = Path(str(tracking_request["output_root"])).resolve()
        if bool(tracking_request["overwrite_output"]) and tracking_output.exists():
            shutil.rmtree(tracking_output)
        if reporter is not None:
            reporter.stage_started("track", log_path=args.progress_log_path)
        try:
            tracking_result = run_tracking_pipeline(
                TrackingPipelinePaths(
                    scene_path=None, actor_recipe_path=None, render_root=prepared.root,
                    work_root=Path(str(tracking_request["work_root"])), output_root=tracking_output,
                    inputs_root=prepared.root, inputs=prepared, actor_surfaces=prepared.actor_surfaces,
                    scene_layout_path=prepared.window_path,
                ),
                tracking_config,
                layout=RenderLayout(),
                ignored_object_names=tuple(
                    str(value)
                    for value in tracking_request.get("ignored_object_names", ())
                ),
                shard_count=int(tracking_request["shard_count"]),
                overwrite_work=bool(tracking_request["overwrite_work"]),
                cleanup_work_arrays=not bool(
                    tracking_request["keep_work_arrays"]
                ),
                scene_already_open=False,
                telemetry=_tracking_telemetry(telemetry, reporter),
                progress_callback=(
                    None if reporter is None else reporter.event_callback
                ),
            )
        except BaseException as error:
            if reporter is not None:
                reporter.failed(str(error))
            if telemetry is not None:
                telemetry.finalize(status="failed")
            raise
        if reporter is not None:
            reporter.stage_completed("track")
        log_stage_completion("tracking-all", tracking_result)
        logging.info("Published tracking package under %s", tracking_result)
        if "rgb" in config.output_passes:
            package_dataset(
                tracking_output, run_root / "dataset", inputs_root=prepared.root,
                render_root=render_result.output_root,
            )
    if telemetry is not None:
        telemetry.finalize(status="ok")


if __name__ == "__main__":
    main()
