# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Blender-compatible command-line entrypoint for point tracking."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

from perpetua.pipelines.shared.observability import (
    log_stage_completion,
)
from perpetua.pipelines.shared.progress import PipelineProgressReporter
from perpetua.pipelines.shared.telemetry import RunTelemetry
from perpetua.pipelines.shared.tracking.pipeline import (
    TrackingPipelinePaths,
    evaluate_shard,
    generate_candidates,
    merge_and_package,
    run_tracking_pipeline,
)
from perpetua.pipelines.shared.tracking.render_data import RenderLayout
from perpetua.pipelines.shared.tracking.types import TrackingConfig

__all__ = ["build_parser", "main", "script_arguments"]


def script_arguments(argv: Sequence[str] | None = None) -> list[str]:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--" in arguments:
        return arguments[arguments.index("--") + 1 :]
    return arguments


def _render_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--work-root", required=True, type=Path)
    parser.add_argument("--points-per-view", default=5120, type=int)
    parser.add_argument("--actor-fraction", default=0.30, type=float)
    parser.add_argument("--anchor-interval-seconds", default=60.0, type=float)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--actor-oversample-factor", default=2.0, type=float)
    parser.add_argument("--deduplication-radius-m", default=0.005, type=float)
    parser.add_argument("--visibility-depth-abs-m", default=0.005, type=float)
    parser.add_argument("--visibility-depth-relative", default=0.001, type=float)
    parser.add_argument("--source-projection-tolerance-px", default=0.25, type=float)
    parser.add_argument("--backend", choices=("numpy", "warp"), default="warp")
    parser.add_argument("--visibility-method", choices=("depth", "raycast"), default="depth")
    parser.add_argument("--ray-scene", type=Path,
                        help="Original animated .blend used for ray-cast visibility")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--visibility-batch-frames", default=32, type=int)
    parser.add_argument("--ignored-object-name", action="append", default=[])


def _telemetry_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--telemetry-dir", type=Path)


def _progress_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--progress-path", type=Path)
    parser.add_argument("--progress-log-path", type=Path)
    parser.add_argument("--pipeline-stages", nargs="+")
    parser.add_argument("--completed-stages", nargs="*")
    parser.add_argument("--timing-history", type=Path)
    parser.add_argument("--progress-profile")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perpetua track",
        description="Generate depth-consistent global TAPVid-3D tracks.",
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)

    prepare = subparsers.add_parser("prepare-inputs")
    prepare.add_argument("--scene-package", required=True, type=Path)
    prepare.add_argument("--render-package", required=True, type=Path)
    prepare.add_argument("--output-root", required=True, type=Path)
    prepare.add_argument("--archive", type=Path)
    prepare.add_argument("--local-links", action="store_true")
    prepare.add_argument("--copy-workers", type=int, default=8)
    prepare.add_argument("--capture-actor-surfaces", action="store_true")
    _telemetry_arguments(prepare)
    _progress_arguments(prepare)

    actors = subparsers.add_parser("prepare-actor-surfaces")
    actors.add_argument("--scene-package", required=True, type=Path)
    actors.add_argument("--render-package", required=True, type=Path)
    actors.add_argument("--inputs", required=True, type=Path)
    _telemetry_arguments(actors)
    _progress_arguments(actors)

    candidates = subparsers.add_parser("candidates")
    _render_arguments(candidates)
    _telemetry_arguments(candidates)
    _progress_arguments(candidates)
    candidates.add_argument("--overwrite-work", action="store_true")

    evaluate = subparsers.add_parser("evaluate-shard")
    evaluate.add_argument("--work-root", required=True, type=Path)
    evaluate.add_argument("--shard-index", required=True, type=int)
    evaluate.add_argument("--shard-count", required=True, type=int)
    evaluate.add_argument("--overwrite-shard", action="store_true")
    _telemetry_arguments(evaluate)
    _progress_arguments(evaluate)

    merge = subparsers.add_parser("merge")
    merge.add_argument("--work-root", required=True, type=Path)
    merge.add_argument("--output-root", required=True, type=Path)
    merge.add_argument("--keep-work-arrays", action="store_true")
    _telemetry_arguments(merge)
    _progress_arguments(merge)

    all_stages = subparsers.add_parser("all")
    _render_arguments(all_stages)
    _telemetry_arguments(all_stages)
    _progress_arguments(all_stages)
    all_stages.add_argument("--output-root", required=True, type=Path)
    all_stages.add_argument("--shard-count", default=1, type=int)
    all_stages.add_argument("--overwrite-work", action="store_true")
    all_stages.add_argument("--keep-work-arrays", action="store_true")
    return parser


def _config(arguments: argparse.Namespace, inputs) -> TrackingConfig:
    return TrackingConfig(
        start_frame=inputs.start_frame,
        end_frame=inputs.end_frame,
        fps=inputs.fps,
        camera_names=inputs.camera_names,
        points_per_view=arguments.points_per_view,
        actor_fraction=arguments.actor_fraction,
        anchor_interval_seconds=arguments.anchor_interval_seconds,
        seed=arguments.seed,
        actor_oversample_factor=arguments.actor_oversample_factor,
        deduplication_radius_m=arguments.deduplication_radius_m,
        visibility_depth_abs_m=arguments.visibility_depth_abs_m,
        visibility_depth_relative=arguments.visibility_depth_relative,
        source_projection_tolerance_px=arguments.source_projection_tolerance_px,
        backend=arguments.backend,
        visibility_method=arguments.visibility_method,
        device=arguments.device,
        visibility_batch_frames=arguments.visibility_batch_frames,
    )


def _paths(arguments, inputs, *, output):
    return TrackingPipelinePaths(
        scene_path=arguments.ray_scene, actor_recipe_path=None, render_root=inputs.root,
        work_root=arguments.work_root,
        output_root=arguments.output_root if output else None,
        inputs_root=inputs.root, inputs=inputs,
        actor_surfaces=inputs.actor_surfaces, scene_layout_path=inputs.window_path,
    )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(script_arguments(argv))
    telemetry = None
    reporter = None
    if arguments.telemetry_dir is not None:
        if arguments.stage == "prepare-inputs":
            run_root = arguments.output_root
        elif arguments.stage == "prepare-actor-surfaces":
            run_root = arguments.inputs
        else:
            run_root = arguments.work_root
        telemetry = RunTelemetry(
            arguments.telemetry_dir,
            domain="tracking",
            run_id=str(run_root.expanduser().resolve()),
            process=f"tracking-{arguments.stage}-{os.getpid()}",
        )
    if arguments.progress_path is not None:
        reporter = PipelineProgressReporter(
            arguments.progress_path,
            stages=tuple(arguments.pipeline_stages or ("track",)),
            completed_stages=tuple(arguments.completed_stages or ()),
            history_path=arguments.timing_history,
            profile=arguments.progress_profile,
            log_path=arguments.progress_log_path,
            telemetry=None,
        )
        reporter.stage_started("track", log_path=arguments.progress_log_path)
    coarse_telemetry = telemetry
    try:
        if arguments.stage == "prepare-inputs":
            from .inputs import archive_tracking_inputs, prepare_tracking_inputs
            result = prepare_tracking_inputs(
                arguments.scene_package, arguments.render_package, arguments.output_root,
                copy_files=not arguments.local_links,
                workers=arguments.copy_workers,
                capture_actor_surfaces=arguments.capture_actor_surfaces,
                progress_callback=None if reporter is None else reporter.event_callback,
            )
            if arguments.archive is not None:
                archive_tracking_inputs(result, arguments.archive)
        elif arguments.stage == "prepare-actor-surfaces":
            from .inputs import prepare_actor_inputs
            result = prepare_actor_inputs(
                arguments.scene_package, arguments.render_package, arguments.inputs,
                progress_callback=None if reporter is None else reporter.event_callback,
            )
        elif arguments.stage == "candidates":
            from .inputs import load_tracking_inputs
            inputs = load_tracking_inputs(arguments.inputs)
            with (
                coarse_telemetry.span("track", "candidate_generation")
                if coarse_telemetry is not None
                else nullcontext()
            ):
                result = generate_candidates(
                    _paths(arguments, inputs, output=False),
                    _config(arguments, inputs),
                    layout=RenderLayout(),
                    ignored_object_names=arguments.ignored_object_name,
                    overwrite=arguments.overwrite_work,
                    progress_callback=(
                        None if reporter is None else reporter.event_callback
                    ),
                )
        elif arguments.stage == "evaluate-shard":
            with (
                coarse_telemetry.span("track", "evaluate_shard")
                if coarse_telemetry is not None
                else nullcontext()
            ):
                result = evaluate_shard(
                    arguments.work_root,
                    arguments.shard_index,
                    arguments.shard_count,
                    overwrite=arguments.overwrite_shard,
                    telemetry=telemetry,
                    progress_callback=(
                        None if reporter is None else reporter.event_callback
                    ),
                )
        elif arguments.stage == "merge":
            with (
                coarse_telemetry.span("track", "merge_and_package")
                if coarse_telemetry is not None
                else nullcontext()
            ):
                result = merge_and_package(
                    arguments.work_root,
                    arguments.output_root,
                    cleanup_work_arrays=not arguments.keep_work_arrays,
                    progress_callback=(
                        None if reporter is None else reporter.event_callback
                    ),
                )
        elif arguments.stage == "all":
            from .inputs import load_tracking_inputs
            inputs = load_tracking_inputs(arguments.inputs)
            result = run_tracking_pipeline(
                _paths(arguments, inputs, output=True),
                _config(arguments, inputs),
                layout=RenderLayout(),
                ignored_object_names=arguments.ignored_object_name,
                shard_count=arguments.shard_count,
                overwrite_work=arguments.overwrite_work,
                cleanup_work_arrays=not arguments.keep_work_arrays,
                telemetry=coarse_telemetry,
                progress_callback=(
                    None if reporter is None else reporter.event_callback
                ),
            )
        else:  # pragma: no cover - argparse enforces the choices
            raise AssertionError(arguments.stage)
        if reporter is not None:
            reporter.stage_completed("track")
        log_stage_completion(f"tracking-{arguments.stage}", Path(result))
    except Exception as exc:
        if reporter is not None:
            reporter.failed(str(exc))
        if telemetry is not None:
            telemetry.finalize(status="failed")
        print(
            json.dumps(
                {
                    "status": "error",
                    "stage": arguments.stage,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    print(
        json.dumps(
            {"status": "ok", "stage": arguments.stage, "result": str(result)},
            sort_keys=True,
        )
    )
    if telemetry is not None:
        telemetry.finalize(status="ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
