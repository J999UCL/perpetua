"""Blender worker for one fail-closed indoor pipeline stage."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

from perpetua.pipelines.indoor.actor.blender_assembly import (
    prepare_actor_scene,
)
from perpetua.pipelines.indoor.adam_contract import AdamActorRoutes
from perpetua.pipelines.indoor.camera.config import (
    CameraPlannerConfig,
    SingleRoomSDFAdamConfig,
)
from perpetua.pipelines.indoor.camera.pipeline import (
    CameraPipelineConfig,
    prepare_camera_scene,
)
from perpetua.pipelines.indoor.route_stage import prepare_indoor_route
from perpetua.pipelines.shared.progress import PipelineProgressReporter
from perpetua.pipelines.shared.runtime import (
    load_build_manifest,
    validate_blender_base_runtime,
    validate_external_kimodo_runtime,
    validate_request_identity,
    validate_torch_runtime,
    validate_warp_runtime,
)
from perpetua.pipelines.shared.telemetry import RunTelemetry

from .config import (
    AdamRouteConfig,
    IndoorActorConfig,
    RouteConfig,
    build_actor_pipeline_config,
)
from .environment import generate_indoor_environment
from .types import IndoorPipelineConfig

STAGES = ("environment", "route", "actor", "camera", "package")
PIPELINE_STAGES = (*STAGES, "render", "track")
CAMERA_OUTPUT_FILES = (
    "scene.blend",
    "camera_recipe.json",
    "camera_validation.json",
)


def _camera_output_complete(output: Path) -> bool:
    return all(
        (output / name).is_file() and not (output / name).is_symlink()
        for name in CAMERA_OUTPUT_FILES
    )


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _request(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("indoor request must contain an object")
    return document


def _camera_config(document: dict[str, Any]) -> CameraPlannerConfig:
    return CameraPlannerConfig(**document)


def _report_progress(
    callback: Any,
    kind: str,
    phase: str,
    **details: Any,
) -> None:
    if callback is not None:
        callback({"kind": kind, "phase": phase, **details})


def _run_stage(
    document: dict[str, Any],
    stage: str,
    stage_root: Path,
    *,
    progress_callback: Any = None,
    overwrite_output: bool = False,
) -> dict[str, str]:
    work_root = Path(document["work_root"]).expanduser().resolve(strict=True)
    expected_stage_root = work_root / "stages" / stage
    if stage_root != expected_stage_root:
        raise ValueError(f"stage directory must be {expected_stage_root}")
    stage_inputs = document.get("stage_inputs", {})
    if not isinstance(stage_inputs, dict):
        raise ValueError("stage_inputs must contain an object")

    def stage_input(name: str) -> Path:
        return Path(
            stage_inputs.get(name, work_root / "stages" / name / "output")
        ).expanduser().resolve()

    environment_output = stage_input("environment")
    route_output = stage_input("route")
    actor_output = stage_input("actor")
    output = stage_root / "output"
    frame_count = document.get("frame_count")
    if (
        isinstance(frame_count, bool)
        or not isinstance(frame_count, int)
        or frame_count < 1
    ):
        raise ValueError("indoor request frame_count must be a positive integer")
    if stage == "package":
        from .pipeline import _publish_package

        package = _publish_package(
            document,
            Path(document["output"]),
            overwrite=overwrite_output,
            phase_callback=lambda phase: _report_progress(
                progress_callback,
                "package",
                phase,
            ),
        )
        return {"output": str(package.root)}
    if stage == "environment":
        _report_progress(progress_callback, "environment", "Infinigen generation")
        generate_indoor_environment(
            output,
            IndoorPipelineConfig(**document["indoor"]),
            progress_callback=progress_callback,
        )
    elif stage == "route":
        _report_progress(progress_callback, "route", "planning navigation")
        timeline = IndoorActorConfig(**document["actor"])
        indoor = IndoorPipelineConfig(**document["indoor"])
        route = RouteConfig(**document["route"])
        adam = AdamRouteConfig(**document["adam_route"])
        if adam.total_frames != frame_count:
            raise ValueError("route configuration does not match the run frame_count")
        actor = build_actor_pipeline_config(timeline, total_frames=frame_count)
        prepare_indoor_route(
            environment_output,
            output,
            actor,
            route_config=route,
            adam_route=adam,
            single_room=indoor.room_type is not None,
            progress_callback=progress_callback,
        )
    elif stage == "actor":
        _report_progress(progress_callback, "actor", "preparing animation")
        timeline = IndoorActorConfig(**document["actor"])
        routes = AdamActorRoutes.load(route_output / "adam_route_plan.json")
        if int(routes.trajectories_world.shape[1]) != frame_count:
            raise ValueError("route plan does not match the run frame_count")
        route_config = RouteConfig(**document["route"])
        actor = build_actor_pipeline_config(timeline, total_frames=frame_count)
        actor_kwargs = {}
        if progress_callback is not None:
            actor_kwargs["progress_callback"] = progress_callback
        prepare_actor_scene(
            environment_output,
            output,
            actor,
            kimodo_python=document["runtime"]["kimodo_python"],
            smplx_addon_zip=document["runtime"]["smplx_addon_zip"],
            work_dir=stage_root / "work",
            route_plan_path=route_output / "adam_route_plan.json",
            route_config=route_config,
            **actor_kwargs,
        )
    elif stage == "camera":
        if document.get("camera") is None:
            raise ValueError("camera is deferred for the Adam multi-actor pipeline")
        _report_progress(progress_callback, "camera", "preparing optimization")
        if _camera_output_complete(output):
            return {"output": str(output)}
        if output.exists():
            shutil.rmtree(output)
        camera = _camera_config(document["camera"])
        camera_kwargs = {}
        if progress_callback is not None:
            camera_kwargs["progress_callback"] = progress_callback
        prepare_camera_scene(
            actor_output,
            output,
            CameraPipelineConfig(
                planner=camera,
                semantic_metadata_path=environment_output / "MaskTag.json",
                single_room_sdf_adam=SingleRoomSDFAdamConfig(
                    **document["single_room_sdf_adam"]
                ),
                navigation_cache_path=route_output / "navigation_cache.npz",
                route_plan_path=route_output / "adam_route_plan.json",
                overwrite_output=False,
            ),
            **camera_kwargs,
        )
    else:
        raise ValueError(f"unsupported indoor stage {stage!r}")
    return {"output": str(output)}


def _validate_stage_runtime(stage: str, document: dict[str, Any]) -> None:
    build_manifest = load_build_manifest()
    validate_blender_base_runtime(build_manifest)
    if stage == "route":
        validate_torch_runtime(
            build_manifest,
            device=document["adam_route"]["device"],
        )
    elif stage == "actor":
        validate_external_kimodo_runtime(
            document["runtime"]["kimodo_python"],
            build_manifest,
        )
    elif stage == "camera":
        device = document["camera"]["device"]
        validate_torch_runtime(build_manifest, device=device)
        validate_warp_runtime(build_manifest, device=device)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--stage-dir", required=True, type=Path)
    parser.add_argument("--progress-path", type=Path)
    parser.add_argument("--log-path", type=Path)
    parser.add_argument("--pipeline-stages", nargs="+", choices=PIPELINE_STAGES)
    parser.add_argument("--completed-stages", nargs="*", choices=PIPELINE_STAGES)
    parser.add_argument("--timing-history", type=Path)
    parser.add_argument("--progress-profile")
    parser.add_argument("--telemetry-dir", type=Path)
    parser.add_argument("--overwrite-output", action="store_true")
    return parser


def _script_arguments(argv: Sequence[str] | None = None) -> list[str]:
    values = list(sys.argv[1:] if argv is None else argv)
    return values[values.index("--") + 1 :] if "--" in values else values


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(_script_arguments(argv))
    stage_root = arguments.stage_dir.expanduser().resolve()
    stage_root.mkdir(parents=True, exist_ok=True)
    result_path = stage_root / "attempt_result.json"
    progress_reporter = None
    telemetry = None
    telemetry_stage_scope = None
    status = "failed"
    try:
        document = _request(arguments.request.expanduser().resolve(strict=True))
        if arguments.telemetry_dir is not None:
            telemetry = RunTelemetry(
                arguments.telemetry_dir,
                domain="indoor",
                run_id=document["request_digest"],
                process=f"worker-{arguments.stage}-{os.getpid()}",
            )
        if (arguments.timing_history is None) != (arguments.progress_profile is None):
            raise ValueError("progress history requires both --timing-history and --progress-profile")
        if arguments.progress_path is not None:
            progress_reporter = PipelineProgressReporter(
                arguments.progress_path,
                stages=(arguments.stage,)
                if arguments.pipeline_stages is None
                else tuple(arguments.pipeline_stages),
                completed_stages=()
                if arguments.completed_stages is None
                else tuple(arguments.completed_stages),
                history_path=arguments.timing_history,
                profile=arguments.progress_profile,
                log_path=arguments.log_path,
                telemetry=telemetry,
            )
            progress_reporter.stage_started(arguments.stage)
            progress_reporter.phase("runtime preflight")
        elif telemetry is not None:
            telemetry_stage_scope = telemetry.span(arguments.stage, "stage")
            telemetry_stage_scope.__enter__()
        validate_request_identity(document["identity"])
        _validate_stage_runtime(arguments.stage, document)
        details = _run_stage(
            document,
            arguments.stage,
            stage_root,
            progress_callback=(
                None if progress_reporter is None else progress_reporter.event_callback
            ),
            overwrite_output=arguments.overwrite_output,
        )
        if progress_reporter is not None:
            progress_reporter.stage_completed(arguments.stage)
        _write_json(
            result_path,
            {
                "schema_version": 1,
                "status": "ok",
                "stage": arguments.stage,
                "request_digest": document["request_digest"],
                "details": details,
            },
        )
        status = "ok"
        return 0
    except Exception as error:
        if telemetry_stage_scope is not None:
            telemetry_stage_scope.__exit__(type(error), error, error.__traceback__)
            telemetry_stage_scope = None
        if progress_reporter is not None:
            progress_reporter.failed(str(error))
        _write_json(
            result_path,
            {
                "schema_version": 1,
                "status": "error",
                "stage": arguments.stage,
                "error_type": type(error).__name__,
                "message": str(error),
                "traceback": "".join(traceback.format_exception(error)),
            },
        )
        return 1
    finally:
        if telemetry_stage_scope is not None:
            telemetry_stage_scope.__exit__(None, None, None)
        if telemetry is not None:
            telemetry.finalize(status=status)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["STAGES", "main"]
