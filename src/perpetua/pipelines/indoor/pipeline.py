"""Resumable end-to-end orchestration for canonical indoor scene packages."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from perpetua.pipelines.shared.contracts.scene_package import (
    ScenePackage,
    Timeline,
    file_sha256,
    load_scene_package,
)
from perpetua.pipelines.shared.progress import (
    PipelineDashboard,
    PipelineProgressReporter,
)
from perpetua.pipelines.shared.runtime import (
    load_build_manifest,
    load_runtime_identity,
    validate_host_python,
)
from perpetua.pipelines.shared.scene import (
    ScenePackageSources,
    publish_scene_package,
)
from perpetua.pipelines.shared.telemetry import RunTelemetry

from .config import IndoorRunConfig
from .types import IndoorStagePaths

PIPELINE_SCHEMA_VERSION = 3
STAGE_ORDER = ("environment", "route", "actor", "camera", "package")
STAGE_ARTIFACTS = {
    "environment": (
        "scene.blend",
        "MaskTag.json",
        "solve_state.json",
        "scene_layout.json",
    ),
    "route": (
        "adam_route_plan.json",
        "route_diagnostics.json",
        "navigation_cache.npz",
    ),
    "actor": (
        "scene.blend",
        "actor_recipe.json",
        "actor_validation.json",
        "scene_layout.json",
    ),
    "camera": (
        "scene.blend",
        "camera_recipe.json",
        "camera_validation.json",
    ),
}

CommandRunner = Callable[[str, list[str], Path], int]


def _stage_artifact_names(
    stage: str,
    document: Mapping[str, Any],
) -> tuple[str, ...]:
    if stage == "route" and document.get("route", {}).get("write_visualization"):
        return (*STAGE_ARTIFACTS["route"], "navigation_floorplan.png")
    names = STAGE_ARTIFACTS[stage]
    return names


def _json_write(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not valid UTF-8 JSON: {path}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{label} must contain an object")
    return document


def _canonical_json_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _canonical_json_value(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_canonical_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"cannot fingerprint value of type {type(value).__name__}")


def _runtime_file_identity(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve(strict=True)
    if resolved.is_symlink() or not resolved.is_file():
        raise ValueError(f"runtime input must be a plain file: {resolved}")
    return {
        "path": str(resolved),
        "size": resolved.stat().st_size,
        "sha256": file_sha256(resolved),
    }


def _stage_paths(run_root: Path, stage: str) -> IndoorStagePaths:
    root = run_root / "stages" / stage
    return IndoorStagePaths(
        root=root,
        output=root / "output",
        marker=root / "checkpoint.json",
        log=root / "blender.log",
    )


def _worker_command(
    blender: Path,
    request: Path,
    stage: str,
    stage_root: Path,
    *,
    progress_path: Path | None = None,
    log_path: Path | None = None,
    pipeline_stages: tuple[str, ...] = (),
    completed_stages: tuple[str, ...] = (),
    timing_history: Path | None = None,
    progress_profile: str | None = None,
    telemetry_dir: Path | None = None,
    overwrite_output: bool = False,
) -> list[str]:
    command = [
        str(blender),
        "--background",
        "--python-exit-code",
        "1",
        "--python-use-system-env",
        "--python-expr",
        (
            "from perpetua.pipelines.indoor.worker import main; "
            "raise SystemExit(main())"
        ),
        "--",
        "--request",
        str(request),
        "--stage",
        stage,
        "--stage-dir",
        str(stage_root),
    ]
    if progress_path is not None:
        assert (
            log_path is not None
            and timing_history is not None
            and progress_profile is not None
        )
        command.extend(
            (
                "--progress-path",
                str(progress_path),
                "--log-path",
                str(log_path),
                "--pipeline-stages",
                *pipeline_stages,
                "--completed-stages",
                *completed_stages,
                "--timing-history",
                str(timing_history),
                "--progress-profile",
                progress_profile,
            )
        )
    if telemetry_dir is not None:
        command.extend(("--telemetry-dir", str(telemetry_dir)))
    if overwrite_output:
        command.append("--overwrite-output")
    return command


def _run_worker(
    blender: Path,
    request: Path,
    stage: str,
    paths: IndoorStagePaths,
    *,
    progress_path: Path | None = None,
    pipeline_stages: tuple[str, ...] = (),
    completed_stages: tuple[str, ...] = (),
    timing_history: Path | None = None,
    progress_profile: str | None = None,
    telemetry_dir: Path | None = None,
    dashboard: bool = False,
    command_runner: CommandRunner | None = None,
    overwrite_output: bool = False,
) -> dict[str, Any]:
    paths.root.mkdir(parents=True, exist_ok=True)
    command = _worker_command(
        blender,
        request,
        stage,
        paths.root,
        progress_path=progress_path,
        log_path=paths.log,
        pipeline_stages=pipeline_stages,
        completed_stages=completed_stages,
        timing_history=timing_history,
        progress_profile=progress_profile,
        telemetry_dir=telemetry_dir,
        overwrite_output=overwrite_output,
    )
    if command_runner is not None:
        if dashboard:
            raise ValueError(
                "injected command execution does not support the local dashboard"
            )
        completed = command_runner(stage, command, paths.log)
    else:
        with paths.log.open("ab") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=os.environ.copy(),
            )
            if dashboard:
                assert progress_path is not None
                with PipelineDashboard(
                    progress_path,
                    title=f"Indoor pipeline · {paths.root.parents[1].name}",
                    log_path=paths.log,
                ) as live:
                    completed = live.watch_process(process)
            else:
                completed = process.wait()
    result_path = paths.root / "attempt_result.json"
    if not result_path.is_file():
        raise RuntimeError(
            f"{stage} worker exited {completed} without a result; "
            f"see {paths.log}"
        )
    result = _json_object(result_path, f"{stage} worker result")
    if completed != 0 or result.get("status") != "ok":
        raise RuntimeError(
            f"{stage} worker failed: {result.get('error_type', 'RuntimeError')}: "
            f"{result.get('message', 'unknown error')}; see {paths.log}"
        )
    return result


def _artifact_path_records(
    paths: IndoorStagePaths,
    stage: str,
) -> dict[str, dict[str, str]]:
    records = {}
    request = _json_object(paths.root.parents[1] / "request.json", "indoor request")
    names = list(_stage_artifact_names(stage, request))
    for name in names:
        path = paths.output / name
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"{stage} stage did not produce {path}")
        records[name] = {
            "path": path.relative_to(paths.root).as_posix(),
        }
    return records


def _artifact_records(paths: IndoorStagePaths, stage: str) -> dict[str, dict[str, str]]:
    records = _artifact_path_records(paths, stage)
    for record in records.values():
        record["sha256"] = file_sha256(paths.root / record["path"])
    return records


def _stage_input_path_records(
    paths: IndoorStagePaths,
    stage: str,
    stage_inputs: Mapping[str, str | Path] | None = None,
) -> dict[str, dict[str, str]]:
    run_root = paths.root.parents[1]
    supplied = {} if stage_inputs is None else stage_inputs
    environment = Path(
        supplied.get(
            "environment",
            run_root / "stages" / "environment" / "output",
        )
    )
    route = Path(
        supplied.get("route", run_root / "stages" / "route" / "output")
    )
    actor = Path(
        supplied.get("actor", run_root / "stages" / "actor" / "output")
    )
    input_paths: dict[str, Path] = {}
    if stage == "route":
        input_paths = {
            f"environment/{name}": environment / name
            for name in STAGE_ARTIFACTS["environment"]
        }
    elif stage == "actor":
        input_paths = {
            f"environment/{name}": environment / name
            for name in STAGE_ARTIFACTS["environment"]
        }
        input_paths["route/adam_route_plan.json"] = route / "adam_route_plan.json"
    elif stage == "camera":
        input_paths = {
            f"actor/{name}": actor / name for name in STAGE_ARTIFACTS["actor"]
        }
        input_paths["environment/MaskTag.json"] = environment / "MaskTag.json"
        input_paths["route/adam_route_plan.json"] = route / "adam_route_plan.json"
        input_paths["route/navigation_cache.npz"] = route / "navigation_cache.npz"
    records = {}
    for name, path in sorted(input_paths.items()):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"{stage} stage input is missing: {path}")
        records[name] = {
            "path": (
                path.relative_to(run_root).as_posix()
                if path.is_relative_to(run_root)
                else str(path)
            ),
        }
    return records


def _stage_input_records(
    paths: IndoorStagePaths,
    stage: str,
    stage_inputs: Mapping[str, str | Path] | None = None,
) -> dict[str, dict[str, str]]:
    records = _stage_input_path_records(paths, stage, stage_inputs)
    run_root = paths.root.parents[1]
    for record in records.values():
        path = Path(record["path"])
        if not path.is_absolute():
            path = run_root / path
        record["sha256"] = file_sha256(path)
    return records


def _write_stage_marker(
    paths: IndoorStagePaths,
    stage: str,
    digest: str,
    stage_digest: str,
    *,
    stage_inputs: Mapping[str, str | Path] | None = None,
) -> None:
    _json_write(
        paths.marker,
        {
            "schema_version": 2,
            "status": "complete",
            "stage": stage,
            "request_digest": digest,
            "stage_digest": stage_digest,
            "inputs": _stage_input_records(paths, stage, stage_inputs),
            "artifacts": _artifact_records(paths, stage),
        },
    )


def _validate_stage_marker(
    paths: IndoorStagePaths,
    stage: str,
    digest: str,
    *,
    compatible_digests: frozenset[str] = frozenset(),
    stage_inputs: Mapping[str, str | Path] | None = None,
) -> None:
    marker = _json_object(paths.marker, f"{stage} completion marker")
    if marker.get("request_digest") not in {digest, *compatible_digests}:
        raise ValueError(f"{stage} stage belongs to another indoor request")
    if marker.get("status") != "complete" or marker.get("stage") != stage:
        raise ValueError(f"{stage} completion marker is not accepted")
    expected_inputs = _stage_input_path_records(paths, stage, stage_inputs)
    if not _record_paths_match(marker.get("inputs"), expected_inputs):
        raise ValueError(f"{stage} stage inputs changed after completion")
    expected = _artifact_path_records(paths, stage)
    if not _record_paths_match(marker.get("artifacts"), expected):
        raise ValueError(f"{stage} stage artifacts changed after completion")


def _record_paths_match(stored: object, expected: Mapping[str, object]) -> bool:
    if not isinstance(stored, dict):
        return False
    for name, expected_record in expected.items():
        stored_record = stored.get(name)
        if not isinstance(stored_record, dict) or not isinstance(expected_record, dict):
            return False
        if stored_record.get("path") != expected_record.get("path"):
            return False
    return True


def _stage_request_identity(request: Mapping[str, Any], stage: str) -> dict[str, Any]:
    keys = ["schema_version", "frame_count", "indoor"]
    if stage in {"route", "actor", "camera"}:
        keys.extend(("route", "adam_route"))
    if stage in {"actor", "camera"}:
        keys.extend(("actor", "runtime"))
    if stage == "camera":
        keys.extend(("camera", "single_room_sdf_adam"))
    identity = _canonical_json_value(request.get("identity", {}))
    sources = identity.get("sources") if isinstance(identity, dict) else None
    if isinstance(sources, dict):
        sources.pop("pipeline", None)
    return {
        **{key: _canonical_json_value(request.get(key)) for key in keys},
        "identity": identity,
    }


def _find_reusable_stage_source(
    work_parent: Path,
    output_name: str,
    current_run_root: Path,
    stage: str,
    stage_digest: str,
    current_request: Mapping[str, Any],
    *,
    allow_source_upgrade: bool,
) -> Path | None:
    """Find a completed stage that is exact, or semantically reusable on resume."""

    if not work_parent.is_dir():
        return None
    for candidate_root in sorted(work_parent.glob(f"{output_name}-*")):
        if candidate_root == current_run_root or not candidate_root.is_dir():
            continue
        candidate_paths = _stage_paths(candidate_root, stage)
        if not candidate_paths.marker.is_file():
            continue
        try:
            marker = _json_object(candidate_paths.marker, f"{stage} completion marker")
            candidate_request = _json_object(
                candidate_root / "request.json", "indoor request"
            )
        except ValueError:
            continue
        if marker.get("status") != "complete" or marker.get("stage") != stage:
            continue
        exact = marker.get("stage_digest") == stage_digest
        semantic = allow_source_upgrade and _stage_request_identity(
            candidate_request, stage
        ) == _stage_request_identity(current_request, stage)
        if not exact and not semantic:
            continue
        if semantic:
            if not _record_paths_match(
                marker.get("inputs"),
                _stage_input_path_records(candidate_paths, stage),
            ):
                continue
            if not _record_paths_match(
                marker.get("artifacts"),
                _artifact_path_records(candidate_paths, stage),
            ):
                continue
        else:
            if marker.get("inputs") != _stage_input_records(candidate_paths, stage):
                continue
            if marker.get("artifacts") != _artifact_records(candidate_paths, stage):
                continue
        return candidate_paths.root
    return None


def _ensure_stage(
    blender: Path,
    request_path: Path,
    run_root: Path,
    stage: str,
    digest: str,
    stage_digest: str,
    *,
    resume: bool,
    work_parent: Path,
    output_name: str,
    compatible_digests: frozenset[str] = frozenset(),
    progress_path: Path | None = None,
    pipeline_stages: tuple[str, ...] = (),
    completed_stages: tuple[str, ...] = (),
    timing_history: Path | None = None,
    progress_profile: str | None = None,
    telemetry_dir: Path | None = None,
    dashboard: bool = False,
    command_runner: CommandRunner | None = None,
) -> IndoorStagePaths:
    paths = _stage_paths(run_root, stage)
    request = (
        _json_object(request_path, "indoor request")
        if request_path.is_file()
        else {}
    )
    stage_inputs = request.get("stage_inputs")
    if stage_inputs is not None and not isinstance(stage_inputs, dict):
        raise ValueError("indoor request stage_inputs must contain an object")
    if resume and paths.marker.is_file():
        _validate_stage_marker(
            paths,
            stage,
            digest,
            compatible_digests=compatible_digests,
            stage_inputs=stage_inputs,
        )
        return paths
    reusable = _find_reusable_stage_source(
        work_parent,
        output_name,
        run_root,
        stage,
        stage_digest,
        request,
        allow_source_upgrade=resume,
    )
    if reusable is not None:
        if paths.root.exists():
            shutil.rmtree(paths.root)
        shutil.copytree(reusable, paths.root, copy_function=os.link)
        marker = _json_object(paths.marker, f"{stage} completion marker")
        marker["request_digest"] = digest
        marker["stage_digest"] = stage_digest
        marker["inputs"] = _stage_input_records(paths, stage, stage_inputs)
        marker["artifacts"] = _artifact_records(paths, stage)
        _json_write(paths.marker, marker)
        return paths
    if paths.root.exists():
        shutil.rmtree(paths.root)
    worker_kwargs = {}
    if telemetry_dir is not None:
        worker_kwargs["telemetry_dir"] = telemetry_dir
    if progress_path is not None:
        progress = PipelineProgressReporter(
            progress_path,
            stages=pipeline_stages,
            completed_stages=completed_stages,
            history_path=timing_history,
            profile=progress_profile,
            log_path=paths.log,
        )
        progress.stage_started(stage, log_path=paths.log)
        worker_kwargs.update(
            progress_path=progress_path,
            pipeline_stages=pipeline_stages,
            completed_stages=completed_stages,
            timing_history=timing_history,
            progress_profile=progress_profile,
            dashboard=dashboard,
        )
    result = _run_worker(
        blender,
        request_path,
        stage,
        paths,
        command_runner=command_runner,
        **worker_kwargs,
    )
    if result.get("request_digest") != digest:
        raise ValueError(f"{stage} worker returned the wrong request digest")
    _write_stage_marker(
        paths, stage, digest, stage_digest, stage_inputs=stage_inputs
    )
    return paths


def _completed_output(output: Path, digest: str) -> ScenePackage | None:
    if not output.exists():
        return None
    package = load_scene_package(output)
    if package.pipeline != "indoor":
        raise ValueError("existing output is not an indoor scene package")
    if package.request_digest != digest:
        raise ValueError("existing output belongs to a different indoor request")
    return package


def _camera_names(recipe_path: Path) -> tuple[str, ...]:
    recipe = _json_object(recipe_path, "camera recipe")
    cameras = recipe.get("cameras")
    if not isinstance(cameras, list):
        raise ValueError("camera recipe has no camera list")
    names = tuple(
        item.get("name") if isinstance(item, dict) else None for item in cameras
    )
    return tuple(str(name) for name in names)


def _publish_package(
    request: Mapping[str, Any],
    output: Path,
    *,
    overwrite: bool,
    phase_callback: Callable[[str], None] | None = None,
) -> ScenePackage:
    run_root = Path(str(request["work_root"]))
    stage_outputs = {
        name: Path(str(path))
        for name, path in request["stage_inputs"].items()
    }
    environment = stage_outputs["environment"]
    actor = stage_outputs["actor"]
    camera = stage_outputs["camera"]
    frame_count = int(request["frame_count"])
    camera_names = _camera_names(camera / "camera_recipe.json")
    candidate = run_root / "package"
    if candidate.exists():
        shutil.rmtree(candidate)
    if phase_callback is not None:
        phase_callback("package assembly")
    actor_config = request["actor"]
    publish_scene_package(
        candidate,
        ScenePackageSources(
            pipeline="indoor",
            request_digest=str(request["request_digest"]),
            seeds={
                "scene": int(request["indoor"]["seed"]),
                "actor": int(actor_config["seed"]),
                "camera": int(request["camera"]["seed"]),
            },
            identity=request["identity"],
            timeline=Timeline(
                start_frame=int(actor_config["start_frame"]),
                end_frame=int(actor_config["start_frame"]) + frame_count - 1,
                frame_count=frame_count,
                fps=float(actor_config["fps"]),
            ),
            scene=camera / "scene.blend",
            environment={
                "layout": environment / "scene_layout.json",
                "semantic_metadata": environment / "MaskTag.json",
                "solve_state": environment / "solve_state.json",
            },
            actor_recipe=actor / "actor_recipe.json",
            actor_validation=actor / "actor_validation.json",
            camera_recipe=camera / "camera_recipe.json",
            camera_validation=camera / "camera_validation.json",
            camera_names=camera_names,
        ),
    )
    if phase_callback is not None:
        phase_callback("promotion")
    if output.exists():
        if not overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    os.replace(candidate, output)
    return load_scene_package(output)


@dataclass(frozen=True)
class IndoorRunResult:
    run_root: Path
    stage_outputs: Mapping[str, Path]
    package: ScenePackage | None


def _run_config_digest(
    config: IndoorRunConfig,
    runtime_identity: Mapping[str, Any],
) -> str:
    document = _canonical_json_value(config)
    document["run"].pop("resume")
    document["run"].pop("overwrite")
    document["runtime"] = {
        "blender": _runtime_file_identity(config.runtime.blender),
        "kimodo_python": _runtime_file_identity(config.runtime.kimodo_python),
        "smplx_addon_zip": _runtime_file_identity(config.runtime.smplx_addon_zip),
    }
    document["identity"] = _canonical_json_value(runtime_identity)
    payload = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _digest_payload(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _stage_digests(
    config: IndoorRunConfig,
    runtime_identity: Mapping[str, Any],
) -> dict[str, str]:
    """One cumulative digest per stage: environment -> route -> actor ->
    camera -> package, each depending only on its own config plus the
    previous stage's digest. A change to camera/single_room_sdf_adam does
    not touch environment/route/actor's digests, since neither stage reads
    that config -- so those stages stay reusable across a config change
    that only affects a later stage.
    """

    indoor = _canonical_json_value(config.indoor)
    indoor.pop("overwrite")
    indoor.pop("resume")
    runtime = {
        "blender": _runtime_file_identity(config.runtime.blender),
        "kimodo_python": _runtime_file_identity(config.runtime.kimodo_python),
        "smplx_addon_zip": _runtime_file_identity(config.runtime.smplx_addon_zip),
    }
    identity = _canonical_json_value(runtime_identity)
    environment = _digest_payload(
        {
            "pipeline_schema": PIPELINE_SCHEMA_VERSION,
            "indoor": indoor,
            "runtime": runtime,
            "identity": identity,
        }
    )
    route = _digest_payload(
        {
            "upstream": environment,
            "route": _canonical_json_value(config.route),
            "adam_route": _canonical_json_value(config.adam_route),
        }
    )
    actor = _digest_payload(
        {"upstream": route, "actor": _canonical_json_value(config.actor)}
    )
    camera = _digest_payload(
        {
            "upstream": actor,
            "camera": _canonical_json_value(config.camera),
            "single_room_sdf_adam": _canonical_json_value(config.single_room_sdf_adam),
        }
    )
    package = _digest_payload({"upstream": camera})
    return {
        "environment": environment,
        "route": route,
        "actor": actor,
        "camera": camera,
        "package": package,
    }


def _run_stage_inputs(config: IndoorRunConfig, run_root: Path) -> dict[str, str]:
    selected = set(config.run.stages)
    result = {}
    for stage in STAGE_ORDER[:-1]:
        external = getattr(config.inputs, stage)
        if stage in selected:
            path = run_root / "stages" / stage / "output"
        elif external is not None:
            path = external
        else:
            continue
        result[stage] = str(path)
    return result


def _run_request_document(
    config: IndoorRunConfig,
    digest: str,
    run_root: Path,
    runtime_identity: Mapping[str, Any],
) -> dict[str, Any]:
    indoor = _canonical_json_value(config.indoor)
    indoor.pop("overwrite")
    indoor.pop("resume")
    actor = _canonical_json_value(config.actor)
    return {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "request_digest": digest,
        "work_root": str(run_root),
        "output": str(config.run.output_dir),
        "stage_inputs": _run_stage_inputs(config, run_root),
        "frame_count": config.frame_count,
        "indoor": indoor,
        "route": _canonical_json_value(config.route),
        "actor": actor,
        "camera": _canonical_json_value(config.camera),
        "single_room_sdf_adam": _canonical_json_value(config.single_room_sdf_adam),
        "adam_route": _canonical_json_value(config.adam_route),
        "runtime": {
            "kimodo_python": str(config.runtime.kimodo_python),
            "smplx_addon_zip": str(config.runtime.smplx_addon_zip),
        },
        "identity": _canonical_json_value(runtime_identity),
    }


def run_indoor_pipeline(
    config: IndoorRunConfig,
    *,
    dashboard: bool = False,
    progress_path: Path | None = None,
    pipeline_stages: tuple[str, ...] | None = None,
    progress_profile: str | None = None,
    command_runner: CommandRunner | None = None,
) -> IndoorRunResult:
    """Execute the configured indoor stage interval from durable checkpoints."""

    if not isinstance(config, IndoorRunConfig):
        raise TypeError("config must be IndoorRunConfig")
    build_manifest = load_build_manifest()
    validate_host_python(build_manifest)
    runtime_identity = load_runtime_identity()
    blender = config.runtime.blender
    if not blender.is_file() or not os.access(blender, os.X_OK):
        raise PermissionError(f"Blender is not executable: {blender}")

    output = config.run.output_dir
    work_parent = config.run.work_dir
    if output == work_parent or work_parent.is_relative_to(output):
        raise ValueError("run.work_dir must be outside run.output_dir")
    output.parent.mkdir(parents=True, exist_ok=True)
    work_parent.mkdir(parents=True, exist_ok=True)
    if output.parent.stat().st_dev != work_parent.stat().st_dev:
        raise ValueError("run.work_dir and run.output_dir must share a filesystem")
    digest = _run_config_digest(config, runtime_identity)
    stage_digests = _stage_digests(config, runtime_identity)
    run_root = work_parent / f"{output.name}-{digest[:12]}"
    if "package" in config.run.stages and output.exists():
        if config.run.resume:
            package = _completed_output(output, digest)
            assert package is not None
            return IndoorRunResult(
                run_root,
                {
                    name: Path(path)
                    for name, path in _run_stage_inputs(config, run_root).items()
                },
                package,
            )
        if not config.run.overwrite:
            raise FileExistsError(output)
    if run_root.exists() and not config.run.resume:
        if not config.run.overwrite:
            raise FileExistsError(
                f"work checkpoint exists; set run.resume or run.overwrite: {run_root}"
            )
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    controller_telemetry = RunTelemetry(
        run_root / "timing",
        domain="indoor",
        run_id=digest,
        process=f"controller-{os.getpid()}",
    )

    request = _run_request_document(config, digest, run_root, runtime_identity)
    request_path = run_root / "request.json"
    if request_path.is_file():
        if _json_object(request_path, "indoor request") != request:
            raise ValueError("resume work directory belongs to another request")
    else:
        _json_write(request_path, request)

    _json_write(
        run_root / "run_manifest.json",
        {
            "schema_version": 1,
            "status": "running",
            "request_digest": digest,
            "stages": list(config.run.stages),
            "output": str(output),
        },
    )
    stage_outputs = {
        name: Path(path) for name, path in request["stage_inputs"].items()
    }
    completed_stages: list[str] = []
    progress_enabled = dashboard or progress_path is not None
    progress_path = (
        run_root / "progress.json"
        if progress_enabled and progress_path is None
        else progress_path
    )
    progress_stages = (
        config.run.stages if pipeline_stages is None else pipeline_stages
    )
    timing_history = (
        work_parent / ".indoor_stage_timings.jsonl"
        if progress_enabled
        else None
    )
    telemetry_dir = run_root / "timing"
    for stage in config.run.stages:
        if stage == "package":
            break
        paths = _ensure_stage(
            blender,
            request_path,
            run_root,
            stage,
            digest,
            stage_digests[stage],
            resume=config.run.resume,
            work_parent=work_parent,
            output_name=output.name,
            progress_path=progress_path,
            pipeline_stages=progress_stages if progress_enabled else (),
            completed_stages=tuple(completed_stages),
            timing_history=timing_history,
            progress_profile=digest if progress_profile is None else progress_profile,
            telemetry_dir=telemetry_dir if progress_enabled else None,
            dashboard=dashboard,
            command_runner=command_runner,
        )
        stage_outputs[stage] = paths.output
        completed_stages.append(stage)

    package = None
    if "package" in config.run.stages:
        package_reporter = (
            PipelineProgressReporter(
                progress_path,
                stages=progress_stages,
                completed_stages=tuple(completed_stages),
                history_path=timing_history,
                profile=digest if progress_profile is None else progress_profile,
                telemetry=controller_telemetry,
            )
            if command_runner is None and progress_enabled and progress_path is not None
            else None
        )
        package_dashboard = (
            PipelineDashboard(
                progress_path,
                title=f"Indoor pipeline · {run_root.name}",
            )
            if dashboard and progress_path is not None
            else None
        )
        if package_dashboard is not None:
            package_dashboard.__enter__()
        if package_reporter is not None:
            package_reporter.stage_started("package")
            package_reporter.phase("input validation")
            if package_dashboard is not None:
                package_dashboard.refresh()
        def package_phase(phase: str) -> None:
            if package_reporter is not None:
                package_reporter.phase(phase)
            if package_dashboard is not None:
                package_dashboard.refresh()

        if command_runner is None:
            package = _publish_package(
                request,
                output,
                overwrite=config.run.overwrite,
                phase_callback=package_phase,
            )
        else:
            paths = _stage_paths(run_root, "package")
            _run_worker(
                blender,
                request_path,
                "package",
                paths,
                command_runner=command_runner,
                overwrite_output=config.run.overwrite,
                progress_path=progress_path,
                pipeline_stages=progress_stages if progress_enabled else (),
                completed_stages=tuple(completed_stages),
                timing_history=timing_history,
                progress_profile=digest if progress_profile is None else progress_profile,
                telemetry_dir=telemetry_dir if progress_enabled else None,
            )
            package = load_scene_package(output)
        if package_reporter is not None:
            package_reporter.stage_completed("package")
            if package_dashboard is not None:
                package_dashboard.refresh()
        if package_dashboard is not None:
            package_dashboard.__exit__(None, None, None)

    _json_write(
        run_root / "run_manifest.json",
        {
            "schema_version": 1,
            "status": "complete",
            "request_digest": digest,
            "stages": list(config.run.stages),
            "stage_outputs": {
                name: str(path) for name, path in sorted(stage_outputs.items())
            },
            "output": str(output),
        },
    )
    controller_telemetry.finalize(status="ok")
    return IndoorRunResult(run_root, stage_outputs, package)


__all__ = [
    "IndoorRunResult",
    "PIPELINE_SCHEMA_VERSION",
    "STAGE_ORDER",
    "run_indoor_pipeline",
]
