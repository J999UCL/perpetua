"""Orchestration for GPU camera trajectory optimization."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import CameraPlannerConfig, SingleRoomSDFAdamConfig
from .types import CameraPlan, CameraPlanningError

__all__ = [
    "CameraPipelineConfig",
    "CameraPipelineDependencies",
    "CameraSceneResult",
    "DEFAULT_DEPENDENCIES",
    "prepare_camera_in_active_scene",
    "prepare_camera_scene",
]

PIPELINE_SCHEMA_VERSION = 15
CAMERA_CONTROL_REPRESENTATION = "absolute_world_xyz_yaw_pitch_roll"
CAMERA_ORIENTATION_INTERPOLATION = "world_yaw_pitch_spline"


@dataclass(frozen=True)
class CameraPipelineConfig:
    planner: CameraPlannerConfig
    semantic_metadata_path: Path
    single_room_sdf_adam: SingleRoomSDFAdamConfig
    navigation_cache_path: Path
    route_plan_path: Path
    scene_filename: str = "scene.blend"
    actor_recipe_filename: str = "actor_recipe.json"
    actor_validation_filename: str = "actor_validation.json"
    scene_layout_filename: str = "scene_layout.json"
    overwrite_output: bool = False

    def __post_init__(self) -> None:
        metadata = Path(self.semantic_metadata_path).expanduser().resolve()
        if not metadata.is_file():
            raise FileNotFoundError(metadata)
        object.__setattr__(self, "semantic_metadata_path", metadata)
        if self.single_room_sdf_adam is None:
            raise ValueError("single_room_sdf_adam is required")
        for name in ("navigation_cache_path", "route_plan_path"):
            value = getattr(self, name)
            if value is None:
                raise ValueError(f"{name} is required")
            path = Path(value).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            object.__setattr__(self, name, path)


@dataclass(frozen=True)
class _Run:
    request: CameraPipelineConfig
    input_scene_dir: Path
    output_scene_dir: Path
    published_output_scene_dir: Path
    source_scene: Path
    actor_recipe_path: Path
    actor_validation_path: Path
    scene_layout_path: Path
    output_scene: Path
    recipe_path: Path
    validation_path: Path
    failure_path: Path
    sdf_path: Path
    progress_callback: Callable[[Mapping[str, Any]], None] | None

    def __getattr__(self, name: str) -> Any:
        try:
            return getattr(self.request, name)
        except AttributeError:
            return getattr(self.request.planner, name)


def _owned_paths(run: _Run) -> tuple[Path, ...]:
    paths = (
        run.output_scene,
        run.recipe_path,
        run.validation_path,
        run.failure_path,
    )
    return (*paths, run.sdf_path)


def _resolve_run(
    input_scene_dir: str | Path,
    output_scene_dir: str | Path,
    config: CameraPipelineConfig,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    published_output_scene_dir: str | Path | None = None,
) -> _Run:
    input_dir = Path(input_scene_dir).expanduser().resolve()
    output_dir = Path(output_scene_dir).expanduser().resolve()
    published_dir = (
        output_dir
        if published_output_scene_dir is None
        else Path(published_output_scene_dir).expanduser().resolve()
    )
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    if input_dir == output_dir:
        raise ValueError("output_scene_dir must differ from input_scene_dir")
    source_scene = input_dir / config.scene_filename
    actor_recipe = input_dir / config.actor_recipe_filename
    actor_validation = input_dir / config.actor_validation_filename
    for path in (source_scene, actor_recipe, actor_validation):
        if not path.is_file():
            raise FileNotFoundError(path)
    run = _Run(
        request=config,
        input_scene_dir=input_dir,
        output_scene_dir=output_dir,
        published_output_scene_dir=published_dir,
        source_scene=source_scene,
        actor_recipe_path=actor_recipe,
        actor_validation_path=actor_validation,
        scene_layout_path=input_dir / config.scene_layout_filename,
        output_scene=output_dir / "scene.blend",
        recipe_path=output_dir / "camera_recipe.json",
        validation_path=output_dir / "camera_validation.json",
        failure_path=output_dir / "camera_failure.json",
        sdf_path=output_dir / "single_room_camera_sdf.npz",
        progress_callback=progress_callback,
    )
    if not config.overwrite_output:
        existing = [str(path) for path in _owned_paths(run) if path.exists()]
        if existing:
            raise FileExistsError(
                "output artifacts already exist: " + ", ".join(existing)
            )
    return run


OpenScene = Callable[[_Run], None]
LoadInputs = Callable[[_Run], Any]
ExtractScene = Callable[[Any, _Run], Any]
BuildGeometryBackend = Callable[[Any, _Run], Any]
Optimize = Callable[[Any, Any, _Run], CameraPlan]
CreateCameras = Callable[[CameraPlan, _Run], Sequence[Any]]
SaveScene = Callable[[Path], None]
@dataclass(frozen=True)
class CameraPipelineDependencies:
    open_scene: OpenScene
    load_inputs: LoadInputs
    extract_scene: ExtractScene
    build_geometry_backend: BuildGeometryBackend
    optimize: Optimize
    create_cameras: CreateCameras
    save_scene: SaveScene


@dataclass(frozen=True)
class CameraSceneResult:
    config: CameraPipelineConfig
    input_scene_dir: Path
    output_scene_dir: Path
    output_scene: Path
    recipe_path: Path
    validation_path: Path
    plan: CameraPlan
    cameras: tuple[Any, ...]
    recipe: Mapping[str, Any]
    source_sha256: str
    saved: bool = True


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON cannot contain non-finite numbers")
        return value
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _json_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_value(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_value(tolist())
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(
                _json_value(document),
                handle,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _input_hashes(run: _Run) -> dict[str, str]:
    hashes = {
        "scene": _sha256(run.source_scene),
        "actor_recipe": _sha256(run.actor_recipe_path),
        "actor_validation": _sha256(run.actor_validation_path),
        "semantic_metadata": _sha256(run.semantic_metadata_path),
    }
    if run.scene_layout_path.is_file():
        hashes["scene_layout"] = _sha256(run.scene_layout_path)
    if run.navigation_cache_path is not None:
        hashes["navigation_cache"] = _sha256(run.navigation_cache_path)
    if run.route_plan_path is not None:
        hashes["route_plan"] = _sha256(run.route_plan_path)
    return hashes


def _layout_source(run: _Run, hashes: Mapping[str, str]) -> dict[str, Any] | None:
    digest = hashes.get("scene_layout")
    if digest is None:
        return None
    return {"path": str(run.scene_layout_path), "sha256": digest}


def _default_open_scene(run: _Run) -> None:
    from .blender_scene import open_blender_scene

    open_blender_scene(run.source_scene, run.request.planner)


def _default_load_inputs(run: _Run) -> Any:
    from .scene_inputs import load_camera_scene_inputs

    return load_camera_scene_inputs(
        run.actor_recipe_path,
        run.actor_validation_path,
        run.source_scene,
        run.scene_layout_path,
    )


def _default_extract_scene(inputs: Any, run: _Run) -> Any:
    from .blender_scene import extract_camera_scene

    actors = inputs.actors.actors
    return extract_camera_scene(
        actors[0],
        run.semantic_metadata_path,
        run.request.planner,
        layout=inputs.layout,
        progress_callback=run.progress_callback,
        other_actors=actors[1:],
    )


def _default_build_geometry_backend(extracted: Any, run: _Run) -> Any:
    from .warp_geometry import WarpGeometryBackend

    return WarpGeometryBackend(
        extracted.mesh,
        extracted.obstacle_mesh,
        run.request.planner,
    )


def _default_optimize(extracted: Any, geometry: Any, run: _Run) -> CameraPlan:
    from .optimizer import optimize_camera_plan

    return optimize_camera_plan(
        extracted,
        run.request.planner,
        run.request.single_room_sdf_adam,
        geometry_backend=geometry,
        sdf_path=run.sdf_path,
        navigation_cache_path=run.navigation_cache_path,
        route_plan_path=run.route_plan_path,
        progress_callback=run.progress_callback,
    )


def _default_create_cameras(plan: CameraPlan, run: _Run) -> Sequence[Any]:
    from .blender_cameras import create_blender_cameras

    return create_blender_cameras(plan, run.request.planner)


def _default_save_scene(output_scene: Path) -> None:
    import bpy

    output_scene.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{output_scene.stem}.", suffix=".blend", dir=output_scene.parent
    )
    os.close(descriptor)
    os.unlink(temporary)
    try:
        result = bpy.ops.wm.save_as_mainfile(
            filepath=temporary, check_existing=False, copy=True
        )
        if result != {"FINISHED"}:
            raise RuntimeError(f"Blender could not save {output_scene}")
        os.replace(temporary, output_scene)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _camera_records(plan: CameraPlan) -> list[dict[str, Any]]:
    return [
        {
            "name": f"Camera_View{trajectory.view_index}",
            "view_index": trajectory.view_index,
            "frames": [int(trajectory.frames[0]), int(trajectory.frames[-1])],
            "lens_mm": float(trajectory.lens_mm),
            "positions": trajectory.positions.tolist(),
            "aim_targets": trajectory.aim_targets.tolist(),
            "rolls": trajectory.rolls.tolist(),
        }
        for trajectory in plan.trajectories
    ]


def _optimizer_metadata(
    diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = {} if diagnostics is None else dict(_json_value(diagnostics))
    metadata.setdefault("representation", CAMERA_CONTROL_REPRESENTATION)
    metadata.setdefault("orientation_interpolation", CAMERA_ORIENTATION_INTERPOLATION)
    return metadata


DEFAULT_DEPENDENCIES = CameraPipelineDependencies(
    open_scene=_default_open_scene,
    load_inputs=_default_load_inputs,
    extract_scene=_default_extract_scene,
    build_geometry_backend=_default_build_geometry_backend,
    optimize=_default_optimize,
    create_cameras=_default_create_cameras,
    save_scene=_default_save_scene,
)


def _recipe(run: _Run, plan: CameraPlan, hashes: Mapping[str, str]) -> dict[str, Any]:
    return {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "source": {
            "scene": str(run.source_scene),
            "scene_sha256": hashes["scene"],
            "actor_recipe": str(run.actor_recipe_path),
            "actor_recipe_sha256": hashes["actor_recipe"],
            "actor_validation": str(run.actor_validation_path),
            "actor_validation_sha256": hashes["actor_validation"],
            "scene_layout": _layout_source(run, hashes),
            "navigation_cache": (
                {
                    "path": str(run.navigation_cache_path),
                    "sha256": hashes["navigation_cache"],
                }
                if run.navigation_cache_path is not None
                else None
            ),
            "route_plan": (
                {
                    "path": str(run.route_plan_path),
                    "sha256": hashes["route_plan"],
                }
                if run.route_plan_path is not None
                else None
            ),
        },
        "semantic_metadata": {
            "path": str(run.semantic_metadata_path),
            "sha256": hashes["semantic_metadata"],
        },
        "request": {
            "planner": _json_value(run.request.planner),
            "single_room_sdf_adam": _json_value(run.request.single_room_sdf_adam),
        },
        "cameras": _camera_records(plan),
        "optimizer": _optimizer_metadata(plan.diagnostics),
        "output": {
            "scene": str(run.published_output_scene_dir / "scene.blend"),
            "saved": True,
        },
    }


def _validation(
    run: _Run,
    plan: CameraPlan,
) -> dict[str, Any]:
    trajectories = tuple(plan.trajectories)
    return {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "valid": True,
        "recipe": {
            "path": str(run.published_output_scene_dir / "camera_recipe.json"),
            "sha256": _sha256(run.recipe_path),
        },
        "output": {
            "scene": str(run.published_output_scene_dir / "scene.blend"),
            "sha256": _sha256(run.output_scene),
            "saved": True,
        },
        "optimizer": _optimizer_metadata(plan.diagnostics),
        "checks": {
            "trajectory_count": len(trajectories),
            "start_frame": run.start_frame,
            "end_frame": run.end_frame,
            "fixed_lens": all(
                math.isclose(
                    float(trajectory.lens_mm),
                    float(run.request.planner.lens_mm),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
                for trajectory in trajectories
            ),
            "hard_valid": bool(plan.diagnostics.get("hard_valid", False)),
            "world_space": plan.diagnostics.get("representation")
            == CAMERA_CONTROL_REPRESENTATION,
        },
    }


def _prepare_camera_attempt(
    input_scene_dir: str | Path,
    output_scene_dir: str | Path,
    config: CameraPipelineConfig,
    *,
    dependencies: CameraPipelineDependencies | None = None,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    published_output_scene_dir: str | Path | None = None,
) -> CameraSceneResult:
    run = _resolve_run(
        input_scene_dir,
        output_scene_dir,
        config,
        progress_callback=progress_callback,
        published_output_scene_dir=published_output_scene_dir,
    )
    dependencies = DEFAULT_DEPENDENCIES if dependencies is None else dependencies
    if config.overwrite_output:
        for path in _owned_paths(run):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
    hashes = _input_hashes(run)
    extracted = None
    try:
        if run.progress_callback is not None:
            run.progress_callback({"kind": "camera", "phase": "opening scene"})
        dependencies.open_scene(run)
        if run.progress_callback is not None:
            run.progress_callback({"kind": "camera", "phase": "loading inputs"})
        inputs = dependencies.load_inputs(run)
        extracted = dependencies.extract_scene(inputs, run)
        if run.progress_callback is not None:
            run.progress_callback({"kind": "camera", "phase": "building evaluator"})
        geometry = dependencies.build_geometry_backend(extracted, run)
        try:
            plan = dependencies.optimize(extracted, geometry, run)
        finally:
            close = getattr(geometry, "close", None)
            if callable(close):
                close()
        if run.progress_callback is not None:
            run.progress_callback({"kind": "camera", "phase": "creating cameras"})
        cameras = tuple(dependencies.create_cameras(plan, run))
        recipe = _recipe(run, plan, hashes)
        if run.progress_callback is not None:
            run.progress_callback({"kind": "camera", "phase": "writing scene"})
        dependencies.save_scene(run.output_scene)
        _write_json(run.recipe_path, recipe)
        _write_json(run.validation_path, _validation(run, plan))
        return CameraSceneResult(
            config=config,
            input_scene_dir=run.input_scene_dir,
            output_scene_dir=run.output_scene_dir,
            output_scene=run.output_scene,
            recipe_path=run.recipe_path,
            validation_path=run.validation_path,
            plan=plan,
            cameras=cameras,
            recipe=recipe,
            source_sha256=hashes["scene"],
        )
    except Exception as exc:
        diagnostics = getattr(exc, "diagnostics", None)
        _write_json(
            run.failure_path,
            {
                "schema_version": PIPELINE_SCHEMA_VERSION,
                "stage": "optimization"
                if isinstance(exc, CameraPlanningError)
                else "execution",
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "optimizer": _optimizer_metadata(),
                "diagnostics": diagnostics,
            },
        )
        raise


def prepare_camera_scene(
    input_scene_dir: str | Path,
    output_scene_dir: str | Path,
    config: CameraPipelineConfig,
    *,
    dependencies: CameraPipelineDependencies | None = None,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> CameraSceneResult:
    """Build a camera scene in scratch space and publish it atomically."""

    output = Path(output_scene_dir).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    failure_path = output.parent / "camera_failure.json"
    if output.exists():
        if not config.overwrite_output:
            raise FileExistsError(f"camera output already exists: {output}")
        shutil.rmtree(output)
    for stale in output.parent.glob(f".{output.name}.camera-attempt-*"):
        if stale.is_dir():
            shutil.rmtree(stale)
        else:
            stale.unlink()
    attempt = Path(
        tempfile.mkdtemp(
            prefix=f".{output.name}.camera-attempt-",
            dir=output.parent,
        )
    )
    attempt_config = dataclasses.replace(config, overwrite_output=False)
    try:
        result = _prepare_camera_attempt(
            input_scene_dir,
            attempt,
            attempt_config,
            dependencies=dependencies,
            progress_callback=progress_callback,
            published_output_scene_dir=output,
        )
        try:
            (attempt / "single_room_camera_sdf.npz").unlink()
        except FileNotFoundError:
            pass
        os.replace(attempt, output)
        try:
            failure_path.unlink()
        except FileNotFoundError:
            pass
        return dataclasses.replace(
            result,
            config=config,
            output_scene_dir=output,
            output_scene=output / "scene.blend",
            recipe_path=output / "camera_recipe.json",
            validation_path=output / "camera_validation.json",
        )
    except BaseException:
        attempt_failure = attempt / "camera_failure.json"
        if attempt_failure.is_file():
            os.replace(attempt_failure, failure_path)
        shutil.rmtree(attempt, ignore_errors=True)
        raise


def prepare_camera_in_active_scene(
    input_scene_dir: str | Path,
    output_scene_dir: str | Path,
    config: CameraPipelineConfig,
    *,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> CameraSceneResult:
    """Prepare cameras using the Blender scene already in memory."""

    dependencies = dataclasses.replace(
        DEFAULT_DEPENDENCIES,
        open_scene=lambda _run: None,
    )
    return prepare_camera_scene(
        input_scene_dir,
        output_scene_dir,
        config,
        dependencies=dependencies,
        progress_callback=progress_callback,
    )
