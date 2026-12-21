"""Strict TOML configuration for the staged indoor pipeline."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from perpetua.pipelines.indoor.actor.config import (
    ActorPipelineConfig,
    MotionSegment,
)
from perpetua.pipelines.indoor.actor.runtime_io import (
    split_segment_frames,
)
from perpetua.pipelines.indoor.camera.config import (
    CameraPlannerConfig,
    SingleRoomSDFAdamConfig,
    load_camera_planner_config,
)
from perpetua.pipelines.indoor.route_types import AdamRouteConfig
from perpetua.pipelines.indoor.seeds import IndoorSeedPlan

from .manifest import IndoorManifest, apply_pipeline_overrides, load_manifest
from .types import IndoorPipelineConfig

STAGE_ORDER = ("environment", "route", "actor", "camera", "package")
_DEPENDENCIES = {
    "environment": (),
    "route": ("environment",),
    "actor": ("environment", "route"),
    "camera": ("environment", "route", "actor"),
    "package": ("environment", "actor", "camera"),
}


@dataclass(frozen=True)
class RunConfig:
    stages: tuple[str, ...]
    output_dir: Path
    work_dir: Path
    resume: bool = False
    overwrite: bool = False


@dataclass(frozen=True)
class RuntimeConfig:
    blender: Path
    kimodo_python: Path
    smplx_addon_zip: Path


@dataclass(frozen=True)
class RouteConfig:
    write_visualization: bool = False
    navigation_cell_size: float = 0.25
    navigation_radius: float = 0.35
    controlled_motion_clearance: float = 0.70
    expressive_motion_clearance: float = 1.25
    maximum_navigation_layers: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.write_visualization, bool):
            raise TypeError("route.write_visualization must be a boolean")
        values = (
            self.navigation_cell_size,
            self.navigation_radius,
            self.controlled_motion_clearance,
            self.expressive_motion_clearance,
        )
        if any(
            not isinstance(value, (int, float)) or value <= 0
            for value in values
        ):
            raise ValueError("route navigation and clearance values must be positive")
        if not (
            self.navigation_radius
            < self.controlled_motion_clearance
            < self.expressive_motion_clearance
        ):
            raise ValueError(
                "route clearances must satisfy navigation < controlled < expressive"
            )
        if (
            isinstance(self.maximum_navigation_layers, bool)
            or not isinstance(self.maximum_navigation_layers, int)
            or self.maximum_navigation_layers < 1
        ):
            raise ValueError(
                "route.maximum_navigation_layers must be a positive integer"
            )


@dataclass(frozen=True)
class IndoorActorConfig:
    seed: int = 42
    fps: int = 30
    start_frame: int = 1
    denoising_steps: int = 100
    prompt_frames: int = 300
    num_transition_frames: int = 5
    boundary_keyframes: int = 2
    maximum_penetration_depth: float = 0.01
    bedlam_body_texture: Path | None = None
    bedlam_clothing_overlay: Path | None = None
    bedlam_wardrobe_catalog: Path | None = None
    bedlam_clothing_overlays: tuple[Path, ...] | None = None

    def __post_init__(self) -> None:
        for name in (
            "seed",
            "fps",
            "start_frame",
            "prompt_frames",
            "num_transition_frames",
            "boundary_keyframes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"actor.{name} must be an integer")
        if self.fps != 30:
            raise ValueError("actor.fps must be 30 for Kimodo SMPL-X assembly")
        if self.start_frame != 1:
            raise ValueError("actor.start_frame must be 1")
        if not 1 <= self.prompt_frames <= 300:
            raise ValueError("actor.prompt_frames must be in 1..300")


@dataclass(frozen=True)
class InputConfig:
    environment: Path | None = None
    route: Path | None = None
    actor: Path | None = None
    camera: Path | None = None


@dataclass(frozen=True)
class IndoorRunConfig:
    run: RunConfig
    runtime: RuntimeConfig
    frame_count: int
    indoor: IndoorPipelineConfig
    route: RouteConfig
    actor: IndoorActorConfig
    camera: CameraPlannerConfig | None
    single_room_sdf_adam: SingleRoomSDFAdamConfig | None = None
    adam_route: AdamRouteConfig | None = None
    inputs: InputConfig = field(default_factory=InputConfig)


def _table(document: dict[str, Any], name: str) -> dict[str, Any]:
    value = document.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"[{name}] table is required")
    return dict(value)


def _strict(table: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ValueError(f"unknown {label} setting(s): {', '.join(unknown)}")


def _path(value: object, base: Path, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a path string")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _stages(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("run.stages must be a nonempty array")
    result = tuple(str(stage) for stage in value)
    if len(set(result)) != len(result) or any(stage not in STAGE_ORDER for stage in result):
        raise ValueError(f"run.stages must contain unique values from {STAGE_ORDER}")
    positions = tuple(STAGE_ORDER.index(stage) for stage in result)
    if positions != tuple(sorted(positions)):
        raise ValueError("run.stages must follow pipeline order")
    return result


def _input_config(
    table: dict[str, Any],
    base: Path,
    stages: tuple[str, ...],
) -> InputConfig:
    allowed = {field.name for field in fields(InputConfig)}
    _strict(table, allowed, "inputs")
    values = {
        name: _path(value, base, f"inputs.{name}")
        for name, value in table.items()
    }
    for name, path in values.items():
        if not path.is_dir():
            raise FileNotFoundError(f"inputs.{name} is not a directory: {path}")
    inputs = InputConfig(**values)
    selected = set(stages)
    for stage in stages:
        for dependency in _DEPENDENCIES[stage]:
            supplied_by_run = dependency in selected and stages.index(dependency) < stages.index(stage)
            if not supplied_by_run and getattr(inputs, dependency) is None:
                raise ValueError(
                    f"stage {stage!r} requires an {dependency} checkpoint input"
                )
    return inputs


def _indoor_config(table: dict[str, Any]) -> IndoorPipelineConfig:
    _strict(
        table,
        {"mode", "seed", "room_type", "room_area_m2", "use_stock_doors"},
        "indoor",
    )
    mode = table.pop("mode", None)
    if mode not in {"single_room", "multi_room"}:
        raise ValueError("indoor.mode must be single_room or multi_room")
    room_type = table.get("room_type")
    room_area = table.get("room_area_m2")
    if mode == "single_room" and room_type is None:
        raise ValueError("single_room mode requires room_type")
    if mode == "multi_room" and (room_type is not None or room_area is not None):
        raise ValueError("multi_room mode cannot set room_type or room_area_m2")
    return IndoorPipelineConfig(**table)


def _route_config(table: dict[str, Any]) -> RouteConfig:
    allowed = {field.name for field in fields(RouteConfig)}
    _strict(table, allowed, "route")
    return RouteConfig(**table)


def _actor_config(table: dict[str, Any], base: Path) -> IndoorActorConfig:
    allowed = {field.name for field in fields(IndoorActorConfig)}
    _strict(table, allowed, "actor")
    values = dict(table)
    for name in ("bedlam_body_texture", "bedlam_clothing_overlay", "bedlam_wardrobe_catalog"):
        if name in values:
            values[name] = _path(values[name], base, f"actor.{name}")
    if "bedlam_clothing_overlays" in values:
        overlays = values["bedlam_clothing_overlays"]
        if not isinstance(overlays, list):
            raise ValueError("actor.bedlam_clothing_overlays must be a list")
        values["bedlam_clothing_overlays"] = tuple(
            _path(path, base, "actor.bedlam_clothing_overlays") for path in overlays
        )
    return IndoorActorConfig(**values)


# Kimodo needs enough frames to produce a recognisable action; below this a clip is not
# worth generating, and a single segment shorter than the transition cannot blend.
MINIMUM_TOTAL_FRAMES = 60


def build_actor_pipeline_config(
    actor: IndoorActorConfig,
    *,
    total_frames: int,
) -> ActorPipelineConfig:
    if total_frames < MINIMUM_TOTAL_FRAMES:
        raise ValueError(
            f"Adam route frame count must be at least {MINIMUM_TOTAL_FRAMES}"
        )
    # The same split the generation path uses, so validation cannot disagree with what is
    # actually sent to Kimodo.
    adam_segments = tuple(
        MotionSegment("free", frames, 0.0)
        for frames in split_segment_frames(total_frames, actor.prompt_frames)
    )
    return ActorPipelineConfig(
        seed=actor.seed,
        fps=actor.fps,
        start_frame=actor.start_frame,
        denoising_steps=actor.denoising_steps,
        prompt_frames=actor.prompt_frames,
        maximum_penetration_depth=actor.maximum_penetration_depth,
        bedlam_body_texture=actor.bedlam_body_texture,
        bedlam_clothing_overlay=actor.bedlam_clothing_overlay,
        bedlam_wardrobe_catalog=actor.bedlam_wardrobe_catalog,
        bedlam_clothing_overlays=actor.bedlam_clothing_overlays,
        segments=adam_segments,
        num_transition_frames=actor.num_transition_frames,
        boundary_keyframes=actor.boundary_keyframes,
    )


def _camera_config(
    table: dict[str, Any],
    base: Path,
    actor: IndoorActorConfig,
    *,
    frame_count: int,
    view_count: int,
) -> CameraPlannerConfig:
    return load_camera_planner_config(
        table,
        base,
        start_frame=actor.start_frame,
        end_frame=actor.start_frame + frame_count - 1,
        fps=float(actor.fps),
        view_count=view_count,
        seed=actor.seed,
    )


def _single_room_sdf_adam_config(
    table: dict[str, Any] | None,
    indoor: IndoorPipelineConfig,
) -> SingleRoomSDFAdamConfig | None:
    if indoor.room_type is None:
        if table is not None:
            raise ValueError("single_room_sdf_adam is only supported for single_room")
        return None
    # room_type is the real signal here -- every field on SingleRoomSDFAdamConfig
    # already has a sane default, so a single-room scene shouldn't require the
    # user to type out an empty [single_room_sdf_adam] section just to enable it.
    allowed = {field.name for field in fields(SingleRoomSDFAdamConfig)}
    if table is not None:
        _strict(table, allowed, "single_room_sdf_adam")
    return SingleRoomSDFAdamConfig(**(table or {}))


def _load_indoor_pipeline_document(
    document: dict[str, Any],
    *,
    base: Path,
) -> IndoorRunConfig:
    if not isinstance(document, dict):
        raise ValueError("indoor configuration must contain TOML tables")
    _strict(
        document,
        {
            "run",
            "runtime",
            "frame_count",
            "view_count",
            "indoor",
            "route",
            "actor",
            "camera",
            "single_room_sdf_adam",
            "adam_route",
            "inputs",
        },
        "top-level",
    )
    run_table = _table(document, "run")
    _strict(
        run_table,
        {"stages", "output_dir", "work_dir", "resume", "overwrite"},
        "run",
    )
    stages = _stages(run_table.pop("stages", None))
    run = RunConfig(
        stages=stages,
        output_dir=_path(run_table.pop("output_dir", None), base, "run.output_dir"),
        work_dir=_path(run_table.pop("work_dir", None), base, "run.work_dir"),
        **run_table,
    )
    if run.resume and run.overwrite:
        raise ValueError("run.resume and run.overwrite are mutually exclusive")
    frame_count = document["frame_count"]
    if (
        isinstance(frame_count, bool)
        or not isinstance(frame_count, int)
        or frame_count < MINIMUM_TOTAL_FRAMES
    ):
        raise ValueError(
            f"frame_count must be an integer of at least {MINIMUM_TOTAL_FRAMES}"
        )

    runtime_table = _table(document, "runtime")
    _strict(
        runtime_table,
        {"blender", "kimodo_python", "smplx_addon_zip"},
        "runtime",
    )
    runtime = RuntimeConfig(
        blender=_path(runtime_table["blender"], base, "runtime.blender"),
        kimodo_python=_path(
            runtime_table["kimodo_python"], base, "runtime.kimodo_python"
        ),
        smplx_addon_zip=_path(
            runtime_table["smplx_addon_zip"], base, "runtime.smplx_addon_zip"
        ),
    )
    indoor = _indoor_config(_table(document, "indoor"))
    route = _route_config(_table(document, "route"))
    actor = _actor_config(_table(document, "actor"), base)
    adam_route_table = (
        None if "adam_route" not in document else dict(document["adam_route"])
    )
    if adam_route_table is not None and "total_frames" in adam_route_table:
        raise ValueError(
            "adam_route.total_frames is not supported; use pipeline.frame_count"
        )
    adam_route = (
        None
        if adam_route_table is None
        else AdamRouteConfig(total_frames=frame_count, **adam_route_table)
    )
    if adam_route is None:
        raise ValueError("route.planner = 'adam' requires [adam_route]")
    camera = (
        None if "camera" not in document else _camera_config(
            _table(document, "camera"),
            base,
            actor,
            frame_count=frame_count,
            view_count=document["view_count"],
        )
    )
    single_room_sdf_adam = _single_room_sdf_adam_config(
        (dict(document["single_room_sdf_adam"]) if "single_room_sdf_adam" in document else None),
        indoor,
    )
    if "camera" in run.stages and single_room_sdf_adam is None:
        raise ValueError(
            "camera generation requires a single_room scene "
            "(indoor.mode = 'single_room'); multi_room is not yet supported"
        )
    inputs = _input_config(dict(document.get("inputs", {})), base, stages)
    return IndoorRunConfig(
        run=run,
        runtime=runtime,
        frame_count=frame_count,
        indoor=indoor,
        route=route,
        actor=actor,
        camera=camera,
        single_room_sdf_adam=single_room_sdf_adam,
        adam_route=adam_route,
        inputs=inputs,
    )


def _load_stage_config(
    manifest: IndoorManifest,
    stage: str,
    *,
    sections: set[str],
) -> tuple[dict[str, Any], Path]:
    try:
        source = manifest.stage_configs[stage]
    except KeyError as error:
        raise ValueError(f"indoor run is missing the {stage!r} stage config") from error
    document = tomllib.loads(source.read_text(encoding="utf-8"))
    _strict(document, sections, f"{stage} stage config")
    return document, source.parent


def _apply_overrides(document: dict[str, Any], overrides: tuple[str, ...]) -> None:
    for override in overrides:
        if not isinstance(override, str) or "=" not in override:
            raise ValueError("overrides must use key=TOML_VALUE")
        key, value_text = override.split("=", 1)
        parts = key.split(".")
        if not key or any(not part for part in parts):
            raise ValueError(f"invalid override path: {key!r}")
        try:
            value = tomllib.loads(f"value = {value_text}")["value"]
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"invalid TOML override value for {key!r}") from error
        table: dict[str, Any] = document
        for part in parts[:-1]:
            value_at_path = table.get(part)
            if not isinstance(value_at_path, dict):
                raise ValueError(f"override path does not exist: {key!r}")
            table = value_at_path
        leaf = parts[-1]
        if leaf not in table or isinstance(table[leaf], dict):
            raise ValueError(f"override path does not exist: {key!r}")
        table[leaf] = value


def load_indoor_manifest_config(
    path: str | Path | IndoorManifest,
    *,
    run_root: str | Path,
    overrides: tuple[str, ...] = (),
    runtime_profile: str = "deployed",
    resume_checkpoint: str | Path | None = None,
) -> IndoorRunConfig:
    """Compose a complete indoor run from reusable TOML components."""

    if runtime_profile != "deployed":
        raise ValueError(f"unsupported indoor runtime profile: {runtime_profile!r}")
    manifest = path if isinstance(path, IndoorManifest) else load_manifest(path)
    manifest, overrides = apply_pipeline_overrides(manifest, overrides)
    seeds = IndoorSeedPlan.from_master(
        manifest.seed,
        source=manifest.seed_source,
    )
    stage_sections = {
        "environment": {"indoor"},
        "route": {"route", "adam_route"},
        "actor": {"actor"},
        "camera": {"camera", "single_room_sdf_adam"},
    }
    selected_sections = {
        name: sections
        for name, sections in stage_sections.items()
        if name in manifest.scene_stages or name in manifest.stage_configs
    }
    loaded = {
        name: _load_stage_config(
            manifest,
            name,
            sections=sections,
        )
        for name, sections in selected_sections.items()
    }
    root = Path(run_root).expanduser().resolve()
    data_root = Path(os.environ["PERPETUA_DATA_ROOT"])
    document: dict[str, Any] = {
        "run": {
            "stages": list(manifest.scene_stages),
            "output_dir": str(root / "scene"),
            "work_dir": str(root / "scene-work"),
            "resume": False,
            "overwrite": False,
        },
        "frame_count": manifest.frame_count,
        "view_count": manifest.view_count,
        "runtime": {
            "blender": "/opt/blender/blender",
            "kimodo_python": "/opt/perpetua/bin/python",
            "smplx_addon_zip": str(
                data_root / "assets/smplx/smplx-models.zip"
            ),
        },
        "indoor": _table(loaded["environment"][0], "indoor"),
        "route": _table(loaded["route"][0], "route"),
        "actor": _table(loaded["actor"][0], "actor"),
        "inputs": dict(manifest.inputs),
    }
    indoor_table = document["indoor"]
    indoor_table["seed"] = seeds.environment
    if indoor_table.get("mode") == "single_room":
        indoor_table["room_type"] = manifest.room_type
        indoor_table["room_area_m2"] = manifest.room_area_m2
    else:
        if manifest.room_type is not None or manifest.room_area_m2 is not None:
            raise ValueError("multi_room runs cannot set pipeline room settings")
        indoor_table.pop("room_type", None)
        indoor_table.pop("room_area_m2", None)
    document["actor"]["seed"] = seeds.actor
    if "camera" in loaded:
        camera_document, camera_base = loaded["camera"]
        camera = _table(camera_document, "camera")
        if "defaults_file" in camera:
            camera["defaults_file"] = str(_path(camera["defaults_file"], camera_base, "camera.defaults_file"))
        camera.update(
            seed=seeds.camera,
            lens_mm=manifest.lens_mm,
            image_width=manifest.image_width,
            image_height=manifest.image_height,
        )
        document["camera"] = camera
        if "single_room_sdf_adam" in camera_document:
            document["single_room_sdf_adam"] = _table(camera_document, "single_room_sdf_adam")
    route_document = loaded["route"][0]
    if "adam_route" in route_document:
        document["adam_route"] = _table(route_document, "adam_route")
        document["adam_route"].update(
            actor_count=manifest.actor_count,
            seed=seeds.route,
        )
    _apply_overrides(document, overrides)
    config = _load_indoor_pipeline_document(document, base=manifest.config_base)
    if resume_checkpoint is None:
        return config
    return _resume_from_checkpoint(config, resume_checkpoint, overrides)


def _resume_from_checkpoint(
    config: IndoorRunConfig,
    checkpoint: str | Path,
    overrides: tuple[str, ...],
) -> IndoorRunConfig:
    checkpoint_path = Path(checkpoint).expanduser().resolve(strict=True)
    metadata_path = checkpoint_path / "checkpoint.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    stage = metadata.get("stage") if isinstance(metadata, dict) else None
    if stage not in STAGE_ORDER[:-1] or metadata.get("status") != "complete":
        raise ValueError(f"unsupported indoor resume checkpoint stage: {stage!r}")
    source_root = checkpoint_path.parents[1]
    request_path = source_root / "request.json"
    if not request_path.is_file():
        raise FileNotFoundError(request_path)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if not isinstance(request, dict):
        raise ValueError("indoor resume request must contain an object")
    if metadata.get("request_digest") != request.get("request_digest"):
        raise ValueError(f"{stage} checkpoint request digest does not match request")
    frozen_order = STAGE_ORDER[: STAGE_ORDER.index(stage) + 1]
    frozen_fields = {
        "environment": ("indoor.",),
        "route": ("indoor.", "route."),
        "actor": ("indoor.", "route.", "actor."),
        "camera": (
            "indoor.",
            "route.",
            "actor.",
            "camera.",
            "single_room_sdf_adam.",
        ),
    }[stage]
    for override in overrides:
        key = override.split("=", 1)[0]
        if stage != "environment" and key == "frame_count":
            raise ValueError("'frame_count' is frozen by the indoor checkpoint")
        if key.startswith(frozen_fields):
            raise ValueError(
                f"{key!r} is frozen by the {stage!r} indoor checkpoint"
            )
    inputs = {}
    for name in frozen_order:
        output = source_root / "stages" / name / "output"
        if not output.is_dir():
            raise FileNotFoundError(output)
        inputs[name] = output
    next_stages = tuple(
        name
        for name in config.run.stages
        if STAGE_ORDER.index(name) > STAGE_ORDER.index(stage)
    )
    source_frame_count = (
        config.frame_count if stage == "environment" else int(request["frame_count"])
    )
    camera = (
        config.camera
        if stage != "camera"
        else type(config.camera)(**request["camera"])
    )
    if stage in {"route", "actor"} and camera is not None:
        camera = replace(
            camera,
            end_frame=camera.start_frame + source_frame_count - 1,
        )
    source_sdf = request.get("single_room_sdf_adam")
    single_room_sdf_adam = (
        config.single_room_sdf_adam
        if stage != "camera"
        else None
        if source_sdf is None
        else SingleRoomSDFAdamConfig(**source_sdf)
    )
    return replace(
        config,
        run=replace(config.run, stages=next_stages),
        frame_count=source_frame_count,
        indoor=IndoorPipelineConfig(**request["indoor"]),
        route=(
            RouteConfig(**request["route"])
            if STAGE_ORDER.index(stage) >= STAGE_ORDER.index("route")
            else config.route
        ),
        actor=(
            IndoorActorConfig(**request["actor"])
            if STAGE_ORDER.index(stage) >= STAGE_ORDER.index("actor")
            else config.actor
        ),
        camera=camera,
        single_room_sdf_adam=single_room_sdf_adam,
        adam_route=(
            config.adam_route
            if stage == "environment"
            else None
            if request.get("adam_route") is None
            else AdamRouteConfig(**request["adam_route"])
        ),
        inputs=InputConfig(**inputs),
    )


__all__ = [
    "IndoorActorConfig",
    "AdamRouteConfig",
    "IndoorRunConfig",
    "InputConfig",
    "RouteConfig",
    "RunConfig",
    "RuntimeConfig",
    "STAGE_ORDER",
    "build_actor_pipeline_config",
    "load_indoor_manifest_config",
]
