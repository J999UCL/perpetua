"""In-process Infinigen environment generation used by the indoor worker."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .types import IndoorPipelineConfig

DEFAULT_SINGLE_ROOM_AREAS_M2 = {
    "LivingRoom": 100.0,
    "Bedroom": 100.0,
}

_ROOM_AREA_KEYS = {
    "LivingRoom": "living_room_area",
    "Bedroom": "bedroom_area",
    "Kitchen": "kitchen_area",
    "DiningRoom": "dining_room_area",
    "Bathroom": "bathroom_area",
}


def _seed_text(seed: int) -> str:
    if seed < 0:
        raise ValueError("Infinigen seeds must be non-negative")
    return f"{seed:x}"


def generate_indoor_environment(
    output_dir: str | Path,
    config: IndoorPipelineConfig,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> Path:
    """Generate exactly one completed Infinigen indoor environment."""

    from infinigen.core import execute_tasks, init
    from infinigen_examples.generate_indoors import compose_indoors

    from .hooks import IndoorPipelineHooks

    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"indoor environment output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    def report_progress(event: str, phase: str, **details: Any) -> None:
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "environment",
                    "event": event,
                    "phase": phase,
                    **details,
                }
            )

    report_progress("start", "configuring environment")
    scene_seed = init.apply_scene_seed(_seed_text(config.seed))
    gin_configs = ["base_indoors.gin", "fast_solve.gin"]
    gin_overrides = [
        "populate_doors.all_closed=True",
        "compose_indoors.lights_off_chance=0.0",
    ]
    if not config.use_stock_doors:
        gin_overrides.extend(
            [
                "RoomConstants.door_params.door_size=('uniform', 2.3, 2.5)",
                "populate_doors.door_chance=1.0",
            ]
        )
    if config.room_type is not None:
        gin_configs.append("singleroom.gin")
        gin_overrides.append(
            f'restrict_solving.restrict_parent_rooms=["{config.room_type}"]'
        )
        room_area_m2 = config.room_area_m2
        if room_area_m2 is None:
            room_area_m2 = DEFAULT_SINGLE_ROOM_AREAS_M2.get(config.room_type)
        if room_area_m2 is not None:
            gin_overrides.append(
                f"home_room_constraints.{_ROOM_AREA_KEYS[config.room_type]}={room_area_m2}"
            )
    init.apply_gin_configs(
        configs=gin_configs,
        overrides=gin_overrides,
        config_folders=[
            "infinigen_examples/configs_indoor",
            "infinigen_examples/configs_nature",
        ],
    )
    report_progress("start", "Infinigen generation")
    execute_tasks.main(
        compose_scene_func=functools.partial(
            compose_indoors,
            generation_hooks=IndoorPipelineHooks(),
            progress_callback=report_progress,
        ),
        populate_scene_func=None,
        input_folder=None,
        output_folder=output,
        task=["coarse"],
        task_uniqname=None,
        scene_seed=scene_seed,
    )
    artifact_names = (
        "scene.blend",
        "MaskTag.json",
        "solve_state.json",
        "scene_layout.json",
    )
    for index, name in enumerate(artifact_names, start=1):
        path = output / name
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Infinigen did not produce {path}")
        report_progress(
            "progress",
            "verifying artifacts",
            completed=index,
            total=len(artifact_names),
            artifact=name,
        )
    report_progress("finish", "verifying artifacts")
    return output


def generate_indoor_layout(
    output_dir: str | Path,
    config: IndoorPipelineConfig,
) -> Path:
    """Generate and serialize one accepted Infinigen room layout only."""

    import bpy
    from infinigen.core import init
    from infinigen.core.util import blender as butil
    from infinigen_examples.generate_indoors import compose_indoors

    from .hooks import IndoorLayoutCaptureHooks

    if config.room_type is None:
        raise ValueError("layout-only generation requires a room type")
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"indoor layout output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    scene_seed = init.apply_scene_seed(_seed_text(config.seed))
    area = 100.0 if config.room_area_m2 is None else config.room_area_m2
    init.apply_gin_configs(
        configs=["base_indoors.gin", "fast_solve.gin", "singleroom.gin"],
        overrides=[
            f'restrict_solving.restrict_parent_rooms=["{config.room_type}"]',
            f"home_room_constraints.{_ROOM_AREA_KEYS[config.room_type]}={area}",
        ],
        config_folders=[
            "infinigen_examples/configs_indoor",
            "infinigen_examples/configs_nature",
        ],
    )
    init.configure_blender()
    butil.clear_scene(targets=[bpy.data.objects])
    context = compose_indoors(
        output,
        scene_seed,
        generation_hooks=IndoorLayoutCaptureHooks(),
        layout_only=True,
    )
    if len(context.solved_room_ids) != 1:
        raise RuntimeError("SingleRoom layout did not select exactly one room")
    layout_path = output / "scene_layout.json"
    if layout_path.is_symlink() or not layout_path.is_file():
        raise FileNotFoundError(f"Infinigen did not produce {layout_path}")
    return layout_path


__all__ = ["generate_indoor_environment", "generate_indoor_layout"]
