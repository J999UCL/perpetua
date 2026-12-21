#!/usr/bin/env python3
"""Stress the production Adam route planner on genuine Infinigen rooms."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOM_PRESETS = (
    "LivingRoom",
    "Bedroom",
    "Kitchen",
    "DiningRoom",
    "Bathroom",
)
LAYOUT_ROOM_TYPES = {
    "LivingRoom": "living-room",
    "Bedroom": "bedroom",
    "Kitchen": "kitchen",
    "DiningRoom": "dining-room",
    "Bathroom": "bathroom",
}
FRAME_COUNTS = (120, 240, 480)
ACTOR_COUNTS = (1, 4, 8, 12)
FPS = 30.0
SCENE_COUNT = 20
SCENARIOS_PER_SCENE = len(FRAME_COUNTS) * len(ACTOR_COUNTS)
REQUIRED_ENVIRONMENT_ARTIFACTS = (
    "scene.blend",
    "MaskTag.json",
    "solve_state.json",
    "scene_layout.json",
    "scene_quality.json",
)


def _script_arguments(argv: Sequence[str] | None = None) -> list[str]:
    values = list(sys.argv[1:] if argv is None else argv)
    return values[values.index("--") + 1 :] if "--" in values else values


def scenario_keys(scene_count: int = SCENE_COUNT) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (scene_index, frames, actors)
        for scene_index in range(1, scene_count + 1)
        for frames in FRAME_COUNTS
        for actors in ACTOR_COUNTS
    )


def shard_scenario_keys(
    shard_index: int,
    shard_count: int,
    *,
    scene_count: int = SCENE_COUNT,
) -> tuple[tuple[int, int, int], ...]:
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("shard index must lie within a positive shard count")
    return tuple(
        key
        for key in scenario_keys(scene_count)
        if (key[0] - 1) % shard_count == shard_index
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(_json_safe(document), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _suite_manifest(
    environment_root: Path,
    *,
    wait_for_generation: bool = False,
) -> dict[str, Any]:
    path = environment_root / "suite_manifest.json"
    while wait_for_generation and not path.is_file():
        time.sleep(1.0)
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise ValueError("unsupported environment suite manifest")
    scenes = document.get("scenes")
    if not isinstance(scenes, list) or len(scenes) != SCENE_COUNT:
        raise ValueError(f"environment suite must contain exactly {SCENE_COUNT} scenes")
    room_types = [scene.get("room_type") for scene in scenes]
    expected = Counter(
        {
            room_type: SCENE_COUNT // len(ROOM_PRESETS)
            for room_type in ROOM_PRESETS
        }
    )
    if Counter(room_types) != expected:
        raise ValueError("environment suite must contain four scenes from every room preset")
    if document.get("room_area_m2") != 100.0:
        raise ValueError("route stress environments must use 100 square metre rooms")
    if document.get("use_stock_doors") is not True:
        raise ValueError("route stress environments must use stock doors")
    return document


def _progress(environment_root: Path) -> dict[str, Any] | None:
    path = environment_root / "progress.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else None


def _wait_for_scene(
    environment_root: Path,
    scene_index: int,
    *,
    wait_for_generation: bool,
) -> dict[str, Any]:
    while True:
        progress = _progress(environment_root)
        if progress is not None:
            states = {
                int(item["scene_index"]): item for item in progress.get("scenes", [])
            }
            state = states.get(scene_index)
            if state is not None and state.get("status") == "completed":
                return state
            if progress.get("status") == "failed":
                raise RuntimeError(
                    f"environment generation failed before scene {scene_index} completed"
                )
            if progress.get("status") == "completed":
                raise RuntimeError(f"scene {scene_index} is absent from completed suite")
        if not wait_for_generation:
            raise RuntimeError(f"scene {scene_index} has not completed generation")
        time.sleep(5.0)


def _validate_environment(
    environment: Path,
    expected_room_type: str,
) -> Any:
    for name in REQUIRED_ENVIRONMENT_ARTIFACTS:
        path = environment / name
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(path)
    from perpetua.pipelines.indoor.layout_contract import (
        load_scene_layout,
    )

    layout = load_scene_layout(environment / "scene_layout.json")
    furnished = set(layout.furnished_room_ids)
    rooms = [room for room in layout.rooms if room.id in furnished]
    if len(rooms) != 1:
        raise ValueError("stress environment must contain one furnished room")
    expected_layout_type = LAYOUT_ROOM_TYPES[expected_room_type]
    if rooms[0].room_type != expected_layout_type:
        raise ValueError(
            f"scene room type {rooms[0].room_type!r} != {expected_layout_type!r}"
        )
    return layout


def _route_settings(path: Path) -> tuple[Any, dict[str, Any]]:
    from perpetua.pipelines.indoor.config import RouteConfig

    document = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(document) != {"route", "adam_route"}:
        raise ValueError("route config must contain only [route] and [adam_route]")
    return RouteConfig(**document["route"]), dict(document["adam_route"])


def _scenario_seed(
    suite_seed: int,
    scene_index: int,
    frames: int,
    actors: int,
) -> int:
    return int(
        np.random.SeedSequence(
            (suite_seed, scene_index, frames, actors)
        ).generate_state(1)[0]
    )


def _selected_plan(route: Any) -> Any:
    from perpetua.pipelines.indoor.route_types import AdamRouteSweep

    if isinstance(route, AdamRouteSweep):
        selected = route.best_plan
        if selected is None:
            raise RuntimeError("Adam route sweep returned no valid route")
        return selected
    return route


def _route_document(plan: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "planner": "adam",
        "trajectories_world": plan.trajectories_world,
        "clearance_metres": plan.clearance_metres,
        "layer": plan.layer,
        "component_area_m2": plan.component_area_m2,
        "start_cells": plan.start_cells,
        "diagnostics": plan.diagnostics,
    }


def _wandb_start(output: Path, shard_index: int, shard_count: int) -> Any | None:
    project = os.environ.get("WANDB_PROJECT")
    if not project:
        return None
    import wandb

    return wandb.init(
        project=project,
        group=output.name,
        job_type="real-infinigen-route-stress",
        name=f"{output.name}-shard-{shard_index:02d}",
        config={
            "shard_index": shard_index,
            "shard_count": shard_count,
            "frames": FRAME_COUNTS,
            "actors": ACTOR_COUNTS,
            "scene_count": SCENE_COUNT,
        },
    )


def run_smoke(arguments: argparse.Namespace) -> int:
    from perpetua.pipelines.indoor.actor.config import (
        ActorPipelineConfig,
    )
    from perpetua.pipelines.indoor.actor.navigation_map import (
        write_adam_navigation_floorplan,
    )
    from perpetua.pipelines.indoor.route_planner import (
        plan_adam_routes,
    )
    from perpetua.pipelines.indoor.route_stage import (
        prepare_indoor_route_context,
    )
    from perpetua.pipelines.indoor.route_types import AdamRouteConfig

    environment = arguments.environment.expanduser().resolve()
    output = arguments.output.expanduser().resolve()
    _validate_environment(environment, arguments.room_type)
    route_config, adam_values = _route_settings(
        arguments.route_config.resolve(strict=True)
    )
    actor_config = ActorPipelineConfig(fps=int(FPS), seed=arguments.seed)
    context = prepare_indoor_route_context(
        environment,
        actor_config,
        route_config=route_config,
        single_room=True,
    )
    scenario_config = {
        **adam_values,
        "actor_count": arguments.actors,
        "total_frames": arguments.frames,
        "seed": arguments.seed,
        "device": arguments.device,
    }
    started = time.perf_counter()
    route = plan_adam_routes(
        context.navigation,
        context.layout,
        AdamRouteConfig(**scenario_config),
        controlled_motion_clearance=route_config.controlled_motion_clearance,
        frames_per_second=FPS,
        planning_room_ids=context.planning_room_ids,
    )
    plan = _selected_plan(route)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "adam_route_plan.json", _route_document(plan))
    _write_json(output / "route_diagnostics.json", plan.diagnostics)
    image = output / "navigation_floorplan.png"
    write_adam_navigation_floorplan(
        context.navigation,
        trajectories_world=plan.trajectories_world,
        layer=plan.layer,
        navigation_radius=route_config.navigation_radius,
        controlled_motion_clearance=route_config.controlled_motion_clearance,
        expressive_motion_clearance=route_config.expressive_motion_clearance,
        diagnostics=plan.diagnostics,
        planning_mask=plan.planning_mask,
        output_path=image,
    )
    result = {
        "status": "passed",
        "room_type": arguments.room_type,
        "frames": arguments.frames,
        "actors": arguments.actors,
        "seed": arguments.seed,
        "seconds": time.perf_counter() - started,
        "visualization": str(image),
    }
    _write_json(output / "result.json", result)
    print(json.dumps(result, indent=2))
    return 0


def run_shard(arguments: argparse.Namespace) -> int:
    from perpetua.pipelines.indoor.actor.config import (
        ActorPipelineConfig,
    )
    from perpetua.pipelines.indoor.actor.navigation_map import (
        write_adam_navigation_floorplan,
    )
    from perpetua.pipelines.indoor.route_planner import (
        plan_adam_routes,
    )
    from perpetua.pipelines.indoor.route_stage import (
        prepare_indoor_route_context,
    )
    from perpetua.pipelines.indoor.route_types import AdamRouteConfig

    environment_root = arguments.environments.expanduser().resolve()
    output = arguments.output.expanduser().resolve()
    manifest = _suite_manifest(
        environment_root,
        wait_for_generation=arguments.wait_for_generation,
    )
    specs = {int(item["scene_index"]): item for item in manifest["scenes"]}
    route_config, adam_values = _route_settings(
        arguments.route_config.resolve(strict=True)
    )
    actor_config = ActorPipelineConfig(fps=int(FPS), seed=arguments.seed)
    keys = shard_scenario_keys(arguments.shard_index, arguments.shard_count)
    scene_indices = tuple(dict.fromkeys(key[0] for key in keys))
    shard_output = output / "shards" / f"shard-{arguments.shard_index:02d}"
    shard_output.mkdir(parents=True, exist_ok=True)
    events_path = shard_output / "scenarios.jsonl"
    wandb_run = _wandb_start(output, arguments.shard_index, arguments.shard_count)
    failures = 0
    completed = 0
    try:
        with events_path.open("a", encoding="utf-8") as events:
            for scene_index in scene_indices:
                scene_spec = specs[scene_index]
                room_type = str(scene_spec["room_type"])
                scene_output = shard_output / f"scene-{scene_index:02d}"
                pending = [
                    (frames, actors)
                    for key_scene, frames, actors in keys
                    if key_scene == scene_index
                    and not (
                        scene_output
                        / f"frames-{frames}-actors-{actors:02d}"
                        / "result.json"
                    ).is_file()
                ]
                if not pending:
                    completed += SCENARIOS_PER_SCENE
                    continue
                completed += SCENARIOS_PER_SCENE - len(pending)
                print(
                    f"shard {arguments.shard_index}/{arguments.shard_count} | "
                    f"waiting for scene {scene_index:02d} {room_type}",
                    flush=True,
                )
                try:
                    state = _wait_for_scene(
                        environment_root,
                        scene_index,
                        wait_for_generation=arguments.wait_for_generation,
                    )
                    environment = environment_root / f"scene_{scene_index:02d}"
                    _validate_environment(environment, room_type)
                    context = prepare_indoor_route_context(
                        environment,
                        actor_config,
                        route_config=route_config,
                        single_room=True,
                    )
                except Exception as error:
                    for frames, actors in pending:
                        scenario_output = (
                            scene_output / f"frames-{frames}-actors-{actors:02d}"
                        )
                        record = {
                            "scene_index": scene_index,
                            "room_type": room_type,
                            "frames": frames,
                            "actors": actors,
                            "status": "environment_failed",
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                        _write_json(scenario_output / "result.json", record)
                        events.write(json.dumps(record, sort_keys=True) + "\n")
                        events.flush()
                        failures += 1
                        completed += 1
                    continue

                for frames, actors in pending:
                    scenario_output = (
                        scene_output / f"frames-{frames}-actors-{actors:02d}"
                    )
                    scenario_output.mkdir(parents=True, exist_ok=True)
                    seed = _scenario_seed(arguments.seed, scene_index, frames, actors)
                    scenario_config = {
                        **adam_values,
                        "actor_count": actors,
                        "total_frames": frames,
                        "seed": seed,
                        "device": arguments.device,
                    }
                    config = AdamRouteConfig(**scenario_config)
                    print(
                        f"scene {scene_index:02d} {room_type} | "
                        f"{frames} frames | {actors} actors | seed {seed}",
                        flush=True,
                    )
                    started = time.perf_counter()
                    try:
                        route = plan_adam_routes(
                            context.navigation,
                            context.layout,
                            config,
                            controlled_motion_clearance=route_config.controlled_motion_clearance,
                            frames_per_second=FPS,
                            planning_room_ids=context.planning_room_ids,
                        )
                        plan = _selected_plan(route)
                        elapsed = time.perf_counter() - started
                        _write_json(
                            scenario_output / "adam_route_plan.json",
                            _route_document(plan),
                        )
                        _write_json(
                            scenario_output / "route_diagnostics.json",
                            plan.diagnostics,
                        )
                        image = None
                        if frames == max(FRAME_COUNTS) and actors == max(ACTOR_COUNTS):
                            image = scenario_output / "navigation_floorplan.png"
                            write_adam_navigation_floorplan(
                                context.navigation,
                                trajectories_world=plan.trajectories_world,
                                layer=plan.layer,
                                navigation_radius=route_config.navigation_radius,
                                controlled_motion_clearance=route_config.controlled_motion_clearance,
                                expressive_motion_clearance=route_config.expressive_motion_clearance,
                                diagnostics=plan.diagnostics,
                                planning_mask=plan.planning_mask,
                                output_path=image,
                            )
                        record = {
                            "scene_index": scene_index,
                            "room_type": room_type,
                            "environment_seed": state["seed"],
                            "route_seed": seed,
                            "frames": frames,
                            "actors": actors,
                            "status": "passed",
                            "seconds": elapsed,
                            "minimum_static_clearance_m": plan.diagnostics[
                                "minimum_static_clearance_m"
                            ],
                            "minimum_actor_separation_m": plan.diagnostics[
                                "minimum_actor_separation_m"
                            ],
                            "maximum_speed_mps": plan.diagnostics["maximum_speed_mps"],
                            "visualization": None if image is None else str(image),
                        }
                    except Exception as error:
                        elapsed = time.perf_counter() - started
                        record = {
                            "scene_index": scene_index,
                            "room_type": room_type,
                            "environment_seed": state["seed"],
                            "route_seed": seed,
                            "frames": frames,
                            "actors": actors,
                            "status": "route_failed",
                            "seconds": elapsed,
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                        failures += 1
                    _write_json(scenario_output / "result.json", record)
                    safe_record = _json_safe(record)
                    events.write(json.dumps(safe_record, sort_keys=True) + "\n")
                    events.flush()
                    completed += 1
                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "scenario/passed": int(record["status"] == "passed"),
                                "scenario/seconds": elapsed,
                                "scenario/frames": frames,
                                "scenario/actors": actors,
                            }
                        )
                del context
    finally:
        if wandb_run is not None:
            wandb_run.summary.update({"completed": completed, "failures": failures})
            wandb_run.finish()
    _write_json(
        shard_output / "summary.json",
        {
            "shard_index": arguments.shard_index,
            "shard_count": arguments.shard_count,
            "completed": completed,
            "failures": failures,
        },
    )
    return 0 if failures == 0 else 1


def summarize(arguments: argparse.Namespace) -> int:
    from perpetua.pipelines.indoor.route_stage import (
        _write_contact_sheet,
    )

    output = arguments.output.expanduser().resolve()
    records = []
    pattern = "shard-*/scene-*/frames-*-actors-*/result.json"
    for path in sorted((output / "shards").glob(pattern)):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    keys = {(item["scene_index"], item["frames"], item["actors"]) for item in records}
    expected = set(scenario_keys())
    if keys != expected or len(records) != len(expected):
        missing = sorted(expected - keys)
        duplicates = len(records) - len(keys)
        raise RuntimeError(
            f"route stress output is incomplete: missing={len(missing)} duplicates={duplicates}"
        )
    records.sort(
        key=lambda item: (item["scene_index"], item["frames"], item["actors"])
    )
    events_path = output / "scenarios.jsonl"
    events_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in records),
        encoding="utf-8",
    )
    images = [
        (Path(item["visualization"]), f"{item['room_type']} {item['scene_index']:02d}")
        for item in records
        if item.get("visualization") and Path(item["visualization"]).is_file()
    ]
    if images:
        _write_contact_sheet(
            images,
            output / "contact_sheet.png",
            columns=5,
            title="Genuine Infinigen routes: 480 frames, 12 actors",
        )
    failures = [item for item in records if item["status"] != "passed"]
    room_types = {
        room_type: {
            "scenarios": sum(item["room_type"] == room_type for item in records),
            "passed": sum(
                item["room_type"] == room_type and item["status"] == "passed"
                for item in records
            ),
        }
        for room_type in ROOM_PRESETS
    }
    summary = {
        "schema_version": 1,
        "passed": not failures,
        "scenario_count": len(records),
        "expected_scenario_count": len(expected),
        "scene_count": SCENE_COUNT,
        "frames": FRAME_COUNTS,
        "actors": ACTOR_COUNTS,
        "room_types": room_types,
        "failure_count": len(failures),
        "contact_sheet": str(output / "contact_sheet.png") if images else None,
    }
    _write_json(output / "summary.json", summary)
    project = os.environ.get("WANDB_PROJECT")
    if project:
        import wandb

        run = wandb.init(
            project=project,
            group=output.name,
            job_type="real-infinigen-route-stress-summary",
            name=f"{output.name}-summary",
            config=summary,
        )
        try:
            artifact = wandb.Artifact(output.name, type="route-stress")
            artifact.add_file(str(output / "summary.json"))
            artifact.add_file(str(events_path))
            run.log_artifact(artifact)
            if images:
                run.log(
                    {
                        "route_stress/contact_sheet": wandb.Image(
                            str(output / "contact_sheet.png")
                        )
                    }
                )
        finally:
            run.finish()
    print(json.dumps(summary, indent=2))
    return 0 if not failures else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--environment", required=True, type=Path)
    smoke.add_argument("--room-type", required=True, choices=ROOM_PRESETS)
    smoke.add_argument("--output", required=True, type=Path)
    smoke.add_argument("--route-config", required=True, type=Path)
    smoke.add_argument("--seed", type=int, default=42)
    smoke.add_argument("--device", default="cuda:0")
    smoke.add_argument("--frames", type=int, default=120)
    smoke.add_argument("--actors", type=int, default=1)
    smoke.set_defaults(function=run_smoke)
    shard = commands.add_parser("run-shard")
    shard.add_argument("--environments", required=True, type=Path)
    shard.add_argument("--output", required=True, type=Path)
    shard.add_argument("--route-config", required=True, type=Path)
    shard.add_argument("--seed", type=int, default=42)
    shard.add_argument("--device", default="cuda:0")
    shard.add_argument("--shard-index", required=True, type=int)
    shard.add_argument("--shard-count", required=True, type=int)
    shard.add_argument("--wait-for-generation", action="store_true")
    shard.set_defaults(function=run_shard)
    aggregate = commands.add_parser("summarize")
    aggregate.add_argument("--output", required=True, type=Path)
    aggregate.set_defaults(function=summarize)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(_script_arguments(argv))
    return int(arguments.function(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
