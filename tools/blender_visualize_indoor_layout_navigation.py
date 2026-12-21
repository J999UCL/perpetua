"""Capture one Infinigen layout and render its polygon navigation preview."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from perpetua.pipelines.indoor.actor.navigation_map import (
    write_adam_navigation_floorplan,
    write_route_seed_navigation_floorplan,
)
from perpetua.pipelines.indoor.config import RouteConfig
from perpetua.pipelines.indoor.environment import (
    generate_indoor_layout,
)
from perpetua.pipelines.indoor.layout_contract import load_scene_layout
from perpetua.pipelines.indoor.layout_navigation_preview import (
    create_layout_navigation_preview,
)
from perpetua.pipelines.indoor.navigation_cache import (
    dump_navigation_cache,
)
from perpetua.pipelines.indoor.route_planner import plan_adam_routes
from perpetua.pipelines.indoor.route_types import (
    AdamRouteConfig,
    AdamRouteSweep,
)
from perpetua.pipelines.indoor.types import IndoorPipelineConfig

ROOM_TYPES = ("LivingRoom", "Bedroom", "Kitchen", "DiningRoom", "Bathroom")
LAYOUT_TYPES = {
    "LivingRoom": "living-room",
    "Bedroom": "bedroom",
    "Kitchen": "kitchen",
    "DiningRoom": "dining-room",
    "Bathroom": "bathroom",
}


def _arguments(argv: Sequence[str] | None = None) -> list[str]:
    values = list(sys.argv[1:] if argv is None else argv)
    return values[values.index("--") + 1 :] if "--" in values else values


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(_json_safe(document), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--output-png", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--room-type", required=True, choices=ROOM_TYPES)
    parser.add_argument("--route-config", required=True, type=Path)
    parser.add_argument("--run-adam", action="store_true")
    parser.add_argument("--adam-output-png", type=Path)
    parser.add_argument("--adam-device", default="cpu")
    arguments = parser.parse_args(_arguments(argv))

    route_document = tomllib.loads(
        arguments.route_config.resolve(strict=True).read_text(encoding="utf-8")
    )
    route_config = RouteConfig(**route_document["route"])
    adam_config = AdamRouteConfig(
        **{
            **route_document["adam_route"],
            "actor_count": 4,
            "total_frames": arguments.frames,
            "seed": arguments.seed,
            "device": arguments.adam_device,
        }
    )

    layout_path = generate_indoor_layout(
        arguments.output_dir,
        IndoorPipelineConfig(
            seed=arguments.seed,
            room_type=arguments.room_type,
            room_area_m2=100.0,
        ),
    )
    layout = load_scene_layout(layout_path)
    if len(layout.furnished_room_ids) != 1:
        raise ValueError("layout preview requires exactly one selected room")
    room_id = layout.furnished_room_ids[0]
    room = layout.room_by_id(room_id)
    expected_type = LAYOUT_TYPES[arguments.room_type]
    if room.room_type != expected_type:
        raise ValueError(
            f"selected room type {room.room_type!r} != {expected_type!r}"
        )

    preview = create_layout_navigation_preview(
        layout,
        room_id,
        seed=arguments.seed,
        navigation_cell_size=route_config.navigation_cell_size,
        navigation_radius=route_config.navigation_radius,
        controlled_motion_clearance=route_config.controlled_motion_clearance,
        actor_count=adam_config.actor_count,
        total_frames=adam_config.total_frames,
        frames_per_second=30.0,
        spline_knots=adam_config.spline_knots,
        seed_speed_metres_per_second=adam_config.seed_speed_metres_per_second,
        minimum_step_scale=adam_config.seed_minimum_step_scale,
        maximum_step_scale=adam_config.seed_maximum_step_scale,
        exploration_bonus=adam_config.seed_exploration_bonus,
    )
    dump_navigation_cache(
        preview.navigation,
        arguments.output_dir / "navigation_cache.npz",
    )
    _write_json(
        arguments.output_dir / "navigation_obstacles.json",
        {
            "room_id": room_id,
            "obstacles": [
                {
                    "id": obstacle.id,
                    "exterior": obstacle.footprint.exterior,
                }
                for obstacle in preview.obstacles
            ],
        },
    )
    _write_json(
        arguments.output_dir / "route_seed_diagnostics.json",
        {
            "room_type": arguments.room_type,
            "room_id": room_id,
            "seed": arguments.seed,
            "total_frames": adam_config.total_frames,
            "start_cells": preview.start_cells,
            "sampling": preview.diagnostics,
        },
    )
    write_route_seed_navigation_floorplan(
        preview.navigation,
        trajectories_xy=preview.trajectories_xy,
        controls_xy=preview.controls_xy,
        layer=preview.domain.layer,
        room_polygon=room.polygon.geometry,
        obstacle_polygons=tuple(
            obstacle.footprint.geometry for obstacle in preview.obstacles
        ),
        controlled_motion_clearance=route_config.controlled_motion_clearance,
        expressive_motion_clearance=route_config.expressive_motion_clearance,
        planning_mask=preview.domain.region,
        title=(
            f"{arguments.room_type} | seed {arguments.seed} | "
            f"{adam_config.total_frames} frames | 4 route seeds | "
            f"cell {route_config.navigation_cell_size:.2f} m | "
            f"clearance {route_config.controlled_motion_clearance:.2f}/"
            f"{route_config.expressive_motion_clearance:.2f} m"
        ),
        output_path=arguments.output_png,
    )
    if arguments.run_adam:
        result = plan_adam_routes(
            preview.navigation,
            layout,
            adam_config,
            controlled_motion_clearance=route_config.controlled_motion_clearance,
            frames_per_second=30.0,
            planning_room_ids=(room_id,),
        )
        if isinstance(result, AdamRouteSweep):
            plan = result.best_plan
            if plan is None:
                raise RuntimeError("Adam route sweep returned no valid route")
            _write_json(arguments.output_dir / "adam_route_sweep.json", result.to_document())
        else:
            plan = result
        _write_json(arguments.output_dir / "adam_route_plan.json", plan.to_document())
        _write_json(
            arguments.output_dir / "adam_route_diagnostics.json", plan.diagnostics
        )
        adam_output = arguments.adam_output_png or arguments.output_png.with_name(
            f"{arguments.output_png.stem}_adam.png"
        )
        write_adam_navigation_floorplan(
            preview.navigation,
            trajectories_world=plan.trajectories_world,
            layer=plan.layer,
            navigation_radius=route_config.navigation_radius,
            controlled_motion_clearance=route_config.controlled_motion_clearance,
            expressive_motion_clearance=route_config.expressive_motion_clearance,
            diagnostics=plan.diagnostics,
            planning_mask=plan.planning_mask,
            output_path=adam_output,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
