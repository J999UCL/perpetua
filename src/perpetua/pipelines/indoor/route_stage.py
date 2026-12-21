"""Plan and persist an indoor actor route before Kimodo generation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from perpetua.pipelines.indoor.actor.blender_assembly import (
    _open_source_scene,
)
from perpetua.pipelines.indoor.actor.config import (
    ActorPipelineConfig,
)
from perpetua.pipelines.indoor.actor.navigation_map import (
    write_adam_navigation_floorplan,
)
from perpetua.pipelines.indoor.actor.navigation_sampling import (
    NavigationBuild,
)
from perpetua.pipelines.indoor.actor.runtime_io import _json_dump
from perpetua.pipelines.indoor.actor.scene import (
    adapt_blender_scene,
    load_solve_state_rug_object_names,
    load_tag_mapping,
)
from perpetua.pipelines.indoor.config import RouteConfig
from perpetua.pipelines.indoor.layout_contract import (
    SceneLayout,
    load_scene_layout,
)
from perpetua.pipelines.indoor.navigation_cache import (
    dump_navigation_cache,
)
from perpetua.pipelines.indoor.route_navigation import (
    build_indoor_navigation,
)

from .route_planner import plan_adam_routes
from .route_types import (
    AdamRouteConfig,
    AdamRoutePlan,
    AdamRouteSweep,
    trial_directory,
)

__all__ = [
    "IndoorRouteContext",
    "prepare_indoor_route",
    "prepare_indoor_route_context",
]


@dataclass(frozen=True)
class IndoorRouteContext:
    navigation: NavigationBuild
    layout: SceneLayout
    planning_room_ids: tuple[str, ...] | None


def _write_contact_sheet(
    cells: Sequence[tuple[Path, str]],
    destination: Path,
    *,
    columns: int,
    title: str,
) -> Path:
    """Tile the sweep's floorplans so the whole parameter grid reads at a glance."""

    from PIL import Image, ImageDraw

    cell_width, cell_height, caption = 520, 560, 22
    rows = (len(cells) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height + 36), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 12), title, fill="black")
    for index, (path, label) in enumerate(cells):
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_width - 12, cell_height - caption - 12))
        left = (index % columns) * cell_width
        top = 36 + (index // columns) * cell_height
        sheet.paste(image, (left + (cell_width - image.width) // 2, top))
        draw.text((left + 8, top + cell_height - caption), label, fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)
    return destination

def prepare_indoor_route_context(
    input_scene_dir: str | Path,
    config: ActorPipelineConfig,
    *,
    route_config: RouteConfig,
    single_room: bool,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> IndoorRouteContext:
    """Open one generated environment and build the production navigation domain."""

    input_dir = Path(input_scene_dir).expanduser().resolve()
    scene_path = input_dir / config.scene_filename
    tags_path = input_dir / config.semantic_metadata_filename
    solve_state_path = input_dir / config.solve_state_filename
    layout_path = input_dir / config.scene_layout_filename
    for path in (scene_path, tags_path, solve_state_path, layout_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    def report(completed: int, phase: str) -> None:
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "route",
                    "phase": phase,
                    "completed": completed,
                    "total": 4,
                }
            )

    report(0, "loading scene")
    _open_source_scene(scene_path, config)
    report(1, "adapting scene geometry")
    adapter = adapt_blender_scene(
        tag_mapping=load_tag_mapping(tags_path),
        dynamic_objects=(),
        ignored_static_object_names=load_solve_state_rug_object_names(
            solve_state_path
        ),
    )
    layout = load_scene_layout(layout_path)
    planning_room_ids = layout.furnished_room_ids if single_room else None
    if single_room and len(planning_room_ids) != 1:
        raise ValueError("single-room Adam routing requires exactly one furnished room")
    report(2, "building navigation and route")
    adapter.enable_navigation_cache()
    try:
        navigation = build_indoor_navigation(adapter, layout, route_config)
    finally:
        adapter.disable_navigation_cache()
    return IndoorRouteContext(
        navigation=navigation,
        layout=layout,
        planning_room_ids=planning_room_ids,
    )


def prepare_indoor_route(
    input_scene_dir: str | Path,
    output_dir: str | Path,
    config: ActorPipelineConfig,
    *,
    route_config: RouteConfig,
    adam_route: AdamRouteConfig,
    single_room: bool,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> AdamRoutePlan:
    """Plan the route that the actor stage must later consume."""

    output = Path(output_dir).expanduser().resolve()

    def report(completed: int, phase: str) -> None:
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "route",
                    "phase": phase,
                    "completed": completed,
                    "total": 4,
                }
            )

    context = prepare_indoor_route_context(
        input_scene_dir,
        config,
        route_config=route_config,
        single_room=single_room,
        progress_callback=progress_callback,
    )
    navigation = context.navigation
    route = plan_adam_routes(
        navigation,
        context.layout,
        adam_route,
        controlled_motion_clearance=route_config.controlled_motion_clearance,
        frames_per_second=float(config.fps),
        progress_callback=progress_callback,
        planning_room_ids=context.planning_room_ids,
    )

    report(3, "writing route artifacts")
    output.mkdir(parents=True, exist_ok=True)
    # The grid can only be built where Blender can open the scene. Persist the slice the
    # planner reads so objective work can run anywhere, against a real room.
    dump_navigation_cache(navigation, output / "navigation_cache.npz")
    if isinstance(route, AdamRouteSweep):
        _json_dump(output / "optimizer_sweep.json", route.to_document())
        sweep_output = output / "optimizer_sweep"
        sheet_cells: list[tuple[Path, str]] = []
        for trial in route.trials:
            diagnostics = trial.diagnostics
            trial_output = output / trial_directory(diagnostics)
            trial_output.mkdir(parents=True, exist_ok=True)
            _json_dump(trial_output / "adam_route_plan.json", trial.to_document())
            _json_dump(trial_output / "route_diagnostics.json", dict(diagnostics))
            if route_config.write_visualization:
                write_adam_navigation_floorplan(
                    navigation,
                    trajectories_world=trial.trajectories_world,
                    layer=trial.layer,
                    navigation_radius=route_config.navigation_radius,
                    controlled_motion_clearance=route_config.controlled_motion_clearance,
                    expressive_motion_clearance=route_config.expressive_motion_clearance,
                    diagnostics=diagnostics,
                    planning_mask=trial.planning_mask,
                    output_path=trial_output / "navigation_floorplan.png",
                )
                sheet_cells.append(
                    (
                        trial_output / "navigation_floorplan.png",
                        f"seed {diagnostics['seed_index']:02d}"
                        f"  blur {diagnostics['blur_seconds']:g}s"
                        f"  {'VALID' if diagnostics['valid'] else 'invalid'}"
                        f"  pair {diagnostics['minimum_actor_separation_m']:.2f}"
                        f"  along {diagnostics['maximum_along_acceleration_mps2']:.1f}"
                        f"  lat {diagnostics['maximum_lateral_acceleration_mps2']:.1f}",
                    )
                )
        if sheet_cells:
            _write_contact_sheet(
                sheet_cells,
                sweep_output / "contact_sheet.png",
                columns=len(set(route.blur_seconds)),
                title=(
                    "Adam route sweep - rows: seeds, columns: blur seconds"
                ),
            )
        best = route.best_plan
        if best is None:
            raise RuntimeError(
                "Adam optimizer sweep produced no route passing the exact audit; "
                "all trial artifacts were written to optimizer_sweep"
            )
        route = best
    assert isinstance(route, AdamRoutePlan)
    _json_dump(output / "adam_route_plan.json", route.to_document())
    _json_dump(output / "route_diagnostics.json", dict(route.diagnostics))
    if route_config.write_visualization:
        write_adam_navigation_floorplan(
            navigation,
            trajectories_world=route.trajectories_world,
            layer=route.layer,
            navigation_radius=route_config.navigation_radius,
            controlled_motion_clearance=route_config.controlled_motion_clearance,
            expressive_motion_clearance=route_config.expressive_motion_clearance,
            diagnostics=route.diagnostics,
            planning_mask=route.planning_mask,
            output_path=output / "navigation_floorplan.png",
        )
    report(4, "route complete")
    return route
