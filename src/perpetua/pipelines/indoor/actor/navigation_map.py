"""Top-down visualization for Adam-planned indoor actor routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patches import Polygon as PolygonPatch

from .navigation_sampling import NavigationBuild

__all__ = [
    "write_adam_navigation_floorplan",
    "write_route_seed_navigation_floorplan",
]

_CLEARANCE_CLASSES = ("blocked", "controlled", "expressive")
_CLEARANCE_COLORS = {
    "blocked": "#d92332",
    "controlled": "#168aad",
    "expressive": "#45b649",
}


def _image_extent(build: NavigationBuild) -> tuple[float, float, float, float]:
    cell = float(build.grid.config.cell_size)
    origin_x, origin_y = build.grid.config.origin
    rows, columns = build.grid.shape[1:]
    return (
        origin_x - 0.5 * cell,
        origin_x + (columns - 0.5) * cell,
        origin_y - 0.5 * cell,
        origin_y + (rows - 0.5) * cell,
    )


def _clearance_overlay(
    build: NavigationBuild,
    layer: int,
    controlled: float,
    expressive: float,
    planning_mask: np.ndarray | None,
) -> np.ndarray:
    clearance = build.grid.clearance[layer]
    finite = np.isfinite(build.grid.heights[layer])
    valid = finite & (clearance >= controlled)
    if planning_mask is not None:
        if planning_mask.shape != clearance.shape:
            raise ValueError("planning_mask must match the navigation layer shape")
        valid &= planning_mask
    classes = np.full(clearance.shape, -1, dtype=np.int8)
    classes[finite & ~valid] = 0
    classes[valid & (clearance < expressive)] = 1
    classes[valid & (clearance >= expressive)] = 2
    overlay = np.zeros((*clearance.shape, 4), dtype=np.float32)
    for index, color in enumerate(
        ((0.85, 0.12, 0.12, 0.62), (0.09, 0.54, 0.68, 0.38), (0.27, 0.71, 0.29, 0.32))
    ):
        overlay[classes == index] = color
    return overlay


def write_adam_navigation_floorplan(
    build: NavigationBuild,
    *,
    trajectories_world: Any,
    layer: int,
    navigation_radius: float,
    controlled_motion_clearance: float,
    expressive_motion_clearance: float,
    diagnostics: Mapping[str, Any],
    planning_mask: np.ndarray | None = None,
    output_path: str | Path,
) -> Path:
    """Write one clearance floorplan with every Adam-planned actor track."""

    del navigation_radius
    tracks = np.asarray(trajectories_world, dtype=float)
    if tracks.ndim != 3 or tracks.shape[0] < 1 or tracks.shape[2] != 3:
        raise ValueError("trajectories_world must have shape (actors, frames, 3)")
    grid = build.grid
    if not 0 <= layer < grid.num_layers:
        raise ValueError("Adam route layer lies outside the navigation grid")
    figure, axis = plt.subplots(figsize=(12, 10))
    image = axis.imshow(
        np.ma.masked_invalid(grid.heights[layer]),
        origin="lower",
        extent=_image_extent(build),
        cmap="terrain",
        interpolation="nearest",
    )
    axis.imshow(
        _clearance_overlay(
            build,
            layer,
            controlled_motion_clearance,
            expressive_motion_clearance,
            planning_mask,
        ),
        origin="lower",
        extent=_image_extent(build),
        interpolation="nearest",
    )
    colors = plt.get_cmap("tab20")(np.linspace(0.0, 1.0, tracks.shape[0]))
    legend: list[Any] = [
        Patch(facecolor=_CLEARANCE_COLORS[name], label=f"{name.title()} clearance")
        for name in _CLEARANCE_CLASSES
    ]
    for index, (track, color) in enumerate(zip(tracks, colors), start=1):
        axis.plot(track[:, 0], track[:, 1], color=color, linewidth=1.25, zorder=5)
        axis.scatter(
            track[0, 0],
            track[0, 1],
            s=30,
            color=color,
            edgecolor="black",
            linewidth=0.35,
            zorder=6,
        )
        axis.scatter(
            track[-1, 0],
            track[-1, 1],
            s=36,
            marker="X",
            color=color,
            edgecolor="black",
            linewidth=0.35,
            zorder=6,
        )
        legend.append(Line2D((0,), (0,), color=color, label=f"Actor {index:02d}"))
    controls_value = diagnostics.get("sampling", {}).get("spline_controls")
    if controls_value is not None:
        controls = np.asarray(controls_value, dtype=float)
        if (
            controls.ndim == 3
            and controls.shape[0] == tracks.shape[0]
            and controls.shape[2] == 2
        ):
            for actor_controls, color in zip(controls, colors, strict=True):
                axis.plot(
                    actor_controls[:, 0],
                    actor_controls[:, 1],
                    color=color,
                    linestyle=":",
                    linewidth=0.8,
                    alpha=0.8,
                    zorder=6,
                )
                axis.scatter(
                    actor_controls[:, 0],
                    actor_controls[:, 1],
                    s=12,
                    color=color,
                    edgecolor="black",
                    linewidth=0.2,
                    zorder=7,
                )
    axis.set_title(
        f"Adam multi-route | layer {layer} | {tracks.shape[0]} actors | "
        f"min static {diagnostics['minimum_static_clearance_m']:.2f} m | "
        f"min pair {diagnostics['minimum_actor_separation_m']:.2f} m | "
        f"rooms {','.join(diagnostics.get('planning_room_ids', []))}"
    )
    axis.set(xlabel="World X (m)", ylabel="World Y (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(color="white", linewidth=0.35, alpha=0.25)
    figure.colorbar(
        image, ax=axis, fraction=0.046, pad=0.04, label="Support height (m)"
    )
    axis.legend(
        handles=legend, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8
    )
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def write_route_seed_navigation_floorplan(
    build: NavigationBuild,
    *,
    trajectories_xy: Any,
    controls_xy: Any,
    layer: int,
    room_polygon: Any,
    obstacle_polygons: Any,
    controlled_motion_clearance: float,
    expressive_motion_clearance: float,
    planning_mask: np.ndarray,
    title: str,
    output_path: str | Path,
) -> Path:
    """Write one exact-polygon navigation grid with its connected route seeds."""

    tracks = np.asarray(trajectories_xy, dtype=float)
    controls = np.asarray(controls_xy, dtype=float)
    if tracks.ndim != 3 or tracks.shape[0] < 1 or tracks.shape[2] != 2:
        raise ValueError("trajectories_xy must have shape (actors, frames, 2)")
    if controls.ndim != 3 or controls.shape[0] != tracks.shape[0] or controls.shape[2] != 2:
        raise ValueError("controls_xy must have shape (actors, controls, 2)")
    grid = build.grid
    if not 0 <= layer < grid.num_layers:
        raise ValueError("route seed layer lies outside the navigation grid")

    figure, axis = plt.subplots(figsize=(12, 10))
    axis.imshow(
        np.ma.masked_invalid(grid.heights[layer]),
        origin="lower",
        extent=_image_extent(build),
        cmap="Greys",
        interpolation="nearest",
        alpha=0.35,
    )
    axis.imshow(
        _clearance_overlay(
            build,
            layer,
            controlled_motion_clearance,
            expressive_motion_clearance,
            planning_mask,
        ),
        origin="lower",
        extent=_image_extent(build),
        interpolation="nearest",
    )
    room_xy = np.asarray(room_polygon.exterior.coords, dtype=float)
    axis.plot(room_xy[:, 0], room_xy[:, 1], color="black", linewidth=2.0, zorder=8)
    for obstacle in obstacle_polygons:
        xy = np.asarray(obstacle.exterior.coords, dtype=float)
        axis.add_patch(
            PolygonPatch(
                xy,
                closed=True,
                facecolor="#292929",
                edgecolor="black",
                linewidth=1.0,
                zorder=4,
            )
        )

    colors = plt.get_cmap("tab10")(np.linspace(0.0, 1.0, tracks.shape[0]))
    legend: list[Any] = [
        Patch(facecolor=_CLEARANCE_COLORS[name], label=f"{name.title()} clearance")
        for name in _CLEARANCE_CLASSES
    ]
    legend.append(Patch(facecolor="#292929", label="Navigation obstacle"))
    legend.extend(
        (
            Line2D(
                (0,),
                (0,),
                color="black",
                linewidth=2.6,
                label="Cubic Bezier route",
            ),
            Line2D(
                (0,),
                (0,),
                color="black",
                linestyle="--",
                linewidth=1.0,
                alpha=0.45,
                label="Random-walk chords",
            ),
        )
    )
    for index, (track, actor_controls, color) in enumerate(
        zip(tracks, controls, colors, strict=True), start=1
    ):
        axis.plot(
            actor_controls[:, 0],
            actor_controls[:, 1],
            color=color,
            linestyle="--",
            linewidth=1.0,
            alpha=0.45,
            zorder=5,
        )
        axis.scatter(
            actor_controls[:, 0],
            actor_controls[:, 1],
            s=12,
            facecolor="white",
            edgecolor=color,
            linewidth=0.8,
            alpha=0.75,
            zorder=6,
        )
        axis.plot(
            track[:, 0],
            track[:, 1],
            color=color,
            linewidth=2.6,
            solid_capstyle="round",
            zorder=7,
        )
        axis.scatter(
            track[0, 0],
            track[0, 1],
            s=34,
            color=color,
            edgecolor="black",
            linewidth=0.4,
            zorder=8,
        )
        axis.scatter(
            track[-1, 0],
            track[-1, 1],
            s=40,
            marker="X",
            color=color,
            edgecolor="black",
            linewidth=0.4,
            zorder=8,
        )
        legend.append(Line2D((0,), (0,), color=color, label=f"Actor {index:02d}"))

    axis.set_title(title)
    axis.set(xlabel="World X (m)", ylabel="World Y (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(color="white", linewidth=0.35, alpha=0.25)
    axis.legend(
        handles=legend, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8
    )
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output
