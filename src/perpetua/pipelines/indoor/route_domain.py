"""Shared construction of the legal indoor route-seeding domain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from shapely.geometry import Point

from perpetua.pipelines.indoor.actor.navigation_sampling import (
    NavigationBuild,
)
from perpetua.pipelines.indoor.layout_contract import SceneLayout
from perpetua.pipelines.indoor.sdf_barrier import (
    audit_rounding_margin,
    signed_region_field,
)

__all__ = ["RouteSeedDomain", "prepare_route_seed_domain"]


@dataclass(frozen=True)
class RouteSeedDomain:
    layer: int
    region: np.ndarray
    safe_mask: np.ndarray
    signed_region: np.ndarray
    clearance: np.ndarray
    height: np.ndarray
    origin: np.ndarray
    cell_size: float
    domain_margin_m: float
    room_ids: tuple[str, ...]


def _largest_connected_region(mask: np.ndarray) -> np.ndarray:
    labels, count = label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if count < 1:
        raise ValueError("Adam planning domain contains no connected cells")
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    selected = int(np.argmax(sizes[1:])) + 1
    return labels == selected


def _room_mask(
    layout: SceneLayout,
    *,
    shape: tuple[int, int],
    origin: np.ndarray,
    cell_size: float,
    room_ids: tuple[str, ...] | None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    selected = (
        tuple(room.id for room in layout.rooms) if room_ids is None else tuple(room_ids)
    )
    if not selected:
        raise ValueError("Adam planning requires at least one layout room")
    polygons = [layout.room_polygon(room_id) for room_id in selected]
    mask = np.zeros(shape, dtype=bool)
    for row in range(shape[0]):
        for column in range(shape[1]):
            point = Point(
                float(origin[0] + column * cell_size),
                float(origin[1] + row * cell_size),
            )
            mask[row, column] = any(polygon.covers(point) for polygon in polygons)
    return mask, selected


def prepare_route_seed_domain(
    navigation: NavigationBuild,
    layout: SceneLayout,
    *,
    controlled_motion_clearance: float,
    room_ids: tuple[str, ...] | None = None,
) -> RouteSeedDomain:
    """Return the exact domain used by both route previews and Adam."""

    grid = navigation.grid
    cell_size = float(grid.config.cell_size)
    origin = np.asarray(grid.config.origin, dtype=np.float32)
    room_mask, selected = _room_mask(
        layout,
        shape=grid.walkable.shape[1:],
        origin=origin,
        cell_size=cell_size,
        room_ids=room_ids,
    )
    best: tuple[int, np.ndarray] | None = None
    for layer_index in range(grid.num_layers):
        candidate = (
            grid.walkable[layer_index]
            & room_mask
            & (grid.clearance[layer_index] >= controlled_motion_clearance)
        )
        if not np.any(candidate):
            continue
        region = _largest_connected_region(candidate)
        if best is None or int(region.sum()) > int(best[1].sum()):
            best = (layer_index, region)
    if best is None:
        raise ValueError("Adam planning domain contains no connected cells")
    layer, region = best
    clearance = np.asarray(grid.clearance[layer], dtype=np.float32)
    height = np.asarray(grid.heights[layer], dtype=np.float32)
    signed_region = signed_region_field(region, cell_size)
    domain_margin_m = audit_rounding_margin(cell_size)
    return RouteSeedDomain(
        layer=layer,
        region=region,
        safe_mask=signed_region >= domain_margin_m,
        signed_region=signed_region,
        clearance=clearance,
        height=height,
        origin=origin,
        cell_size=cell_size,
        domain_margin_m=domain_margin_m,
        room_ids=selected,
    )
