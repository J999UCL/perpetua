"""Exact polygon navigation for layout-only Infinigen rooms."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from perpetua.pipelines.indoor.actor.navigation_grid import (
    NavigationConfig,
    NavigationSamples,
    build_navigation_grid,
)
from perpetua.pipelines.indoor.actor.navigation_sampling import (
    NavigationBuild,
    SamplingBounds,
)
from perpetua.pipelines.indoor.layout_contract import (
    LayoutObstacle,
    LayoutPolygon,
    LayoutRoom,
    SceneLayout,
)

__all__ = ["build_polygon_navigation", "rectangle_navigation_obstacles"]


def _layout_polygon(geometry) -> LayoutPolygon:
    return LayoutPolygon(
        exterior=tuple((float(x), float(y)) for x, y in geometry.exterior.coords),
        holes=tuple(
            tuple((float(x), float(y)) for x, y in ring.coords)
            for ring in geometry.interiors
        ),
    )


def _room_polygon(room: LayoutRoom):
    polygon = room.polygon.geometry
    if not polygon.is_valid or polygon.is_empty:
        raise ValueError(f"selected Infinigen room {room.id!r} is not a valid polygon")
    return polygon


def rectangle_navigation_obstacles(room: LayoutRoom) -> tuple[LayoutObstacle, ...]:
    """Place one central and two boundary fixtures inside an exact room polygon."""

    polygon = _room_polygon(room)
    min_x, min_y, max_x, max_y = polygon.bounds

    def obstacle(obstacle_id: str, geometry) -> LayoutObstacle:
        return LayoutObstacle(
            id=obstacle_id,
            object_name=obstacle_id,
            room_id=room.id,
            tags=("navigation-fixture",),
            footprint=_layout_polygon(geometry),
            bounds_min=(geometry.bounds[0], geometry.bounds[1], room.floor_z),
            bounds_max=(geometry.bounds[2], geometry.bounds[3], room.ceiling_z),
        )

    def centres(size_x: float, size_y: float):
        xs = np.arange(min_x + size_x / 2.0, max_x - size_x / 2.0 + 1e-9, 0.25)
        ys = np.arange(min_y + size_y / 2.0, max_y - size_y / 2.0 + 1e-9, 0.25)
        for y in ys:
            for x in xs:
                geometry = box(
                    x - size_x / 2.0,
                    y - size_y / 2.0,
                    x + size_x / 2.0,
                    y + size_y / 2.0,
                )
                if polygon.covers(geometry):
                    yield geometry

    central_candidates = tuple(centres(1.5, 1.5))
    if not central_candidates:
        raise ValueError("selected room cannot contain the central navigation obstacle")
    centroid = polygon.centroid
    central = min(
        central_candidates,
        key=lambda geometry: (
            geometry.centroid.distance(centroid),
            geometry.bounds,
        ),
    )

    def edge_candidates(occupied: tuple) -> tuple:
        candidates = []
        coordinates = tuple(np.asarray(point, dtype=float) for point in polygon.exterior.coords)
        for first, second in zip(coordinates, coordinates[1:]):
            edge = second - first
            length = float(np.linalg.norm(edge))
            if length < 2.0:
                continue
            tangent = edge / length
            normal = np.array((-tangent[1], tangent[0]))
            for offset in np.arange(1.0, length - 1.0 + 1e-9, 0.25):
                boundary = first + offset * tangent
                for direction in (-1.0, 1.0):
                    inward = direction * normal
                    geometry = Polygon(
                        (
                            boundary - tangent,
                            boundary + tangent,
                            boundary + tangent + 0.8 * inward,
                            boundary - tangent + 0.8 * inward,
                        )
                    )
                    if polygon.covers(geometry) and not any(
                        geometry.intersection(item).area > 0.0 for item in occupied
                    ):
                        candidates.append(geometry)
        return tuple(candidates)

    first_edge_candidates = edge_candidates((central,))
    if not first_edge_candidates:
        raise ValueError("selected room cannot contain the first edge obstacle")
    first_edge = max(
        first_edge_candidates,
        key=lambda geometry: (
            geometry.centroid.distance(central.centroid),
            -geometry.bounds[1],
            -geometry.bounds[0],
        ),
    )
    second_edge_candidates = edge_candidates((central, first_edge))
    if not second_edge_candidates:
        raise ValueError("selected room cannot contain the second edge obstacle")
    second_edge = max(
        second_edge_candidates,
        key=lambda geometry: (
            min(
                geometry.centroid.distance(central.centroid),
                geometry.centroid.distance(first_edge.centroid),
            ),
            -geometry.bounds[1],
            -geometry.bounds[0],
        ),
    )
    return (
        obstacle("navigation-obstacle-centre", central),
        obstacle("navigation-obstacle-edge-1", first_edge),
        obstacle("navigation-obstacle-edge-2", second_edge),
    )


def build_polygon_navigation(
    layout: SceneLayout,
    room_id: str,
    obstacles: tuple[LayoutObstacle, ...],
    config: NavigationConfig,
) -> NavigationBuild:
    """Build the production navigation contract from exact 2-D polygons."""

    room = layout.room_by_id(room_id)
    polygon = _room_polygon(room)
    if any(obstacle.room_id != room_id for obstacle in obstacles):
        raise ValueError("every navigation obstacle must belong to the selected room")
    obstacle_geometry = unary_union(
        [obstacle.footprint.geometry for obstacle in obstacles]
    )
    free_region = polygon.difference(obstacle_geometry)
    if free_region.is_empty:
        raise ValueError("navigation obstacles eliminate the selected room")

    min_x, min_y, max_x, max_y = polygon.bounds
    cell_size = float(config.cell_size)
    columns = int(np.floor((max_x - min_x) / cell_size + 1e-12)) + 1
    rows = int(np.floor((max_y - min_y) / cell_size + 1e-12)) + 1
    xs = min_x + np.arange(columns, dtype=float) * cell_size
    ys = min_y + np.arange(rows, dtype=float) * cell_size

    inside = np.zeros((rows, columns), dtype=bool)
    blocked = np.zeros_like(inside)
    clearance = np.zeros((rows, columns), dtype=float)
    obstacle_polygons = tuple(
        obstacle.footprint.geometry for obstacle in obstacles
    )
    boundary = free_region.boundary
    for row, y in enumerate(ys):
        for column, x in enumerate(xs):
            point = Point(float(x), float(y))
            inside[row, column] = polygon.covers(point)
            blocked[row, column] = inside[row, column] and any(
                obstacle.covers(point) for obstacle in obstacle_polygons
            )
            if inside[row, column] and not blocked[row, column]:
                clearance[row, column] = float(point.distance(boundary))

    heights = np.where(inside, room.floor_z, np.nan)
    normals = np.zeros((rows, columns, 3), dtype=float)
    normals[..., 2] = 1.0
    headroom = np.full((rows, columns), room.ceiling_z - room.floor_z, dtype=float)
    samples = NavigationSamples(
        heights=heights,
        normals=normals,
        headroom=headroom,
        blocked=blocked,
    )
    navigation_config = replace(config, origin=(float(min_x), float(min_y)))
    grid = build_navigation_grid(
        samples,
        clearance=clearance,
        config=navigation_config,
    )
    return NavigationBuild(
        bounds=SamplingBounds(
            minimum=np.array((min_x, min_y, room.floor_z), dtype=float),
            maximum=np.array((max_x, max_y, room.ceiling_z), dtype=float),
        ),
        samples=samples,
        grid=grid,
    )
