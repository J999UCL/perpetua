"""Final indoor cleanup and layout metadata hook."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import networkx as nx
from infinigen_examples.generation_hooks import (
    IndoorGenerationContext,
    IndoorGenerationHooks,
    IndoorRoomLayoutContext,
)
from shapely import unary_union
from shapely.geometry import Polygon, box
from shapely.prepared import prep

from .layout_manifest import (
    build_indoor_layout_manifest,
    write_indoor_layout_manifest,
)

logger = logging.getLogger(__name__)

_SUPPORT_GAP_METRES = 0.001
_INDOOR_LIGHT_ENERGY_MULTIPLIER = 1.5


@dataclass(frozen=True)
class _SupportHit:
    point: Any
    normal: Any


def _world_bounds(obj: Any) -> tuple[Any, ...]:
    from mathutils import Vector

    return tuple(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)


def _support_bvh(objects: tuple[Any, ...]) -> tuple[Any, float, float]:
    import bpy
    from mathutils.bvhtree import BVHTree

    depsgraph = bpy.context.evaluated_depsgraph_get()
    vertices = []
    polygons = []
    minimum_z = math.inf
    maximum_z = -math.inf
    for obj in objects:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
        if mesh is None:
            continue
        try:
            offset = len(vertices)
            world_vertices = tuple(
                evaluated.matrix_world @ vertex.co for vertex in mesh.vertices
            )
            vertices.extend(world_vertices)
            polygons.extend(
                tuple(offset + index for index in polygon.vertices)
                for polygon in mesh.polygons
            )
            for vertex in world_vertices:
                minimum_z = min(minimum_z, float(vertex.z))
                maximum_z = max(maximum_z, float(vertex.z))
        finally:
            evaluated.to_mesh_clear()
    if not vertices or not polygons:
        raise RuntimeError("indoor support geometry is empty")
    return BVHTree.FromPolygons(vertices, polygons, all_triangles=False), minimum_z, maximum_z


def _support_hit(bvh: Any, center: Any, *, minimum_z: float, maximum_z: float, ceiling: bool) -> _SupportHit:
    from mathutils import Vector

    direction = Vector((0.0, 0.0, 1.0 if ceiling else -1.0))
    origin_z = minimum_z - 1.0 if ceiling else maximum_z + 1.0
    location, normal, _face_index, _distance = bvh.ray_cast(
        Vector((center.x, center.y, origin_z)),
        direction,
        maximum_z - minimum_z + 2.0,
    )
    if location is None or normal is None:
        target = "ceiling" if ceiling else "floor"
        raise RuntimeError(f"could not find {target} support")
    normal = normal.normalized()
    if ceiling:
        if normal.z > 0.0:
            normal.negate()
    elif normal.z < 0.0:
        normal.negate()
    return _SupportHit(location, normal)


def _align_local_z(obj: Any, normal: Any) -> None:
    from mathutils import Matrix, Vector

    heading = obj.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))
    heading -= normal * heading.dot(normal)
    if heading.length_squared < 1e-12:
        heading = obj.matrix_world.to_3x3() @ Vector((0.0, 1.0, 0.0))
        heading -= normal * heading.dot(normal)
    heading.normalize()
    side = normal.cross(heading).normalized()
    rotation = Matrix((heading, side, normal)).transposed()
    matrix = obj.matrix_world.copy()
    matrix.translation = (0.0, 0.0, 0.0)
    scale = matrix.to_scale()
    obj.matrix_world = (
        Matrix.Translation(obj.matrix_world.translation)
        @ rotation.to_4x4()
        @ Matrix.Diagonal((*scale, 1.0))
    )


def _snap_to_support(obj: Any, hit: _SupportHit, *, ceiling: bool) -> None:
    axis = -hit.normal if ceiling else hit.normal
    bounds = _world_bounds(obj)
    current = (
        max(point.dot(axis) for point in bounds)
        if ceiling
        else min(point.dot(axis) for point in bounds)
    )
    target = hit.point.dot(axis) + (
        -_SUPPORT_GAP_METRES if ceiling else _SUPPORT_GAP_METRES
    )
    obj.matrix_world.translation += axis * (target - current)


def _state_objects_with_tag(context: IndoorGenerationContext, tag: Any) -> tuple[Any, ...]:
    return tuple(
        object_state.obj
        for object_state in context.state.objs.values()
        if object_state.obj is not None and tag in object_state.tags
    )


def _brighten_indoor_lights() -> None:
    import bpy

    lights = tuple(
        obj
        for obj in bpy.data.objects
        if obj.type == "LIGHT" and not obj.data.cycles.is_portal
    )
    for light in lights:
        light.data.energy *= _INDOOR_LIGHT_ENERGY_MULTIPLIER
    logger.info("Scaled the energy of %d indoor lights by 1.5", len(lights))


def _align_support_objects(context: IndoorGenerationContext) -> None:
    import bpy
    from infinigen.assets.objects.elements import RugFactory
    from infinigen.core import tags as t

    floor_objects = tuple(context.rooms_split["floor"].objects)
    ceiling_objects = tuple(context.rooms_split["ceiling"].objects)
    floor_bvh, floor_minimum_z, floor_maximum_z = _support_bvh(floor_objects)
    ceiling_bvh, ceiling_minimum_z, ceiling_maximum_z = _support_bvh(ceiling_objects)
    rugs = _state_objects_with_tag(context, t.FromGenerator(RugFactory))
    ceiling_lights = _state_objects_with_tag(context, t.Semantics.CeilingLight)

    for rug in rugs:
        bounds = _world_bounds(rug)
        center = sum(bounds, start=bounds[0].copy() * 0.0) / len(bounds)
        hit = _support_hit(
            floor_bvh,
            center,
            minimum_z=floor_minimum_z,
            maximum_z=floor_maximum_z,
            ceiling=False,
        )
        _align_local_z(rug, hit.normal)
        _snap_to_support(rug, hit, ceiling=False)

    for fixture in ceiling_lights:
        bounds = _world_bounds(fixture)
        center = sum(bounds, start=bounds[0].copy() * 0.0) / len(bounds)
        hit = _support_hit(
            ceiling_bvh,
            center,
            minimum_z=ceiling_minimum_z,
            maximum_z=ceiling_maximum_z,
            ceiling=True,
        )
        _align_local_z(fixture, -hit.normal)
        _snap_to_support(fixture, hit, ceiling=True)

    bpy.context.view_layer.update()
    logger.info("Aligned %d rugs and %d ceiling lights", len(rugs), len(ceiling_lights))


def _polygon(document: dict[str, object]) -> Polygon:
    return Polygon(document["exterior"], document["holes"])


def _layout_metrics(
    document: dict[str, object],
    mode: str,
    expressive_clearance: float,
    minimum_expressive_square_side: float,
) -> tuple[float, float, bool]:
    rooms = {
        room["id"]: _polygon(room["polygon"])
        for room in document["rooms"]
    }
    if mode == "single":
        furnished = document["furnished_room_ids"]
        if len(furnished) != 1:
            raise ValueError("single-room validation requires one furnished room")
        regions = (rooms[furnished[0]],)
    else:
        open_graph = nx.Graph()
        open_graph.add_nodes_from(rooms)
        for portal in document["portals"]:
            if portal["connection_kind"] == "open_plan" and len(portal["rooms"]) == 2:
                open_graph.add_edge(*portal["rooms"])
        zones = tuple(tuple(sorted(component)) for component in nx.connected_components(open_graph))
        room_to_zone = {
            room_id: zone_index
            for zone_index, zone in enumerate(zones)
            for room_id in zone
        }
        zone_geometry = tuple(
            unary_union([rooms[room_id] for room_id in zone])
            for zone in zones
        )
        zone_graph = nx.Graph()
        zone_graph.add_nodes_from(range(len(zones)))
        for portal in document["portals"]:
            if (
                portal["connection_kind"] == "doorway"
                and len(portal["rooms"]) == 2
                and float(portal["width_m"]) >= 0.70
            ):
                first, second = (room_to_zone[room] for room in portal["rooms"])
                if first != second:
                    zone_graph.add_edge(first, second)
        components = tuple(nx.connected_components(zone_graph))
        selected = max(
            components,
            key=lambda component: sum(zone_geometry[index].area for index in component),
        )
        regions = tuple(zone_geometry[index] for index in selected)

    total_area = float(sum(region.area for region in regions))
    expressive_area = float(
        sum(region.buffer(-expressive_clearance).area for region in regions)
    )
    has_expressive_square = mode != "single" or _contains_square(
        regions[0].buffer(-expressive_clearance),
        minimum_expressive_square_side,
    )
    return total_area, expressive_area / total_area, has_expressive_square


def _contains_square(region, side: float) -> bool:
    if side <= 0.0:
        return True
    if region.is_empty:
        return False
    half = 0.5 * side
    min_x, min_y, max_x, max_y = region.bounds
    if max_x - min_x < side or max_y - min_y < side:
        return False

    step = 0.1
    x_count = math.floor((max_x - min_x - side) / step)
    y_count = math.floor((max_y - min_y - side) / step)
    xs = [min_x + half + index * step for index in range(x_count + 1)]
    ys = [min_y + half + index * step for index in range(y_count + 1)]
    xs.append(max_x - half)
    ys.append(max_y - half)

    prepared = prep(region)
    return any(
        prepared.covers(box(x - half, y - half, x + half, y + half))
        for x in xs
        for y in ys
    )


class IndoorPipelineHooks(IndoorGenerationHooks):
    """Finalize support-aligned furnishings and publish layout metadata."""

    def accept_room_layout(self, context: IndoorRoomLayoutContext) -> bool:
        document = build_indoor_layout_manifest(context)
        area, expressive_fraction, has_expressive_square = _layout_metrics(
            document,
            context.validation_mode,
            context.expressive_clearance_m,
            context.minimum_expressive_square_side_m,
        )
        accepted = (
            area >= context.minimum_area_m2
            and expressive_fraction >= context.minimum_expressive_fraction
            and has_expressive_square
        )
        logger.info(
            "Room layout attempt %d: area=%.2f m2, expressive=%.1f%%, "
            "expressive_square=%s, accepted=%s",
            context.attempt + 1,
            area,
            100.0 * expressive_fraction,
            has_expressive_square,
            accepted,
        )
        return accepted

    def after_population(self, context: IndoorGenerationContext) -> None:
        _brighten_indoor_lights()
        _align_support_objects(context)
        write_indoor_layout_manifest(
            context,
            context.output_folder / "scene_layout.json",
        )


class IndoorLayoutCaptureHooks(IndoorPipelineHooks):
    """Write the accepted room layout before any furnishing stage runs."""

    def after_room_layout(self, context: IndoorRoomLayoutContext) -> None:
        write_indoor_layout_manifest(
            context,
            context.output_folder / "scene_layout.json",
        )


__all__ = ["IndoorLayoutCaptureHooks", "IndoorPipelineHooks"]
