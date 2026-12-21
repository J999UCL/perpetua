"""Export camera-planning metadata from the live indoor solver state."""

from __future__ import annotations

import enum
import json
import math
import os
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from infinigen.core import tags as t
from infinigen.core.constraints.example_solver.room.base import room_level, room_type

from perpetua.pipelines.indoor.layout_contract import (
    GENERATOR,
    classify_portal_connection,
    portal_opening_segment,
)

_OPEN_ANGLE_EPSILON_RAD = 0.25


def _polygon_document(polygon: shapely.Polygon) -> dict[str, Any]:
    if not isinstance(polygon, shapely.Polygon):
        raise TypeError("layout polygons must be Shapely Polygon instances")
    if polygon.is_empty or not polygon.is_valid:
        raise ValueError("layout polygons must be nonempty and valid")

    def ring(coords: Any) -> list[list[float]]:
        values = [[float(x), float(y)] for x, y, *_ in coords]
        if len(values) >= 2 and values[0] == values[-1]:
            values.pop()
        if len(values) < 3 or not all(
            math.isfinite(axis) for point in values for axis in point
        ):
            raise ValueError("layout polygon rings must contain finite coordinates")
        return values

    return {
        "exterior": ring(polygon.exterior.coords),
        "holes": [ring(interior.coords) for interior in polygon.interiors],
    }


def _object_points(obj: Any, *, include_children: bool) -> np.ndarray:
    pending = deque((obj,))
    points = []
    while pending:
        current = pending.popleft()
        if include_children:
            pending.extend(getattr(current, "children", ()))
        bound_box = np.asarray(getattr(current, "bound_box", ()), dtype=np.float64)
        if bound_box.shape != (8, 3):
            continue
        matrix = np.asarray(getattr(current, "matrix_world", ()), dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(f"object {current.name!r} has no 4x4 world transform")
        homogeneous = np.concatenate(
            (bound_box, np.ones((len(bound_box), 1), dtype=np.float64)), axis=1
        )
        transformed = homogeneous @ matrix.T
        if not np.all(np.isfinite(transformed)) or np.any(
            np.abs(transformed[:, 3]) <= 1e-12
        ):
            raise ValueError(f"object {current.name!r} has invalid world bounds")
        points.append(transformed[:, :3] / transformed[:, 3, None])
    if not points:
        raise ValueError(f"object {obj.name!r} has no discoverable bounds")
    return np.concatenate(points, axis=0)


def _bounds_document(points: np.ndarray) -> dict[str, list[float]]:
    return {
        "bounds_min": np.min(points, axis=0).astype(float).tolist(),
        "bounds_max": np.max(points, axis=0).astype(float).tolist(),
    }


def _matrix_document(obj: Any) -> list[list[float]]:
    matrix = np.asarray(getattr(obj, "matrix_world", ()), dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"object {obj.name!r} has no finite 4x4 world transform")
    return matrix.astype(float).tolist()


def _open_angle(angle: float) -> bool:
    return abs(math.remainder(angle, math.tau)) >= _OPEN_ANGLE_EPSILON_RAD


def _door_leaf_documents(portal: Any) -> list[dict[str, Any]]:
    leaves = []
    for child in sorted(getattr(portal, "children", ()), key=lambda obj: obj.name):
        collections = getattr(child, "users_collection", ())
        if not any(
            getattr(collection, "name", None) == "unique_assets:doors"
            for collection in collections
        ):
            continue
        rotation_euler = getattr(child, "rotation_euler", None)
        if hasattr(rotation_euler, "z"):
            rotation = float(rotation_euler.z)
        else:
            rotation = float(rotation_euler[2])
        leaves.append(
            {
                "object_name": str(child.name),
                **_bounds_document(_object_points(child, include_children=True)),
                "matrix_world": _matrix_document(child),
                "rotation_z_radians": rotation,
                "is_open": _open_angle(rotation),
            }
        )
    return leaves


def _portal_document(
    *,
    object_id: str,
    object_state: Any,
    connected_rooms: list[str],
    connector_type: str,
    connection_kind: str,
    room_polygons: Mapping[str, shapely.Polygon],
) -> dict[str, Any]:
    points = _object_points(object_state.obj, include_children=False)
    bounds = _bounds_document(points)
    lower = np.asarray(bounds["bounds_min"], dtype=np.float64)
    upper = np.asarray(bounds["bounds_max"], dtype=np.float64)
    door_leaves = (
        _door_leaf_documents(object_state.obj) if connector_type == "door" else []
    )
    width = float(max(upper[0] - lower[0], upper[1] - lower[1]))
    if len(connected_rooms) == 2:
        width = float(
            portal_opening_segment(
                room_polygons[connected_rooms[0]],
                room_polygons[connected_rooms[1]],
                lower,
                upper,
                (lower + upper)[:2] / 2.0,
            ).length
        )
    return {
        "id": object_id,
        "object_name": str(object_state.obj.name),
        "connector_type": connector_type,
        "connection_kind": connection_kind,
        "rooms": connected_rooms,
        **bounds,
        "center": ((lower + upper) / 2.0).astype(float).tolist(),
        "width_m": width,
        "height_m": float(upper[2] - lower[2]),
        "door_leaves": door_leaves,
    }


def _room_document(object_id: str, object_state: Any) -> dict[str, Any]:
    points = _object_points(object_state.obj, include_children=False)
    bounds = _bounds_document(points)
    polygon = object_state.polygon
    floor_z = float(bounds["bounds_min"][2])
    ceiling_z = float(bounds["bounds_max"][2])
    height = ceiling_z - floor_z
    if height <= 0.0:
        raise ValueError(f"room {object_id!r} has nonpositive height")
    area = float(polygon.area)
    if area <= 0.0:
        raise ValueError(f"room {object_id!r} has nonpositive floor area")
    return {
        "id": object_id,
        "object_name": str(object_state.obj.name),
        "room_type": room_type(object_id).value,
        "level": room_level(object_id),
        "polygon": _polygon_document(polygon),
        "floor_z": floor_z,
        "ceiling_z": ceiling_z,
        **bounds,
        "centroid_xy": [float(polygon.centroid.x), float(polygon.centroid.y)],
        "area_m2": area,
        "perimeter_m": float(polygon.length),
        "height_m": height,
        "volume_m3": area * height,
        "contents": {"object_count": 0, "tag_counts": {}},
    }


def _footprint(points: np.ndarray) -> shapely.Polygon | None:
    footprint = shapely.MultiPoint(points[:, :2]).convex_hull
    if not isinstance(footprint, shapely.Polygon) or footprint.is_empty:
        return None
    return footprint


def _tag_name(tag: Any) -> str:
    if isinstance(tag, t.Negated):
        return f"-{_tag_name(tag.tag)}"
    if isinstance(tag, enum.Enum):
        return str(tag.value)
    if isinstance(tag, t.SpecificObject):
        return f"specific-object:{tag.name}"
    if isinstance(tag, t.FromGenerator):
        generator = tag.generator
        return f"generator:{generator.__module__}.{generator.__qualname__}"
    return str(tag)


def _semantic_tag_names(tags: Any) -> list[str]:
    return sorted(tag.value for tag in tags if isinstance(tag, t.Semantics))


def _owning_room_id(state_objects: Mapping[str, Any], object_id: str) -> str | None:
    pending = deque((object_id,))
    visited = {object_id}
    while pending:
        current = pending.popleft()
        object_state = state_objects[current]
        targets = sorted(
            {
                relation.target_name
                for relation in object_state.relations
                if relation.target_name in state_objects
            }
        )
        room_targets = [
            target
            for target in targets
            if t.Semantics.Room in state_objects[target].tags
        ]
        if room_targets:
            return room_targets[0]
        for target in targets:
            if target not in visited:
                visited.add(target)
                pending.append(target)
    return None


def build_indoor_layout_manifest(context: Any) -> dict[str, Any]:
    """Build complete layout metadata from the final, live indoor context."""

    state_objects = getattr(getattr(context, "state", None), "objs", None)
    if not isinstance(state_objects, Mapping):
        raise TypeError("indoor solver state must expose an object mapping")

    rooms: dict[str, dict[str, Any]] = {}
    portals = []
    obstacles = []
    connector_tags = {
        t.Semantics.Open: "open",
        t.Semantics.Door: "door",
        t.Semantics.Window: "window",
    }
    for object_id in sorted(state_objects):
        object_state = state_objects[object_id]
        obj = object_state.obj
        tags = object_state.tags
        if obj is None:
            continue
        if t.Semantics.Room in tags:
            room_id = str(object_id)
            rooms[room_id] = _room_document(room_id, object_state)
            continue
        if t.Semantics.Cutter in tags:
            matched = [name for tag, name in connector_tags.items() if tag in tags]
            if not matched:
                continue
            if len(matched) != 1:
                raise ValueError(f"portal {object_id!r} has ambiguous connector tags")
            connected_rooms = sorted(
                {
                    relation.target_name
                    for relation in object_state.relations
                    if relation.target_name in state_objects
                    and t.Semantics.Room in state_objects[relation.target_name].tags
                }
            )
            if not connected_rooms:
                raise ValueError(f"portal {object_id!r} is not connected to a room")
            portals.append(
                _portal_document(
                    object_id=str(object_id),
                    object_state=object_state,
                    connected_rooms=connected_rooms,
                    connector_type=matched[0],
                    connection_kind=classify_portal_connection(
                        str(object_id), matched[0]
                    ),
                    room_polygons={
                        room_id: state_objects[room_id].polygon
                        for room_id in connected_rooms
                    },
                )
            )
            continue
        if t.Semantics.NoCollision in tags:
            continue
        points = _object_points(obj, include_children=True)
        footprint = _footprint(points)
        if footprint is None:
            continue
        obstacles.append(
            {
                "id": str(object_id),
                "object_name": str(obj.name),
                "room_id": _owning_room_id(state_objects, object_id),
                "tags": sorted(_tag_name(tag) for tag in tags),
                "footprint": _polygon_document(footprint),
                **_bounds_document(points),
            }
        )
    if not rooms:
        raise ValueError("indoor solver state contains no rooms")
    furnished_room_ids = [str(room_id) for room_id in context.solved_room_ids]
    if len(set(furnished_room_ids)) != len(furnished_room_ids):
        raise ValueError("solved room IDs must not contain duplicates")
    unknown_room_ids = sorted(set(furnished_room_ids) - rooms.keys())
    if unknown_room_ids:
        raise ValueError(
            f"solved room IDs are not present in the final room state: "
            f"{unknown_room_ids}"
        )
    for obstacle in obstacles:
        room_id = obstacle["room_id"]
        if room_id is None:
            continue
        room = rooms[room_id]
        contents = room["contents"]
        contents["object_count"] += 1
        for tag in _semantic_tag_names(state_objects[obstacle["id"]].tags):
            counts = contents["tag_counts"]
            counts[tag] = counts.get(tag, 0) + 1
    for room in rooms.values():
        room["contents"]["tag_counts"] = dict(
            sorted(room["contents"]["tag_counts"].items())
        )
    return {
        "generator": GENERATOR,
        "scene_seed": int(context.scene_seed),
        "furnished_room_ids": sorted(furnished_room_ids),
        "rooms": [rooms[room_id] for room_id in sorted(rooms)],
        "portals": sorted(portals, key=lambda portal: portal["id"]),
        "obstacles": sorted(obstacles, key=lambda obstacle: obstacle["id"]),
    }


def write_indoor_layout_manifest(context: Any, path: str | Path) -> Path:
    """Atomically write the deterministic indoor layout sidecar."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = build_indoor_layout_manifest(context)
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, output_path)
    return output_path


__all__ = ["build_indoor_layout_manifest", "write_indoor_layout_manifest"]
