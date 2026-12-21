# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Strict neutral contract for an Infinigen indoor scene layout."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

__all__ = [
    "LayoutDoorLeaf",
    "LayoutObstacle",
    "LayoutPolygon",
    "LayoutPortal",
    "LayoutRoom",
    "SceneLayout",
    "classify_portal_connection",
    "load_scene_layout",
    "portal_opening_segment",
]

GENERATOR = "infinigen.indoor"
_CONNECTOR_TYPES = frozenset({"open", "door", "window"})
_CONNECTION_KINDS = frozenset({"doorway", "open_plan", "window", "entrance"})
_OPEN_ANGLE_EPSILON_RAD = 0.25

Point2D = tuple[float, float]
Point3D = tuple[float, float, float]
Ring = tuple[Point2D, ...]
Matrix4 = tuple[tuple[float, float, float, float], ...]


@dataclass(frozen=True)
class LayoutPolygon:
    """An immutable polygon boundary in world XY coordinates."""

    exterior: Ring
    holes: tuple[Ring, ...]

    @property
    def geometry(self) -> Polygon:
        return Polygon(self.exterior, self.holes)


@dataclass(frozen=True)
class LayoutRoom:
    id: str
    object_name: str
    room_type: str
    level: int
    polygon: LayoutPolygon
    floor_z: float
    ceiling_z: float
    bounds_min: Point3D = (0.0, 0.0, 0.0)
    bounds_max: Point3D = (0.0, 0.0, 0.0)
    centroid_xy: Point2D = (0.0, 0.0)
    area_m2: float = 0.0
    perimeter_m: float = 0.0
    height_m: float = 0.0
    volume_m3: float = 0.0
    contents_object_count: int = 0
    contents_tag_counts: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class LayoutDoorLeaf:
    object_name: str
    bounds_min: Point3D
    bounds_max: Point3D
    matrix_world: Matrix4
    rotation_z_radians: float
    is_open: bool


@dataclass(frozen=True)
class LayoutPortal:
    id: str
    object_name: str
    connector_type: str
    connection_kind: str
    rooms: tuple[str, ...]
    bounds_min: Point3D
    bounds_max: Point3D
    center: Point3D = (0.0, 0.0, 0.0)
    width_m: float = 0.0
    height_m: float = 0.0
    door_leaves: tuple[LayoutDoorLeaf, ...] = ()

    @property
    def traversable(self) -> bool:
        if self.connection_kind == "open_plan":
            return True
        return self.connection_kind == "doorway" and (
            self.connector_type == "open"
            or not self.door_leaves
            or all(leaf.is_open for leaf in self.door_leaves)
        )


def classify_portal_connection(object_id: str, connector_type: str) -> str:
    """Recover a portal's physical role from its solver identity and final tag."""

    base_id = object_id.split(".", 1)[0].lower()
    if base_id == "entrance":
        return "entrance"
    if connector_type == "window" or base_id == "window":
        return "window"
    if connector_type == "door" or base_id == "door":
        return "doorway"
    if base_id == "open":
        return "open_plan"
    raise ValueError(f"open portal {object_id!r} has no declared physical role")


def portal_opening_segment(
    source_polygon: Polygon,
    destination_polygon: Polygon,
    bounds_min: Sequence[float],
    bounds_max: Sequence[float],
    center_xy: Sequence[float],
) -> LineString:
    """Return the physical opening along two rooms' shared boundary."""

    portal_bounds = box(
        float(bounds_min[0]),
        float(bounds_min[1]),
        float(bounds_max[0]),
        float(bounds_max[1]),
    )
    shared = source_polygon.boundary.intersection(destination_polygon.boundary)
    clipped = shared.intersection(portal_bounds)
    segments: list[LineString] = []
    pending = [clipped]
    while pending:
        geometry = pending.pop()
        if geometry.is_empty:
            continue
        if isinstance(geometry, LineString) and geometry.length > 1e-6:
            segments.append(geometry)
        elif hasattr(geometry, "geoms"):
            pending.extend(geometry.geoms)
    if not segments:
        raise ValueError("portal bounds do not intersect the shared room boundary")
    center = Point(float(center_xy[0]), float(center_xy[1]))
    return min(
        segments,
        key=lambda segment: (float(segment.distance(center)), -float(segment.length)),
    )


@dataclass(frozen=True)
class LayoutObstacle:
    id: str
    object_name: str
    room_id: str | None
    tags: tuple[str, ...]
    footprint: LayoutPolygon
    bounds_min: Point3D
    bounds_max: Point3D


@dataclass(frozen=True)
class SceneLayout:
    """Validated procedural layout and its immutable source identity."""

    rooms: tuple[LayoutRoom, ...]
    portals: tuple[LayoutPortal, ...]
    obstacles: tuple[LayoutObstacle, ...]
    source_path: Path
    sha256: str
    scene_seed: int = 0
    furnished_room_ids: tuple[str, ...] = ()

    def room_by_id(self, room_id: str) -> LayoutRoom:
        for room in self.rooms:
            if room.id == room_id:
                return room
        raise KeyError(room_id)

    @property
    def adjacency(self) -> Mapping[str, tuple[str, ...]]:
        """Return traversable neighbouring rooms in stable order."""

        result: dict[str, set[str]] = {room.id: set() for room in self.rooms}
        for portal in self.portals:
            if not portal.traversable or len(portal.rooms) != 2:
                continue
            first, second = portal.rooms
            result[first].add(second)
            result[second].add(first)
        return MappingProxyType(
            {
                room_id: tuple(sorted(neighbours))
                for room_id, neighbours in result.items()
            }
        )

    def room_polygon(self, room_id: str) -> Polygon:
        return self.room_by_id(room_id).polygon.geometry

    def free_region(self, room_id: str, *, clearance: float = 0.0) -> Any:
        """Return room XY minus declared obstacle footprints."""

        if not math.isfinite(clearance) or clearance < 0.0:
            raise ValueError("clearance must be finite and nonnegative")
        region = self.room_polygon(room_id)
        if clearance:
            region = region.buffer(-clearance)
        for obstacle in self.obstacles:
            if obstacle.room_id == room_id:
                footprint = obstacle.footprint.geometry
                if clearance:
                    footprint = footprint.buffer(clearance)
                region = region.difference(footprint)
        return region

    def actor_room_membership(
        self, positions: np.ndarray
    ) -> tuple[str | None, ...]:
        """Assign positions to rooms, retaining ``None`` outside the layout."""
        positions = np.asarray(positions, dtype=np.float64)
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or not np.all(np.isfinite(positions))
        ):
            raise ValueError("actor room positions must be finite [frame, 3] values")
        room_geometries = tuple((room, room.polygon.geometry) for room in self.rooms)
        result: list[str | None] = []
        previous: str | None = None
        for position in positions:
            point = Point(float(position[0]), float(position[1]))
            matches = [
                room
                for room, polygon in room_geometries
                if room.floor_z <= position[2] <= room.ceiling_z
                and polygon.covers(point)
            ]
            if not matches:
                result.append(None)
                previous = None
                continue
            match_ids = {room.id for room in matches}
            if previous in match_ids:
                selected = previous
            else:
                selected = min(matches, key=lambda room: (room.level, room.id)).id
            result.append(selected)
            previous = selected
        return tuple(result)

    def actor_room_ids(self, positions: np.ndarray) -> tuple[str, ...]:
        """Assign each world-space actor position to a declared room."""

        membership = self.actor_room_membership(positions)
        for frame_index, room_id in enumerate(membership):
            if room_id is None:
                raise ValueError(
                    "actor target is outside the procedural room layout at "
                    f"frame index {frame_index}"
                )
        return tuple(room_id for room_id in membership if room_id is not None)


def _reject_constant(value: str) -> None:
    raise ValueError(f"scene layout contains non-finite JSON number {value}")


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"scene layout contains duplicate key {key!r}")
        result[key] = value
    return result


def _exact_keys(value: object, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    actual = set(value)
    if actual != keys:
        missing = sorted(keys - actual)
        extras = sorted(actual - keys)
        raise ValueError(f"{label} keys mismatch; missing={missing}, extras={extras}")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a nonempty trimmed string")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _point(value: object, label: str, dimensions: int) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != dimensions:
        raise ValueError(f"{label} must contain exactly {dimensions} numbers")
    return tuple(_number(item, f"{label}[{index}]") for index, item in enumerate(value))


def _ring(value: object, label: str) -> Ring:
    if not isinstance(value, list) or len(value) < 3:
        raise ValueError(f"{label} must contain at least three points")
    result = tuple(
        _point(item, f"{label}[{index}]", 2) for index, item in enumerate(value)
    )
    if result[0] == result[-1]:
        raise ValueError(f"{label} must omit the duplicate closing point")
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must not repeat points")
    return result  # type: ignore[return-value]


def _polygon(value: object, label: str) -> LayoutPolygon:
    document = _exact_keys(value, {"exterior", "holes"}, label)
    exterior = _ring(document["exterior"], f"{label} exterior")
    raw_holes = document["holes"]
    if not isinstance(raw_holes, list):
        raise ValueError(f"{label} holes must be a list")
    holes = tuple(
        _ring(hole, f"{label} holes[{index}]") for index, hole in enumerate(raw_holes)
    )
    result = LayoutPolygon(exterior, holes)
    geometry = result.geometry
    if geometry.is_empty or not geometry.is_valid or geometry.area <= 0.0:
        raise ValueError(f"{label} must define a nonempty valid polygon")
    return result


def _bounds(document: Mapping[str, Any], label: str) -> tuple[Point3D, Point3D]:
    lower = _point(document["bounds_min"], f"{label} bounds_min", 3)
    upper = _point(document["bounds_max"], f"{label} bounds_max", 3)
    if any(high < low for low, high in zip(lower, upper, strict=True)):
        raise ValueError(f"{label} bounds must be ordered")
    return lower, upper  # type: ignore[return-value]


def _matrix(value: object, label: str) -> Matrix4:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{label} must contain four rows")
    rows = tuple(_point(row, f"{label}[{index}]", 4) for index, row in enumerate(value))
    return rows  # type: ignore[return-value]


def _tag_counts(value: object, label: str) -> tuple[tuple[str, int], ...]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    counts = tuple(
        (_string(tag, f"{label} key"), _integer(count, f"{label}[{tag!r}]"))
        for tag, count in value.items()
    )
    if tuple(tag for tag, _ in counts) != tuple(sorted(tag for tag, _ in counts)):
        raise ValueError(f"{label} keys must be sorted")
    if any(count <= 0 for _, count in counts):
        raise ValueError(f"{label} counts must be positive")
    return counts


def _door_is_open(angle: float) -> bool:
    return abs(math.remainder(angle, math.tau)) >= _OPEN_ANGLE_EPSILON_RAD


def _door_leaf(value: object, label: str) -> LayoutDoorLeaf:
    document = _exact_keys(
        value,
        {
            "object_name",
            "bounds_min",
            "bounds_max",
            "matrix_world",
            "rotation_z_radians",
            "is_open",
        },
        label,
    )
    lower, upper = _bounds(document, label)
    rotation = _number(document["rotation_z_radians"], f"{label} rotation_z_radians")
    is_open = document["is_open"]
    if not isinstance(is_open, bool):
        raise ValueError(f"{label} is_open must be a boolean")
    if is_open != _door_is_open(rotation):
        raise ValueError(f"{label} is_open does not match rotation_z_radians")
    return LayoutDoorLeaf(
        object_name=_string(document["object_name"], f"{label} object_name"),
        bounds_min=lower,
        bounds_max=upper,
        matrix_world=_matrix(document["matrix_world"], f"{label} matrix_world"),
        rotation_z_radians=rotation,
        is_open=is_open,
    )


def _room(value: object, index: int) -> LayoutRoom:
    label = f"scene layout rooms[{index}]"
    document = _exact_keys(
        value,
        {
            "id",
            "object_name",
            "room_type",
            "level",
            "polygon",
            "floor_z",
            "ceiling_z",
            "bounds_min",
            "bounds_max",
            "centroid_xy",
            "area_m2",
            "perimeter_m",
            "height_m",
            "volume_m3",
            "contents",
        },
        label,
    )
    floor_z = _number(document["floor_z"], f"{label} floor_z")
    ceiling_z = _number(document["ceiling_z"], f"{label} ceiling_z")
    if ceiling_z <= floor_z:
        raise ValueError(f"{label} ceiling_z must exceed floor_z")
    polygon = _polygon(document["polygon"], f"{label} polygon")
    lower, upper = _bounds(document, label)
    centroid = _point(document["centroid_xy"], f"{label} centroid_xy", 2)
    area = _number(document["area_m2"], f"{label} area_m2")
    perimeter = _number(document["perimeter_m"], f"{label} perimeter_m")
    height = _number(document["height_m"], f"{label} height_m")
    volume = _number(document["volume_m3"], f"{label} volume_m3")
    contents = _exact_keys(
        document["contents"], {"object_count", "tag_counts"}, f"{label} contents"
    )
    object_count = _integer(contents["object_count"], f"{label} contents object_count")
    tag_counts = _tag_counts(contents["tag_counts"], f"{label} contents tag_counts")
    if object_count < 0:
        raise ValueError(f"{label} contents object_count must be nonnegative")
    if any(tag_count > object_count for _, tag_count in tag_counts):
        raise ValueError(f"{label} contents tag count exceeds object_count")
    if not math.isclose(area, polygon.geometry.area, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label} area_m2 does not match polygon")
    if not math.isclose(perimeter, polygon.geometry.length, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label} perimeter_m does not match polygon")
    if not math.isclose(height, ceiling_z - floor_z, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label} height_m does not match floor and ceiling")
    if not math.isclose(volume, area * height, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label} volume_m3 does not match room area and height")
    return LayoutRoom(
        id=_string(document["id"], f"{label} id"),
        object_name=_string(document["object_name"], f"{label} object_name"),
        room_type=_string(document["room_type"], f"{label} room_type"),
        level=_integer(document["level"], f"{label} level"),
        polygon=polygon,
        floor_z=floor_z,
        ceiling_z=ceiling_z,
        bounds_min=lower,
        bounds_max=upper,
        centroid_xy=centroid,  # type: ignore[arg-type]
        area_m2=area,
        perimeter_m=perimeter,
        height_m=height,
        volume_m3=volume,
        contents_object_count=object_count,
        contents_tag_counts=tag_counts,
    )


def _portal(value: object, index: int) -> LayoutPortal:
    label = f"scene layout portals[{index}]"
    if isinstance(value, Mapping) and "connection_kind" not in value:
        value = {
            **value,
            "connection_kind": classify_portal_connection(
                _string(value.get("object_name"), f"{label} object_name"),
                _string(value.get("connector_type"), f"{label} connector_type"),
            ),
        }
    document = _exact_keys(
        value,
        {
            "id",
            "object_name",
            "connector_type",
            "connection_kind",
            "rooms",
            "bounds_min",
            "bounds_max",
            "center",
            "width_m",
            "height_m",
            "door_leaves",
        },
        label,
    )
    connector_type = _string(document["connector_type"], f"{label} connector_type")
    if connector_type not in _CONNECTOR_TYPES:
        raise ValueError(f"{label} connector_type is unsupported")
    connection_kind = _string(document["connection_kind"], f"{label} connection_kind")
    if connection_kind not in _CONNECTION_KINDS:
        raise ValueError(f"{label} connection_kind is unsupported")
    raw_rooms = document["rooms"]
    if not isinstance(raw_rooms, list) or not 1 <= len(raw_rooms) <= 2:
        raise ValueError(f"{label} rooms must contain one or two room IDs")
    rooms = tuple(_string(item, f"{label} rooms") for item in raw_rooms)
    if len(set(rooms)) != len(rooms):
        raise ValueError(f"{label} rooms must not contain duplicates")
    lower, upper = _bounds(document, label)
    center = _point(document["center"], f"{label} center", 3)
    width = _number(document["width_m"], f"{label} width_m")
    height = _number(document["height_m"], f"{label} height_m")
    raw_leaves = document["door_leaves"]
    if not isinstance(raw_leaves, list):
        raise ValueError(f"{label} door_leaves must be a list")
    leaves = tuple(
        _door_leaf(item, f"{label} door_leaves[{leaf_index}]")
        for leaf_index, item in enumerate(raw_leaves)
    )
    if connector_type != "door" and leaves:
        raise ValueError(f"{label} only door portals may have door_leaves")
    if connection_kind == "window" and connector_type != "window":
        raise ValueError(f"{label} window connection must use a window connector")
    if connection_kind != "window" and connector_type == "window":
        raise ValueError(f"{label} window connector must use a window connection")
    if connection_kind in {"doorway", "open_plan"} and len(rooms) != 2:
        raise ValueError(f"{label} interior connection must connect two rooms")
    if connection_kind == "entrance" and len(rooms) != 1:
        raise ValueError(f"{label} entrance must connect one room")
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"{label} opening dimensions must be positive")
    expected_center = tuple(
        (low + high) / 2.0 for low, high in zip(lower, upper, strict=True)
    )
    if not all(
        math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9)
        for value, expected in zip(center, expected_center, strict=True)
    ):
        raise ValueError(f"{label} center does not match bounds")
    if not math.isclose(height, upper[2] - lower[2], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label} height_m does not match bounds")
    return LayoutPortal(
        id=_string(document["id"], f"{label} id"),
        object_name=_string(document["object_name"], f"{label} object_name"),
        connector_type=connector_type,
        connection_kind=connection_kind,
        rooms=rooms,
        bounds_min=lower,
        bounds_max=upper,
        center=center,  # type: ignore[arg-type]
        width_m=width,
        height_m=height,
        door_leaves=leaves,
    )


def _obstacle(value: object, index: int) -> LayoutObstacle:
    label = f"scene layout obstacles[{index}]"
    document = _exact_keys(
        value,
        {
            "id",
            "object_name",
            "room_id",
            "tags",
            "footprint",
            "bounds_min",
            "bounds_max",
        },
        label,
    )
    room_id = document["room_id"]
    if room_id is not None:
        room_id = _string(room_id, f"{label} room_id")
    raw_tags = document["tags"]
    if not isinstance(raw_tags, list):
        raise ValueError(f"{label} tags must be a list")
    tags = tuple(_string(item, f"{label} tags") for item in raw_tags)
    if len(set(tags)) != len(tags):
        raise ValueError(f"{label} tags must not contain duplicates")
    lower, upper = _bounds(document, label)
    return LayoutObstacle(
        id=_string(document["id"], f"{label} id"),
        object_name=_string(document["object_name"], f"{label} object_name"),
        room_id=room_id,
        tags=tags,
        footprint=_polygon(document["footprint"], f"{label} footprint"),
        bounds_min=lower,
        bounds_max=upper,
    )


def _unique(values: Sequence[str], label: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"scene layout {label} must be unique")


def load_scene_layout(path: str | Path) -> SceneLayout:
    """Load and fully validate one current indoor layout manifest."""

    source_path = Path(path).expanduser().resolve()
    try:
        raw = source_path.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(
            f"indoor camera planning requires {source_path}"
        ) from None
    try:
        document = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"scene layout is not valid UTF-8 JSON: {source_path}"
        ) from exc
    root = _exact_keys(
        document,
        {
            "generator",
            "scene_seed",
            "furnished_room_ids",
            "rooms",
            "portals",
            "obstacles",
        },
        "scene layout",
    )
    if root["generator"] != GENERATOR:
        raise ValueError(f"scene layout generator must be {GENERATOR!r}")
    scene_seed = _integer(root["scene_seed"], "scene layout scene_seed")
    if scene_seed < 0:
        raise ValueError("scene layout scene_seed must be nonnegative")
    for field in ("furnished_room_ids", "rooms", "portals", "obstacles"):
        if not isinstance(root[field], list):
            raise ValueError(f"scene layout {field} must be a list")
    if not root["rooms"]:
        raise ValueError("scene layout rooms must not be empty")
    rooms = tuple(_room(value, index) for index, value in enumerate(root["rooms"]))
    portals = tuple(
        _portal(value, index) for index, value in enumerate(root["portals"])
    )
    obstacles = tuple(
        _obstacle(value, index) for index, value in enumerate(root["obstacles"])
    )
    _unique([room.id for room in rooms], "room IDs")
    _unique([portal.id for portal in portals], "portal IDs")
    _unique([obstacle.id for obstacle in obstacles], "obstacle IDs")
    _unique(
        [item.object_name for item in (*rooms, *portals, *obstacles)],
        "object names",
    )
    _unique(
        [leaf.object_name for portal in portals for leaf in portal.door_leaves],
        "door leaf object names",
    )
    furnished_room_ids = tuple(
        _string(value, "scene layout furnished_room_ids")
        for value in root["furnished_room_ids"]
    )
    _unique(furnished_room_ids, "furnished room IDs")
    if furnished_room_ids != tuple(sorted(furnished_room_ids)):
        raise ValueError("scene layout furnished_room_ids must be sorted")
    room_ids = {room.id for room in rooms}
    unknown_furnished_rooms = set(furnished_room_ids) - room_ids
    if unknown_furnished_rooms:
        raise ValueError(
            "scene layout furnished_room_ids reference unknown rooms "
            f"{sorted(unknown_furnished_rooms)}"
        )
    room_by_id = {room.id: room for room in rooms}
    normalized_portals = []
    for portal in portals:
        unknown = set(portal.rooms) - room_ids
        if unknown:
            raise ValueError(
                f"scene layout portal {portal.id!r} references unknown rooms "
                f"{sorted(unknown)}"
            )
        if len(portal.rooms) == 2:
            expected_width = portal_opening_segment(
                room_by_id[portal.rooms[0]].polygon.geometry,
                room_by_id[portal.rooms[1]].polygon.geometry,
                portal.bounds_min,
                portal.bounds_max,
                portal.center[:2],
            ).length
            portal = replace(portal, width_m=float(expected_width))
        else:
            expected_width = max(
                portal.bounds_max[0] - portal.bounds_min[0],
                portal.bounds_max[1] - portal.bounds_min[1],
            )
            if not math.isclose(
                portal.width_m,
                expected_width,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"scene layout portal {portal.id!r} width_m does not match bounds"
                )
        normalized_portals.append(portal)
    portals = tuple(normalized_portals)
    for obstacle in obstacles:
        if obstacle.room_id is not None and obstacle.room_id not in room_ids:
            raise ValueError(
                f"scene layout obstacle {obstacle.id!r} references unknown room "
                f"{obstacle.room_id!r}"
            )
    return SceneLayout(
        rooms=rooms,
        portals=portals,
        obstacles=obstacles,
        source_path=source_path,
        sha256=hashlib.sha256(raw).hexdigest(),
        scene_seed=scene_seed,
        furnished_room_ids=furnished_room_ids,
    )
