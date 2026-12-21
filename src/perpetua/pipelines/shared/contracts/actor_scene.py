# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python reader for the accepted Kimodo actor-scene contract."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "ActorNavigationRoute",
    "ActorPortalCrossing",
    "ActorSceneMetadata",
    "MODEL_ID",
    "MultiActorSceneMetadata",
    "load_actor_scene_metadata",
    "load_multi_actor_scene_metadata",
]

SCHEMA_VERSION = 3
MODEL_ID = "nvidia/Kimodo-SMPLX-RP-v1"
GENERATOR_PROVIDER = "NVIDIA"
CAMERA_TARGET_COORDINATE_SPACE = "WORLD"
CAMERA_TARGET_SAMPLE = "BONE_HEAD"


@dataclass(frozen=True)
class ActorPortalCrossing:
    """One ordered doorway crossing along an actor route."""

    portal_id: str
    portal_type: str
    source_room_id: str
    destination_room_id: str
    gate_nodes: tuple[tuple[int, int, int], tuple[int, int, int]]
    distance_interval_metres: tuple[float, float]
    crossing_frames: tuple[int, int]


@dataclass(frozen=True)
class ActorNavigationRoute:
    """Validated world-space route followed by the generated actor."""

    route_mode: str
    rooms: tuple[str, ...]
    route_world: tuple[tuple[float, float, float], ...]
    waypoint_frames: tuple[int, ...]
    waypoint_world: tuple[tuple[float, float, float], ...]
    portal_crossings: tuple[ActorPortalCrossing, ...]


@dataclass(frozen=True)
class ActorSceneMetadata:
    """Validated names and timeline from one accepted Kimodo actor scene."""

    start_frame: int
    end_frame: int
    frame_count: int
    fps: float
    armature_name: str
    mesh_object_names: tuple[str, ...]
    camera_target_source_object: str
    camera_target_source_bone: str
    camera_target_coordinate_space: str
    camera_target_sample: str
    navigation_route: ActorNavigationRoute
    recipe: Mapping[str, Any]
    validation: Mapping[str, Any]
    render_only_object_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class MultiActorSceneMetadata:
    """Validated names and timelines for every actor in one accepted Adam scene."""

    actors: tuple[ActorSceneMetadata, ...]

    @property
    def start_frame(self) -> int:
        return self.actors[0].start_frame

    @property
    def end_frame(self) -> int:
        return self.actors[0].end_frame

    @property
    def frame_count(self) -> int:
        return self.actors[0].frame_count

    @property
    def fps(self) -> float:
        return self.actors[0].fps


def _json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return document


def _object(document: Mapping[str, Any], key: str, label: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain an object")
    return value


def _nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _hex_digest(value: object, length: int, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase {length}-character hex digest")
    return value


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _vector3(value: object, label: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must be a three-element array")
    result = tuple(float(component) for component in value)
    if any(
        isinstance(component, bool)
        or not isinstance(component, (int, float))
        or not math.isfinite(float(component))
        for component in value
    ):
        raise ValueError(f"{label} values must be finite numbers")
    return result


def _grid_node(value: object, label: str) -> tuple[int, int, int]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must be a three-element array")
    return tuple(_integer(component, f"{label} value") for component in value)


def _ordered_pair(value: object, label: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} must contain two values")
    pair = tuple(float(component) for component in value)
    if any(
        isinstance(component, bool)
        or not isinstance(component, (int, float))
        or not math.isfinite(float(component))
        for component in value
    ):
        raise ValueError(f"{label} values must be finite numbers")
    if not 0.0 <= pair[0] <= pair[1]:
        raise ValueError(f"{label} must be nonnegative and ordered")
    return pair


def _navigation_route(
    recipe: Mapping[str, Any], frame_count: int
) -> ActorNavigationRoute:
    navigation = _object(recipe, "navigation", "actor recipe navigation")
    route = _object(navigation, "route", "actor navigation route")

    route_mode = _nonempty_string(route.get("route_mode"), "route_mode")
    if route_mode not in {"local", "cross_room"}:
        raise ValueError("route_mode must be local or cross_room")

    raw_rooms = route.get("rooms")
    if not isinstance(raw_rooms, list):
        raise ValueError("route rooms must be an array")
    rooms = tuple(_nonempty_string(room, "route room") for room in raw_rooms)

    raw_route_world = route.get("route_world")
    if not isinstance(raw_route_world, list) or len(raw_route_world) < 2:
        raise ValueError("route_world must contain at least two points")
    route_world = tuple(
        _vector3(point, "route_world point") for point in raw_route_world
    )

    raw_waypoint_frames = route.get("waypoint_frames")
    raw_waypoint_world = route.get("waypoint_world")
    if not isinstance(raw_waypoint_frames, list) or not raw_waypoint_frames:
        raise ValueError("waypoint_frames must be a nonempty array")
    if not isinstance(raw_waypoint_world, list):
        raise ValueError("waypoint_world must be an array")
    waypoint_frames = tuple(
        _integer(frame, "waypoint frame") for frame in raw_waypoint_frames
    )
    if any(
        current <= previous
        for previous, current in zip(waypoint_frames, waypoint_frames[1:])
    ):
        raise ValueError("waypoint_frames must be strictly increasing")
    if waypoint_frames[0] < 0 or waypoint_frames[-1] >= frame_count:
        raise ValueError("waypoint_frames must lie inside the actor timeline")
    waypoint_world = tuple(
        _vector3(point, "waypoint_world point") for point in raw_waypoint_world
    )
    if len(waypoint_world) != len(waypoint_frames):
        raise ValueError("waypoint_world must match waypoint_frames")

    raw_portals = route.get("portals")
    if not isinstance(raw_portals, list):
        raise ValueError("route portals must be an array")
    if route_mode == "local":
        if raw_portals:
            raise ValueError("local routes must not claim portal crossings")
        return ActorNavigationRoute(
            route_mode=route_mode,
            rooms=rooms,
            route_world=route_world,
            waypoint_frames=waypoint_frames,
            waypoint_world=waypoint_world,
            portal_crossings=(),
        )

    if not raw_portals:
        raise ValueError("cross_room routes must contain portal crossings")
    portal_crossings: list[ActorPortalCrossing] = []
    for index, value in enumerate(raw_portals):
        if not isinstance(value, dict):
            raise ValueError(f"route portal {index} must be an object")
        raw_gate_nodes = value.get("gate_nodes")
        if not isinstance(raw_gate_nodes, list) or len(raw_gate_nodes) != 2:
            raise ValueError("route portal gate_nodes must contain exactly two nodes")
        raw_crossing_frames = value.get("crossing_frames")
        if not isinstance(raw_crossing_frames, list) or len(raw_crossing_frames) != 2:
            raise ValueError("route portal crossing_frames must contain two indices")
        crossing_frames = tuple(
            _integer(frame, "route portal crossing frame")
            for frame in raw_crossing_frames
        )
        if not 0 <= crossing_frames[0] <= crossing_frames[1] < frame_count:
            raise ValueError(
                "route portal crossing_frames must be ordered zero-based actor indices"
            )
        portal_crossings.append(
            ActorPortalCrossing(
                portal_id=_nonempty_string(value.get("id"), "route portal id"),
                portal_type=_nonempty_string(value.get("type"), "route portal type"),
                source_room_id=_nonempty_string(
                    value.get("source_room"),
                    "route portal source_room",
                ),
                destination_room_id=_nonempty_string(
                    value.get("destination_room"),
                    "route portal destination_room",
                ),
                gate_nodes=tuple(
                    _grid_node(node, "route portal gate node")
                    for node in raw_gate_nodes
                ),
                distance_interval_metres=_ordered_pair(
                    value.get("distance_interval_metres"),
                    "route portal distance_interval_metres",
                ),
                crossing_frames=crossing_frames,
            )
        )
    route_length = sum(
        math.hypot(
            current[0] - previous[0],
            current[1] - previous[1],
        )
        for previous, current in zip(route_world, route_world[1:])
    )
    if any(
        crossing.source_room_id not in rooms
        or crossing.destination_room_id not in rooms
        or crossing.distance_interval_metres[1] > route_length + 1e-6
        for crossing in portal_crossings
    ):
        raise ValueError("route portal crossing lies outside the recorded room route")
    room_cursor = 0
    for crossing in portal_crossings:
        try:
            source_index = rooms.index(crossing.source_room_id, room_cursor)
            room_cursor = rooms.index(crossing.destination_room_id, source_index + 1)
        except ValueError as error:
            raise ValueError(
                "route portal crossings must follow the recorded room sequence"
            ) from error
    if any(
        current.crossing_frames[0] <= previous.crossing_frames[1]
        or current.distance_interval_metres[0]
        < previous.distance_interval_metres[1]
        for previous, current in zip(
            portal_crossings[:-1], portal_crossings[1:], strict=True
        )
    ):
        raise ValueError("route portal crossings must be chronological and disjoint")
    return ActorNavigationRoute(
        route_mode=route_mode,
        rooms=rooms,
        route_world=route_world,
        waypoint_frames=waypoint_frames,
        waypoint_world=waypoint_world,
        portal_crossings=tuple(portal_crossings),
    )


def _actor_scene_metadata_from_recipe(
    recipe: Mapping[str, Any],
    validation: Mapping[str, Any],
) -> ActorSceneMetadata:
    """Parse one actor's generator/timeline/actor/navigation fields.

    ``recipe`` must contain ``generator``, ``timeline``, ``actor``, and
    ``navigation`` objects -- the shape of one actor's own recipe, whether
    that's the top-level document (single-actor) or a view synthesized from
    one entry of a multi-actor ``"actors"`` list plus its shared
    generator/timeline. Recipe/validation *envelope* checks (schema_version,
    overall validity) are the caller's responsibility, since single- and
    multi-actor documents use different envelopes.
    """

    generator = _object(recipe, "generator", "actor recipe generator")
    if generator.get("provider") != GENERATOR_PROVIDER:
        raise ValueError("actor recipe generator provider must be NVIDIA")
    if generator.get("model_id") != MODEL_ID:
        raise ValueError(f"actor recipe generator model_id must be {MODEL_ID!r}")
    _hex_digest(
        generator.get("upstream_commit"),
        40,
        "actor recipe generator upstream_commit",
    )

    timeline = _object(recipe, "timeline", "actor recipe timeline")
    start_frame = _integer(timeline.get("start_frame"), "timeline start_frame")
    end_frame = _integer(timeline.get("end_frame"), "timeline end_frame")
    frame_count = _integer(timeline.get("frame_count"), "timeline frame_count")
    if end_frame < start_frame:
        raise ValueError("timeline end_frame must not precede start_frame")
    if frame_count != end_frame - start_frame + 1:
        raise ValueError("timeline frame_count must match the inclusive frame range")
    fps_value = timeline.get("fps")
    if (
        isinstance(fps_value, bool)
        or not isinstance(fps_value, (int, float))
        or not math.isfinite(float(fps_value))
        or float(fps_value) <= 0.0
    ):
        raise ValueError("timeline fps must be finite and positive")
    fps = float(fps_value)

    navigation_route = _navigation_route(recipe, frame_count)

    actor = _object(recipe, "actor", "actor recipe actor")
    armature_name = _nonempty_string(actor.get("armature"), "actor armature")
    raw_mesh_names = actor.get("mesh_objects")
    if not isinstance(raw_mesh_names, list) or not raw_mesh_names:
        raise ValueError("actor mesh_objects must be a nonempty list")
    mesh_object_names = tuple(
        _nonempty_string(value, "actor mesh object name") for value in raw_mesh_names
    )
    if len(set(mesh_object_names)) != len(mesh_object_names):
        raise ValueError("actor mesh_objects must not contain duplicates")
    if armature_name in mesh_object_names:
        raise ValueError("actor armature must be distinct from actor mesh_objects")
    raw_render_only_names = actor.get("render_only_objects", [])
    if not isinstance(raw_render_only_names, list):
        raise ValueError("actor render_only_objects must be a list")
    render_only_object_names = tuple(
        _nonempty_string(value, "actor render-only object name")
        for value in raw_render_only_names
    )
    if len(set(render_only_object_names)) != len(render_only_object_names):
        raise ValueError("actor render_only_objects must not contain duplicates")
    if set(render_only_object_names) & {armature_name, *mesh_object_names}:
        raise ValueError("actor render-only objects must be distinct from actor meshes")

    camera_target = _object(actor, "camera_target", "actor camera_target")
    target_source_object = _nonempty_string(
        camera_target.get("source_object"), "camera target source_object"
    )
    target_source_bone = _nonempty_string(
        camera_target.get("source_bone"), "camera target source_bone"
    )
    if target_source_object != armature_name:
        raise ValueError("camera target source_object must match the actor armature")
    if camera_target.get("coordinate_space") != CAMERA_TARGET_COORDINATE_SPACE:
        raise ValueError("camera target coordinate_space must be 'WORLD'")
    if camera_target.get("sample") != CAMERA_TARGET_SAMPLE:
        raise ValueError("camera target sample must be 'BONE_HEAD'")

    return ActorSceneMetadata(
        start_frame=start_frame,
        end_frame=end_frame,
        frame_count=frame_count,
        fps=fps,
        armature_name=armature_name,
        mesh_object_names=mesh_object_names,
        render_only_object_names=render_only_object_names,
        camera_target_source_object=target_source_object,
        camera_target_source_bone=target_source_bone,
        camera_target_coordinate_space=CAMERA_TARGET_COORDINATE_SPACE,
        camera_target_sample=CAMERA_TARGET_SAMPLE,
        navigation_route=navigation_route,
        recipe=recipe,
        validation=validation,
    )


def load_actor_scene_metadata(
    recipe_path: str | Path,
    validation_path: str | Path,
    scene_path: str | Path,
) -> ActorSceneMetadata:
    """Load and validate one schema-v3 Kimodo actor-scene package.

    This reader intentionally has no Blender dependency. Object and bone
    existence are responsibilities of Blender-facing consumers.
    """

    recipe_path = Path(recipe_path).expanduser().resolve()
    validation_path = Path(validation_path).expanduser().resolve()
    scene_path = Path(scene_path).expanduser().resolve()
    recipe = _json_object(recipe_path, "actor recipe")
    validation = _json_object(validation_path, "actor validation")

    if recipe.get("schema_version") != SCHEMA_VERSION or isinstance(
        recipe.get("schema_version"), bool
    ):
        raise ValueError(f"actor recipe must use schema version {SCHEMA_VERSION}")
    return _actor_scene_metadata_from_recipe(recipe, validation)


def load_multi_actor_scene_metadata(
    recipe_path: str | Path,
    validation_path: str | Path,
    scene_path: str | Path,
) -> MultiActorSceneMetadata:
    """Load and validate one schema-v3 Adam multi-actor scene package.

    ``actor_recipe.json`` keeps the same shared ``generator``/``timeline``
    envelope as the single-actor contract but replaces the singular
    ``"actor"`` key with an ``"actors"`` list. ``actor_validation.json`` is a
    distinct pipeline-level envelope (its own ``schema_version``, not the
    per-actor contract's) validated on its own terms here, not reused from
    :func:`load_actor_scene_metadata`.
    """

    recipe_path = Path(recipe_path).expanduser().resolve()
    validation_path = Path(validation_path).expanduser().resolve()
    scene_path = Path(scene_path).expanduser().resolve()
    recipe = _json_object(recipe_path, "actor recipe")
    validation = _json_object(validation_path, "actor validation")

    if recipe.get("schema_version") != SCHEMA_VERSION or isinstance(
        recipe.get("schema_version"), bool
    ):
        raise ValueError(f"actor recipe must use schema version {SCHEMA_VERSION}")
    generator = _object(recipe, "generator", "actor recipe generator")
    timeline = _object(recipe, "timeline", "actor recipe timeline")

    records = recipe.get("actors")
    if not isinstance(records, list) or not records:
        raise ValueError("multi-actor recipe must contain a nonempty actors list")

    actor_metadata: list[ActorSceneMetadata] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"actor recipe actors[{index}] must be an object")
        actor_metadata.append(
            _actor_scene_metadata_from_recipe(
                {
                    "generator": generator,
                    "timeline": timeline,
                    "actor": _object(record, "actor", f"actor recipe actors[{index}]"),
                    "navigation": _object(
                        record, "navigation", f"actor recipe actors[{index}] navigation"
                    ),
                },
                validation,
            )
        )
    return MultiActorSceneMetadata(actors=tuple(actor_metadata))
