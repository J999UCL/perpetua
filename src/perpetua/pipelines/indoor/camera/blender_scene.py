"""Blender scene opening and immutable camera-planning extraction."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import trimesh

from perpetua.pipelines.indoor.actor.scene import (
    adapt_blender_scene,
    load_tag_mapping,
)
from perpetua.pipelines.indoor.layout_contract import SceneLayout
from perpetua.pipelines.shared.contracts.actor_scene import (
    ActorSceneMetadata,
)

from .config import CameraPlannerConfig
from .scene_inputs import ExtractedCameraScene
from .types import MultiActorMotion, TriangleMesh


def _blender_frame_rate(fps: float) -> tuple[int, float]:
    """Represent a positive rate using Blender's integer fps and fps_base."""

    nominal_fps = int(math.ceil(fps))
    fps_base = nominal_fps / fps
    if nominal_fps > 32767 or not 0.1 <= fps_base <= 120.0:
        raise ValueError(f"frame rate {fps} cannot be represented by Blender")
    return nominal_fps, fps_base


def open_blender_scene(scene_path: str | Path, config: CameraPlannerConfig) -> None:
    """Open one actor scene and establish its requested frame contract."""

    import bpy

    result = bpy.ops.wm.open_mainfile(filepath=str(Path(scene_path)), load_ui=False)
    if result != {"FINISHED"}:
        raise RuntimeError(f"Blender could not open actor scene {scene_path}")
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = _blender_frame_rate(config.fps)
    scene.frame_start = config.start_frame
    scene.frame_end = config.end_frame
    scene.render.resolution_x = config.image_width
    scene.render.resolution_y = config.image_height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0


def _resolve_objects(names: Sequence[str]) -> tuple[Any, ...]:
    import bpy

    missing = [name for name in names if bpy.data.objects.get(name) is None]
    if missing:
        raise ValueError(
            "actor scene is missing objects: " + ", ".join(sorted(missing))
        )
    return tuple(bpy.data.objects[name] for name in names)


def _resolve_actor_armature(metadata: ActorSceneMetadata) -> Any:
    import bpy

    armature = bpy.data.objects.get(metadata.armature_name)
    if armature is None:
        raise ValueError(f"actor armature {metadata.armature_name!r} is missing")
    if armature.type != "ARMATURE":
        raise ValueError(f"actor object {metadata.armature_name!r} is not an armature")
    return armature


def _evaluated_bone_head_world(
    armature: Any,
    bone_name: str,
    depsgraph: Any,
) -> np.ndarray:
    evaluated = armature.evaluated_get(depsgraph)
    bone = evaluated.pose.bones.get(bone_name)
    if bone is None:
        raise ValueError(
            f"actor armature {armature.name!r} has no pose bone {bone_name!r}"
        )
    return np.asarray(evaluated.matrix_world @ bone.head, dtype=np.float64)[:3]


def _evaluated_world_vertices(obj: Any, depsgraph: Any) -> np.ndarray:
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
    try:
        if not mesh.vertices:
            return np.empty((0, 3), dtype=np.float32)
        matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
        local = np.empty((len(mesh.vertices), 4), dtype=np.float64)
        local[:, 3] = 1.0
        for index, vertex in enumerate(mesh.vertices):
            local[index, :3] = vertex.co
        return (local @ matrix.T)[:, :3].astype(np.float32)
    finally:
        evaluated.to_mesh_clear()


def _evaluated_world_mesh(obj: Any, depsgraph: Any) -> tuple[np.ndarray, np.ndarray]:
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
    try:
        mesh.calc_loop_triangles()
        if not mesh.vertices or not mesh.loop_triangles:
            return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32)
        matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
        local = np.empty((len(mesh.vertices), 4), dtype=np.float64)
        local[:, 3] = 1.0
        for index, vertex in enumerate(mesh.vertices):
            local[index, :3] = vertex.co
        vertices = (local @ matrix.T)[:, :3].astype(np.float32)
        faces = np.asarray(
            [triangle.vertices[:] for triangle in mesh.loop_triangles], dtype=np.int32
        )
        return vertices, faces
    finally:
        evaluated.to_mesh_clear()


def _static_triangle_mesh(
    objects: Sequence[Any], depsgraph: Any
) -> TriangleMesh | None:
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    for obj in objects:
        if getattr(obj, "type", None) != "MESH":
            continue
        object_vertices, object_faces = _evaluated_world_mesh(obj, depsgraph)
        if not len(object_faces):
            continue
        vertices.append(object_vertices)
        faces.append(object_faces + offset)
        offset += len(object_vertices)
    if not vertices:
        return None
    return TriangleMesh(np.concatenate(vertices), np.concatenate(faces))


def _is_watertight_faces(faces: np.ndarray) -> bool:
    if len(faces) == 0:
        return False
    edges = np.concatenate(
        (faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]), axis=0
    )
    edges.sort(axis=1)
    _unique, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def _watertight_face_components(faces: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return edge-connected face components that form closed two-manifolds."""

    if len(faces) == 0:
        return ()
    adjacency = trimesh.graph.face_adjacency(faces=faces)
    components = trimesh.graph.connected_components(
        adjacency,
        nodes=np.arange(len(faces), dtype=np.int64),
    )
    return tuple(
        component_faces
        for component in components
        if _is_watertight_faces(
            component_faces := faces[np.asarray(component, dtype=np.int64)]
        )
    )


def _static_obstacle_meshes(
    objects: Sequence[Any], depsgraph: Any
) -> tuple[TriangleMesh | None, TriangleMesh | None]:
    all_vertices: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    solid_vertices: list[np.ndarray] = []
    solid_faces: list[np.ndarray] = []
    all_offset = 0
    solid_offset = 0
    for obj in objects:
        if getattr(obj, "type", None) != "MESH":
            continue
        vertices, faces = _evaluated_world_mesh(obj, depsgraph)
        if not len(faces):
            continue
        all_vertices.append(vertices)
        all_faces.append(faces + all_offset)
        all_offset += len(vertices)
        closed_components = _watertight_face_components(faces)
        if closed_components:
            solid_vertices.append(vertices)
            solid_faces.append(np.concatenate(closed_components) + solid_offset)
            solid_offset += len(vertices)
    all_mesh = (
        None
        if not all_vertices
        else TriangleMesh(np.concatenate(all_vertices), np.concatenate(all_faces))
    )
    solid_mesh = (
        None
        if not solid_vertices
        else TriangleMesh(np.concatenate(solid_vertices), np.concatenate(solid_faces))
    )
    return all_mesh, solid_mesh


def _retained_room_shell_meshes(
    layout: SceneLayout,
    room_ids: Sequence[str],
    depsgraph: Any,
) -> tuple[TriangleMesh, ...]:
    """Resolve authoritative portal-cut room shells retained by Infinigen.

    These meshes live in ``placeholders:room_meshes`` and are intentionally not
    returned by the generic scene adapter.  They are surface collision geometry
    only: adding them to the signed obstacle mesh would mark the room interior
    as solid.
    """

    import bpy

    rooms = {str(room.id): room for room in layout.rooms}
    meshes: list[TriangleMesh] = []
    for room_id in dict.fromkeys(str(value) for value in room_ids):
        room = rooms.get(room_id)
        if room is None:
            raise ValueError(f"invalid_room_collision_shell: unknown room {room_id!r}")
        name = str(room.object_name)
        obj = bpy.data.objects.get(name)
        if obj is None or getattr(obj, "type", None) != "MESH":
            raise ValueError(
                "invalid_room_collision_shell: "
                f"room={room_id!r} object={name!r} is not a mesh"
            )
        vertices, faces = _evaluated_world_mesh(obj, depsgraph)
        valid_indices = bool(
            len(faces)
            and len(vertices)
            and np.all(faces >= 0)
            and np.all(faces < len(vertices))
        )
        if not valid_indices or not np.all(np.isfinite(vertices)):
            raise ValueError(
                "invalid_room_collision_shell: "
                f"room={room_id!r} object={name!r} has invalid geometry"
            )
        triangles = vertices[faces]
        doubled_area = np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
            axis=1,
        )
        faces = faces[doubled_area > 1.0e-10]
        if not len(faces):
            raise ValueError(
                "invalid_room_collision_shell: "
                f"room={room_id!r} object={name!r} has no non-degenerate triangles"
            )
        meshes.append(TriangleMesh(vertices, faces))
    return tuple(meshes)


def _merge_triangle_meshes(meshes: Sequence[TriangleMesh]) -> TriangleMesh:
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    for mesh in meshes:
        vertices.append(mesh.vertices)
        faces.append(mesh.faces + offset)
        offset += len(mesh.vertices)
    return TriangleMesh(np.concatenate(vertices), np.concatenate(faces))


def _actor_frame_bounds(
    actor_objects: Sequence[Any],
    depsgraph: Any,
) -> tuple[np.ndarray, np.ndarray]:
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    for obj in actor_objects:
        vertices = _evaluated_world_vertices(obj, depsgraph)
        if not len(vertices):
            continue
        object_lower = vertices.min(axis=0)
        object_upper = vertices.max(axis=0)
        lower = object_lower if lower is None else np.minimum(lower, object_lower)
        upper = object_upper if upper is None else np.maximum(upper, object_upper)
    if lower is None or upper is None:
        raise ValueError("evaluated actor mesh contains no vertices")
    return lower, upper


def _actor_framing_target(
    root_target: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Use stable root XY and the evaluated body's vertical center for framing."""

    root_target = np.asarray(root_target, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if (
        root_target.shape != (3,)
        or lower.shape != (3,)
        or upper.shape != (3,)
        or not np.all(np.isfinite(root_target))
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(upper < lower)
    ):
        raise ValueError(
            "actor target and bounds must be finite ordered 3D coordinates"
        )
    return np.array(
        (root_target[0], root_target[1], 0.5 * (lower[2] + upper[2])),
        dtype=np.float64,
    )


def extract_camera_scene(
    metadata: ActorSceneMetadata,
    semantic_metadata_path: str | Path,
    config: CameraPlannerConfig,
    *,
    layout: SceneLayout,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    other_actors: tuple[ActorSceneMetadata, ...] = (),
) -> ExtractedCameraScene:
    """Extract one immutable planning snapshot from the active Blender scene.

    Every actor contributes only its evaluated bounds. Actor triangles and
    visibility probes are not part of the SDF-Adam contract.
    """

    if (
        config.start_frame < metadata.start_frame
        or config.end_frame > metadata.end_frame
    ):
        raise ValueError("requested camera frames exceed the actor animation range")
    if not math.isclose(config.fps, metadata.fps, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("camera frame rate must match the actor animation frame rate")

    import bpy

    actor_objects = _resolve_objects(metadata.mesh_object_names)
    armature = _resolve_actor_armature(metadata)
    other_actor_objects = tuple(
        _resolve_objects(other.mesh_object_names) for other in other_actors
    )
    tag_mapping = load_tag_mapping(semantic_metadata_path)
    adapter = adapt_blender_scene(
        bpy.context.scene,
        tag_mapping=tag_mapping,
        dynamic_objects=actor_objects,
    )
    depsgraph = bpy.context.evaluated_depsgraph_get()
    all_support_mesh = _static_triangle_mesh(adapter.support_objects, depsgraph)
    if all_support_mesh is None:
        raise ValueError("camera scene has no support collision triangles")
    all_obstacle_mesh, solid_obstacle_mesh = _static_obstacle_meshes(
        adapter.obstacle_objects, depsgraph
    )
    frames = np.arange(config.start_frame, config.end_frame + 1, dtype=np.int32)
    targets: list[np.ndarray] = []
    bounds_min: list[np.ndarray] = []
    bounds_max: list[np.ndarray] = []
    other_bounds_min: list[list[np.ndarray]] = [[] for _ in other_actor_objects]
    other_bounds_max: list[list[np.ndarray]] = [[] for _ in other_actor_objects]
    for completed, frame in enumerate(frames, start=1):
        bpy.context.scene.frame_set(int(frame))
        depsgraph.update()
        lower, upper = _actor_frame_bounds(actor_objects, depsgraph)
        root_target = _evaluated_bone_head_world(
            armature,
            metadata.camera_target_source_bone,
            depsgraph,
        )
        targets.append(_actor_framing_target(root_target, lower, upper))
        bounds_min.append(lower)
        bounds_max.append(upper)
        for index, objects in enumerate(other_actor_objects):
            other_lower, other_upper = _actor_frame_bounds(objects, depsgraph)
            other_bounds_min[index].append(other_lower)
            other_bounds_max[index].append(other_upper)
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "camera",
                    "phase": "scene extraction",
                    "completed": completed,
                    "total": len(frames),
                    "frame": int(frame),
                }
            )
    target_array = np.asarray(targets, dtype=np.float64)
    actor_room_ids = layout.actor_room_ids(target_array)
    static_parts = [all_support_mesh]
    if all_obstacle_mesh is not None:
        static_parts.append(all_obstacle_mesh)
    static_parts.extend(
        _retained_room_shell_meshes(layout, actor_room_ids, depsgraph)
    )
    static_mesh = _merge_triangle_meshes(static_parts)
    population_bounds_min = np.stack(
        (
            np.asarray(bounds_min, dtype=np.float64),
            *(np.asarray(item, dtype=np.float64) for item in other_bounds_min),
        )
    )
    population_bounds_max = np.stack(
        (
            np.asarray(bounds_max, dtype=np.float64),
            *(np.asarray(item, dtype=np.float64) for item in other_bounds_max),
        )
    )
    actor_population = MultiActorMotion(population_bounds_min, population_bounds_max)
    return ExtractedCameraScene(
        mesh=static_mesh,
        obstacle_mesh=solid_obstacle_mesh,
        frames=frames,
        actor_population=actor_population,
        layout=layout,
        actor_room_ids=actor_room_ids,
        actor_navigation_rooms=tuple(
            actor.navigation_route.rooms for actor in (metadata, *other_actors)
        ),
    )
