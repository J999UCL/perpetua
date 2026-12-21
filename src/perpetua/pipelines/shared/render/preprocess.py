"""One-time, conservative preparation for an animated Cycles render."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

from perpetua.pipelines.shared.contracts.actor_scene import (
    ActorSceneMetadata,
    load_actor_scene_metadata,
    load_multi_actor_scene_metadata,
)

from .animation import animation_reason as _animation_reason
from .blender_scene import (
    aabb_intersects_frustum,
    object_is_static_preprocess_eligible,
)
from .config import RenderConfig
from .metadata import atomic_write_json


def _collection_names(obj: Any) -> tuple[str, ...]:
    return tuple(str(collection.name) for collection in obj.users_collection)


def _eligible_meshes(
    actor_names: tuple[str, ...], camera_names: tuple[str, ...]
) -> list[Any]:
    protected = frozenset((*actor_names, *camera_names))
    result = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.name in protected:
            continue
        if _animation_reason(obj, protected) is None:
            result.append(obj)
    return result


def _object_record(obj: Any, reason: str | None = None) -> dict[str, Any]:
    animation_data = obj.animation_data
    record = {
        "name": str(obj.name),
        "type": str(obj.type),
        "collections": list(_collection_names(obj)),
        "modifier_types": [str(modifier.type) for modifier in obj.modifiers],
        "has_animation": animation_data is not None,
        "has_drivers": bool(animation_data and animation_data.drivers),
        "has_constraints": bool(obj.constraints),
        "has_shape_keys": getattr(obj.data, "shape_keys", None) is not None,
    }
    if reason is not None:
        record["reason"] = reason
    return record


def _frustum_planes(camera: Any) -> tuple[tuple[np.ndarray, float], ...]:
    scene = bpy.context.scene
    local_corners = tuple(
        Vector(point) for point in camera.data.view_frame(scene=scene)
    )
    near = float(camera.data.clip_start)
    far = float(camera.data.clip_end)
    if near <= 0.0 or far <= near:
        raise ValueError(f"camera {camera.name!r} has invalid clipping planes")

    def ring(distance: float) -> tuple[Vector, ...]:
        return tuple(
            camera.matrix_world @ (corner * (distance / -corner.z))
            for corner in local_corners
        )

    near_ring = ring(near)
    far_ring = ring(far)
    inside = camera.matrix_world @ Vector((0.0, 0.0, -(near + far) * 0.5))

    def plane(a: Vector, b: Vector, c: Vector) -> tuple[np.ndarray, float]:
        normal = (b - a).cross(c - a).normalized()
        offset = -normal.dot(a)
        if normal.dot(inside) + offset < 0.0:
            normal.negate()
            offset = -offset
        return np.asarray(normal, dtype=np.float64), float(offset)

    return (
        plane(near_ring[0], near_ring[1], near_ring[2]),
        plane(far_ring[2], far_ring[1], far_ring[0]),
        *(
            plane(near_ring[index], near_ring[(index + 1) % 4], far_ring[index])
            for index in range(4)
        ),
    )


def _world_aabb(
    obj: Any, margin: float
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    points = np.asarray(
        [obj.matrix_world @ Vector(corner) for corner in obj.bound_box],
        dtype=np.float64,
    )
    return (
        tuple((points.min(axis=0) - margin).tolist()),
        tuple((points.max(axis=0) + margin).tolist()),
    )


@dataclass
class RenderPreprocessor:
    config: RenderConfig
    actor_meshes: tuple[tuple[int, str], ...] = field(default_factory=tuple)
    static_mesh_names: tuple[str, ...] = field(default_factory=tuple)
    culled: tuple[Any, ...] = field(default_factory=tuple)
    original_hide_render: dict[str, bool] = field(default_factory=dict)

    @contextmanager
    def global_culling(self) -> Iterator[None]:
        for obj in self.culled:
            obj.hide_render = True
        try:
            yield
        finally:
            for obj in self.culled:
                obj.hide_render = self.original_hide_render[obj.name]


def _cull_globally(
    config: RenderConfig,
    candidates: list[Any],
    cameras: tuple[Any, ...],
) -> tuple[tuple[Any, ...], dict[str, bool]]:
    if config.static_culling == "off":
        return (), {}
    scene = bpy.context.scene
    original_frame = int(scene.frame_current)
    original_hidden = {obj.name: bool(obj.hide_render) for obj in candidates}
    visible = set()
    try:
        for frame in range(config.start_frame, config.end_frame + 1):
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            for camera in cameras:
                planes = _frustum_planes(camera)
                for obj in candidates:
                    if obj.name in visible:
                        continue
                    lower, upper = _world_aabb(obj, config.culling_margin_m)
                    if aabb_intersects_frustum(lower, upper, planes):
                        visible.add(obj.name)
    finally:
        scene.frame_set(original_frame)
        bpy.context.view_layer.update()
    culled = tuple(
        obj
        for obj in candidates
        if not original_hidden[obj.name] and obj.name not in visible
    )
    return culled, original_hidden


def _actor_metadata(config: RenderConfig) -> tuple[ActorSceneMetadata, ...]:
    if config.actor_recipe_path is None:
        return ()
    assert config.actor_validation_path is not None
    document = json.loads(config.actor_recipe_path.read_text(encoding="utf-8"))
    loader = (
        load_multi_actor_scene_metadata
        if isinstance(document.get("actors"), list)
        else load_actor_scene_metadata
    )
    metadata = loader(
        config.actor_recipe_path,
        config.actor_validation_path,
        config.scene_path,
    )
    return metadata.actors if hasattr(metadata, "actors") else (metadata,)


def preprocess_scene(config: RenderConfig) -> RenderPreprocessor:
    """Prepare one opened scene once and write auditable optimisation metadata."""

    scene = bpy.context.scene
    scene.render.use_persistent_data = config.persistent_data
    metadata = _actor_metadata(config)
    actor_names = tuple(
        name
        for actor in metadata
        for name in (
            actor.armature_name,
            *actor.mesh_object_names,
            *actor.render_only_object_names,
        )
    )
    actor_meshes = tuple(
        (actor_index, name)
        for actor_index, actor in enumerate(metadata)
        for name in actor.mesh_object_names
    )
    cameras = tuple(bpy.data.objects[name] for name in config.camera_names)
    static = _eligible_meshes(actor_names, config.camera_names)
    started = time.perf_counter()
    cull_candidates = [
        obj
        for obj in static
        if object_is_static_preprocess_eligible(
            obj,
            collection_names=_collection_names(obj),
            actor_names=actor_names,
            camera_names=config.camera_names,
        )
    ]
    if config.static_preprocess:
        culled, original_hidden = _cull_globally(
            config, cull_candidates, cameras
        )
    else:
        culled, original_hidden = (), {}
    document = {
        "persistent_data": config.persistent_data,
        "static_preprocess": config.static_preprocess,
        "static_culling": config.static_culling,
        "culling_margin_m": config.culling_margin_m,
        "actor_names": list(actor_names),
        "static_mesh_count": len(static),
        "static_meshes": [_object_record(obj) for obj in static],
        "cull_candidates": [obj.name for obj in cull_candidates],
        "culled_globally": [obj.name for obj in culled],
        "seconds": time.perf_counter() - started,
    }
    atomic_write_json(config.output_root / "render_preprocess.json", document)
    return RenderPreprocessor(
        config=config,
        actor_meshes=actor_meshes,
        static_mesh_names=tuple(obj.name for obj in static),
        culled=culled,
        original_hide_render=original_hidden,
    )


__all__ = ["RenderPreprocessor", "preprocess_scene"]
