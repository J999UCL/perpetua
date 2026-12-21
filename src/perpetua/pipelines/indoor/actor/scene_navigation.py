# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Lazy Blender navigation compilation for adapted procedural scenes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .scene_contracts import (
    InfinigenSceneAdapter,
    SceneAdaptationError,
)
from .scene_discovery import _triangulate_polygon

__all__: list[str] = []


@dataclass
class _CompiledNavigationScene:
    support_bvh: Any
    support_minimum: Any
    support_maximum: Any
    face_semantics: tuple[frozenset[str], ...]
    environment_manager: Any | None
    support_manager: Any
    obstacle_names: dict[str, str]
    _probe_managers: dict[tuple[float, float, float], Any] = field(
        default_factory=dict,
        repr=False,
    )

    def obstacle_probe(self, center: Any, size: Any) -> bool:
        if self.environment_manager is None:
            return False

        import numpy as np
        import trimesh

        key = tuple(float(value) for value in size)
        probe = self._probe_managers.get(key)
        if probe is None:
            probe = trimesh.collision.CollisionManager()
            probe.add_object("__navigation_probe__", trimesh.creation.box(extents=size))
            self._probe_managers[key] = probe
        transform = np.eye(4)
        transform[:3, 3] = center
        probe.set_transform("__navigation_probe__", transform)
        return bool(self.environment_manager.in_collision_other(probe))

    def obstacle_names_probe(self, center: Any, size: Any) -> frozenset[str]:
        if self.environment_manager is None:
            return frozenset()

        import numpy as np
        import trimesh

        key = tuple(float(value) for value in size)
        probe = self._probe_managers.get(key)
        if probe is None:
            probe = trimesh.collision.CollisionManager()
            probe.add_object("__navigation_probe__", trimesh.creation.box(extents=size))
            self._probe_managers[key] = probe
        transform = np.eye(4)
        transform[:3, 3] = center
        probe.set_transform("__navigation_probe__", transform)
        _collides, pairs = self.environment_manager.in_collision_other(
            probe,
            return_names=True,
        )
        keys = {
            name for pair in pairs for name in pair if name != "__navigation_probe__"
        }
        return frozenset(self.obstacle_names[name] for name in keys)


def _compile_navigation_scene(
    adapter: InfinigenSceneAdapter,
) -> _CompiledNavigationScene:
    """Evaluate immutable support and collision geometry exactly once."""

    import bpy
    import numpy as np
    import trimesh
    from mathutils.bvhtree import BVHTree

    from perpetua.pipelines.shared.kimodo.validation import (
        build_static_collision_manager,
        evaluated_object_mesh,
    )

    depsgraph = bpy.context.evaluated_depsgraph_get()
    vertices: list[Any] = []
    polygons: list[tuple[int, ...]] = []
    face_semantics: list[frozenset[str]] = []
    labels = frozenset({adapter.support_semantic})
    for obj in adapter.support_objects:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh(
            preserve_all_data_layers=False,
            depsgraph=depsgraph,
        )
        if mesh is None:
            raise SceneAdaptationError(
                f"support object {obj.name!r} did not evaluate to a mesh"
            )
        try:
            offset = len(vertices)
            vertices.extend(
                evaluated.matrix_world @ vertex.co for vertex in mesh.vertices
            )
            for polygon in mesh.polygons:
                polygons.append(tuple(offset + index for index in polygon.vertices))
                face_semantics.append(labels)
        finally:
            evaluated.to_mesh_clear()
    if not vertices or not polygons:
        raise SceneAdaptationError("the declared support geometry is empty")

    support_bvh = BVHTree.FromPolygons(vertices, polygons, all_triangles=False)
    vertex_array = np.asarray(vertices, dtype=float)

    collision_meshes = {}
    obstacle_names = {}
    for index, obj in enumerate(adapter.obstacle_objects):
        mesh = evaluated_object_mesh(obj, depsgraph)
        if mesh is not None:
            key = f"{obj.name}.{index}"
            collision_meshes[key] = mesh
            obstacle_names[key] = str(obj.name)
    manager = (
        build_static_collision_manager(collision_meshes) if collision_meshes else None
    )
    support_manager = build_static_collision_manager(
        {
            "support_surface": trimesh.Trimesh(
                vertices=vertex_array,
                faces=np.asarray(
                    [
                        triangle
                        for polygon in polygons
                        for triangle in _triangulate_polygon(polygon)
                    ],
                    dtype=np.int64,
                ),
                process=False,
            )
        }
    )
    return _CompiledNavigationScene(
        support_bvh=support_bvh,
        support_minimum=vertex_array.min(axis=0),
        support_maximum=vertex_array.max(axis=0),
        face_semantics=tuple(face_semantics),
        environment_manager=manager,
        support_manager=support_manager,
        obstacle_names=obstacle_names,
    )


def _build_navigation_from_compilation(
    compilation: _CompiledNavigationScene,
    config: Any,
    *,
    bounds: Any | None,
    max_layers: int,
) -> Any:
    import numpy as np
    from mathutils import Vector

    from .navigation_sampling import SamplingBounds, sample_bvh_navigation

    if bounds is None:
        minimum = np.array(compilation.support_minimum, copy=True)
        maximum = np.array(compilation.support_maximum, copy=True)
        minimum[2] -= max(float(config.max_step_height), 0.25)
        maximum[2] += float(config.minimum_headroom) + 0.25
        bounds = SamplingBounds(minimum, maximum)

    build = sample_bvh_navigation(
        compilation.support_bvh,
        bounds,
        config,
        face_classifier=lambda face: (compilation.face_semantics[face], False),
        obstacle_probe=(
            compilation.obstacle_probe
            if compilation.environment_manager is not None
            else None
        ),
        max_layers=max_layers,
        vector_factory=Vector,
    )

    def exact_support_height(x: float, y: float, reference_z: float) -> float:
        origin = np.array((x, y, bounds.maximum[2]), dtype=float)
        direction = Vector((0.0, 0.0, -1.0))
        candidates: list[float] = []
        for _ in range(max_layers * 4):
            remaining = float(origin[2] - bounds.minimum[2])
            if remaining <= 0.0:
                break
            location, normal, face_index, _distance = compilation.support_bvh.ray_cast(
                Vector(origin), direction, remaining
            )
            if location is None or normal is None or face_index is None:
                break
            if float(normal.z) >= math.cos(
                math.radians(float(config.max_slope_degrees))
            ):
                candidates.append(float(location.z))
            origin[2] = float(location.z) - 1e-5
        if not candidates:
            return float("nan")
        return min(candidates, key=lambda value: abs(value - reference_z))

    return type(build)(
        build.bounds,
        build.samples,
        build.grid,
        compilation.environment_manager,
        exact_support_height,
        compilation.support_manager,
        compilation.obstacle_probe,
        compilation.obstacle_names_probe,
    )
