# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Blender attachment and evaluation backend for global point tracking.

``bpy`` and ``mathutils`` stay behind function boundaries so importing this
module does not require a Blender Python environment.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from perpetua.pipelines.shared.contracts.actor_scene import (
    load_actor_scene_metadata,
    load_multi_actor_scene_metadata,
)
from perpetua.pipelines.shared.tracking.candidates import (
    sample_triangle_surface,
)
from perpetua.pipelines.shared.tracking.scalp_sampling import (
    actor_sampling_faces,
)
from perpetua.pipelines.shared.tracking.types import (
    DescriptorKind,
    DescriptorTable,
    PointCategory,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

__all__ = [
    "UnsupportedGeometryWarning",
    "attach_rendered_points",
    "assert_open_scene",
    "classify_attachment_kind",
    "evaluate_descriptors",
    "evaluate_world_mesh",
    "load_actor_mesh_names",
    "load_actor_render_only_object_names",
    "open_scene",
    "sample_actor_descriptors",
]


class UnsupportedGeometryWarning(UserWarning):
    """Warning emitted when rendered points cannot be attached faithfully."""


_TOPOLOGY_MODIFIERS = frozenset(
    {
        "ARRAY",
        "BEVEL",
        "BOOLEAN",
        "BUILD",
        "DECIMATE",
        "EDGE_SPLIT",
        "EXPLODE",
        "FLUID",
        "MASK",
        "MESH_TO_VOLUME",
        "MIRROR",
        "MULTIRES",
        "NODES",
        "OCEAN",
        "PARTICLE_INSTANCE",
        "PARTICLE_SYSTEM",
        "REMESH",
        "SCREW",
        "SKIN",
        "SOLIDIFY",
        "SUBSURF",
        "TRIANGULATE",
        "VOLUME_TO_MESH",
        "WELD",
        "WIREFRAME",
    }
)

_INTRINSIC_TIME_TOPOLOGY_MODIFIERS = frozenset(
    {
        "BUILD",
        "EXPLODE",
        "FLUID",
        "OCEAN",
        "PARTICLE_INSTANCE",
        "PARTICLE_SYSTEM",
    }
)


def _integer(value: object, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _point_array(value: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (point_count, 3)")
    if array.dtype.kind not in "fiu":
        raise TypeError(f"{name} must contain real numbers")
    result = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _name_tuple(values: Sequence[str], name: str) -> tuple[str, ...]:
    result = tuple(values)
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{name} must contain non-empty strings")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def _require_scene_meshes(names: Sequence[str]) -> tuple[str, ...]:
    import bpy

    result = _name_tuple(names, "actor mesh object names")
    for name in result:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"scene is missing actor mesh object {name!r}")
        if obj.type != "MESH":
            raise ValueError(f"actor object {name!r} is not a mesh")
    return result


def _empty_descriptors() -> DescriptorTable:
    return DescriptorTable(
        kinds=np.empty(0, dtype=np.uint8),
        categories=np.empty(0, dtype=np.uint8),
        object_names=np.empty(0, dtype=np.str_),
        positions=np.empty((0, 3), dtype=np.float64),
        face_indices=np.empty(0, dtype=np.int64),
        triangle_vertices=np.empty((0, 3), dtype=np.int64),
        barycentric=np.empty((0, 3), dtype=np.float64),
        source_views=np.empty(0, dtype=np.int32),
        source_frames=np.empty(0, dtype=np.int32),
        source_pixels_xy=np.empty((0, 2), dtype=np.float64),
    )


def _descriptor_table(rows: list[dict[str, Any]]) -> DescriptorTable:
    if not rows:
        return _empty_descriptors()
    return DescriptorTable(
        kinds=np.asarray([row["kind"] for row in rows], dtype=np.uint8),
        categories=np.asarray([row["category"] for row in rows], dtype=np.uint8),
        object_names=np.asarray([row["object_name"] for row in rows], dtype=np.str_),
        positions=np.asarray([row["position"] for row in rows], dtype=np.float64),
        face_indices=np.asarray([row["face_index"] for row in rows], dtype=np.int64),
        triangle_vertices=np.asarray(
            [row["triangle_vertices"] for row in rows], dtype=np.int64
        ),
        barycentric=np.asarray([row["barycentric"] for row in rows], dtype=np.float64),
        source_views=np.asarray([row["source_view"] for row in rows], dtype=np.int32),
        source_frames=np.asarray([row["source_frame"] for row in rows], dtype=np.int32),
        source_pixels_xy=np.asarray(
            [row["source_pixel_xy"] for row in rows], dtype=np.float64
        ),
    )


def _actor_metadata(recipe_path: str | Path):
    import json

    import bpy

    recipe_path = Path(recipe_path).expanduser().resolve()
    scene_path = bpy.data.filepath
    if not scene_path:
        raise ValueError("no actor scene is open in Blender")
    document = json.loads(recipe_path.read_text(encoding="utf-8"))
    loader = (
        load_multi_actor_scene_metadata
        if isinstance(document.get("actors"), list)
        else load_actor_scene_metadata
    )
    metadata = loader(
        recipe_path,
        recipe_path.with_name("actor_validation.json"),
        scene_path,
    )
    return metadata.actors if hasattr(metadata, "actors") else (metadata,)


def load_actor_mesh_names(recipe_path: str | Path) -> tuple[str, ...]:
    """Validate the actor contract and resolve every declared actor mesh."""

    names = tuple(
        name
        for metadata in _actor_metadata(recipe_path)
        for name in metadata.mesh_object_names
    )
    return _require_scene_meshes(names)


def load_actor_render_only_object_names(recipe_path: str | Path) -> tuple[str, ...]:
    """Resolve render-only actor occluders that must never become anchors."""

    import bpy

    names = tuple(
        name
        for metadata in _actor_metadata(recipe_path)
        for name in metadata.render_only_object_names
    )
    for name in names:
        if bpy.data.objects.get(name) is None:
            raise ValueError(f"scene is missing render-only actor object {name!r}")
    return names


def open_scene(path: str | Path) -> None:
    """Open one accepted actor-pipeline ``.blend`` file without loading its UI."""

    scene_path = Path(path).expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    if scene_path.suffix.lower() != ".blend":
        raise ValueError("scene path must name a .blend file")

    import bpy

    result = bpy.ops.wm.open_mainfile(filepath=str(scene_path), load_ui=False)
    if result != {"FINISHED"}:
        raise RuntimeError(f"Blender could not open scene {scene_path}")


def assert_open_scene(path: str | Path) -> None:
    """Require ``path`` to be the scene already loaded in Blender."""

    import bpy

    expected = Path(path).expanduser().resolve()
    current = Path(bpy.data.filepath).expanduser().resolve()
    if current != expected:
        raise RuntimeError(
            f"expected Blender scene {expected} to remain open; found {current}"
        )


@contextmanager
def _evaluated_frame(frame: int):
    import bpy

    frame = _integer(frame, "frame")
    scene = bpy.context.scene
    original_frame = scene.frame_current
    original_subframe = scene.frame_subframe
    try:
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        yield scene, depsgraph
    finally:
        scene.frame_set(original_frame, subframe=original_subframe)


def evaluate_world_mesh(
    obj: Any, depsgraph: Any | None = None
) -> tuple[FloatArray, IntArray]:
    """Return evaluated world vertices and loop triangles for one mesh object.

    The temporary mesh owned by the evaluated object is cleared on every path
    after a successful ``to_mesh`` call.
    """

    if getattr(obj, "type", None) != "MESH":
        name = getattr(obj, "name", "<unnamed>")
        raise ValueError(f"object {name!r} is not a mesh")
    if depsgraph is None:
        import bpy

        depsgraph = bpy.context.evaluated_depsgraph_get()

    from perpetua.pipelines.shared.kimodo.validation import (
        evaluated_object_mesh,
    )

    mesh = evaluated_object_mesh(obj, depsgraph)
    if mesh is None:
        raise ValueError(f"object {obj.name!r} evaluated to an empty mesh")
    return (
        np.array(mesh.vertices, dtype=np.float64, copy=True),
        np.array(mesh.faces, dtype=np.int64, copy=True),
    )


def classify_attachment_kind(
    *,
    is_actor: bool,
    transform_animated: bool,
    deforming: bool,
    topology_changes: bool,
) -> DescriptorKind | None:
    """Choose the only faithful descriptor kind from pure motion facts.

    ``None`` means that no supported descriptor can represent the geometry.
    """

    for value, name in (
        (is_actor, "is_actor"),
        (transform_animated, "transform_animated"),
        (deforming, "deforming"),
        (topology_changes, "topology_changes"),
    ):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be a boolean")
    if topology_changes:
        return None
    if is_actor or deforming:
        return DescriptorKind.BARYCENTRIC
    if transform_animated:
        return DescriptorKind.OBJECT_LOCAL
    return DescriptorKind.WORLD


def _animation_curves(data: Any) -> tuple[Any, ...]:
    animation_data = getattr(data, "animation_data", None)
    if animation_data is None:
        return ()
    curves = list(getattr(animation_data, "drivers", ()))
    action = getattr(animation_data, "action", None)
    if action is not None:
        curves.extend(getattr(action, "fcurves", ()))
    for track in getattr(animation_data, "nla_tracks", ()):
        for strip in getattr(track, "strips", ()):
            action = getattr(strip, "action", None)
            if action is not None:
                curves.extend(getattr(action, "fcurves", ()))
    return tuple(curves)


def _has_animation(data: Any) -> bool:
    return bool(_animation_curves(data))


def _transform_animated(obj: Any) -> bool:
    current = obj
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if (
            _has_animation(current)
            or bool(getattr(current, "constraints", ()))
            or getattr(current, "rigid_body", None) is not None
        ):
            return True
        current = getattr(current, "parent", None)
    return False


def _active_modifiers(obj: Any) -> tuple[Any, ...]:
    return tuple(
        modifier
        for modifier in getattr(obj, "modifiers", ())
        if getattr(modifier, "show_viewport", True)
    )


def _modifier_is_animated(obj: Any, modifier: Any) -> bool:
    prefix = f'modifiers["{modifier.name}"]'
    return any(
        str(getattr(curve, "data_path", "")).startswith(prefix)
        for curve in _animation_curves(obj)
    )


def _node_tree_uses_time(node_tree: Any) -> bool:
    if node_tree is None:
        return False
    if _has_animation(node_tree):
        return True
    return any(
        getattr(node, "bl_idname", "") == "GeometryNodeInputSceneTime"
        for node in getattr(node_tree, "nodes", ())
    )


def _topology_changes(obj: Any) -> bool:
    for modifier in _active_modifiers(obj):
        modifier_type = getattr(modifier, "type", "")
        if modifier_type in _INTRINSIC_TIME_TOPOLOGY_MODIFIERS:
            return True
        if modifier_type in _TOPOLOGY_MODIFIERS and _modifier_is_animated(
            obj, modifier
        ):
            return True
        if modifier_type == "NODES" and _node_tree_uses_time(
            getattr(modifier, "node_group", None)
        ):
            return True
    return False


def _deforming(obj: Any) -> bool:
    shape_keys = getattr(getattr(obj, "data", None), "shape_keys", None)
    if shape_keys is not None and len(getattr(shape_keys, "key_blocks", ())) > 1:
        return True
    # Any evaluated modifier may depend on animated external objects, drivers,
    # or nested node groups. Treating its output as static can silently freeze
    # geometry, so every modified mesh uses an evaluated surface attachment.
    return bool(_active_modifiers(obj))


def _instanced_source_names(depsgraph: Any) -> frozenset[str]:
    names: set[str] = set()
    for instance in getattr(depsgraph, "object_instances", ()):
        if not getattr(instance, "is_instance", False):
            continue
        for value in (
            getattr(instance, "object", None),
            getattr(instance, "instance_object", None),
        ):
            original = getattr(value, "original", value)
            name = getattr(original, "name", None)
            if isinstance(name, str) and name:
                names.add(name)
    return frozenset(names)


def _same_topology(first: IntArray, second: IntArray) -> bool:
    return first.shape == second.shape and np.array_equal(first, second)


def _barycentric_attachment(
    point: FloatArray,
    vertices: FloatArray,
    triangles: IntArray,
    bvh: Any | None = None,
) -> tuple[int, IntArray, FloatArray]:
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.geometry import barycentric_transform

    if bvh is None:
        bvh = BVHTree.FromPolygons(
            [Vector(vertex) for vertex in vertices],
            [tuple(int(index) for index in triangle) for triangle in triangles],
            all_triangles=True,
        )
    nearest = bvh.find_nearest(Vector(point))
    if nearest is None or nearest[0] is None or nearest[2] is None:
        raise ValueError("evaluated mesh has no nearest triangle")
    location, _normal, face_index, _distance = nearest
    triangle_vertices = triangles[int(face_index)]
    corner_a, corner_b, corner_c = (
        Vector(vertices[index]) for index in triangle_vertices
    )
    weights = barycentric_transform(
        location,
        corner_a,
        corner_b,
        corner_c,
        Vector((1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
    )
    barycentric = np.asarray(weights, dtype=np.float64)
    total = barycentric.sum()
    if not np.all(np.isfinite(barycentric)) or not np.isfinite(total) or total == 0:
        raise ValueError("evaluated mesh produced invalid barycentric coordinates")
    barycentric /= total
    return int(face_index), triangle_vertices.copy(), barycentric


def _resolved_mesh_objects(names: Sequence[str]) -> tuple[Any, ...]:
    import bpy

    objects = []
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"scene is missing mesh object {name!r}")
        if obj.type != "MESH":
            raise ValueError(f"object {name!r} is not a mesh")
        objects.append(obj)
    return tuple(objects)


def sample_actor_descriptors(
    actor_names: Sequence[str],
    frame: int,
    count: int,
    seed: int,
) -> DescriptorTable:
    """Area-weight actor surfaces, excluding the fixed SMPL-X scalp region."""

    actor_names = _name_tuple(actor_names, "actor_names")
    if not actor_names:
        raise ValueError("actor_names must contain at least one object")
    frame = _integer(frame, "frame")
    count = _integer(count, "count", minimum=0)
    seed = _integer(seed, "seed", minimum=0)
    actor_objects = _resolved_mesh_objects(actor_names)
    if count == 0:
        return _empty_descriptors()

    with _evaluated_frame(frame) as (_scene, depsgraph):
        parts = [evaluate_world_mesh(obj, depsgraph) for obj in actor_objects]

    vertices = []
    triangles = []
    vertex_offset = 0
    face_ends = []
    source_faces = []
    face_total = 0
    for part_vertices, part_triangles in parts:
        faces = actor_sampling_faces(len(part_vertices), part_triangles)
        source_faces.append(faces)
        vertices.append(part_vertices)
        triangles.append(part_triangles[faces] + vertex_offset)
        vertex_offset += len(part_vertices)
        face_total += len(faces)
        face_ends.append(face_total)
    excluded = sum(len(part[1]) - len(faces) for part, faces in zip(parts, source_faces))
    print(f"tracking: excluded {excluded} scalp faces from actor sampling", flush=True)
    combined_vertices = np.concatenate(vertices)
    combined_triangles = np.concatenate(triangles)
    sampled_faces, barycentric = sample_triangle_surface(
        combined_vertices,
        combined_triangles,
        count,
        seed=seed,
    )

    object_indices = np.searchsorted(
        np.asarray(face_ends, dtype=np.int64), sampled_faces, side="right"
    )
    face_starts = np.asarray((0, *face_ends[:-1]), dtype=np.int64)
    rows = []
    for sample_index, (global_face, object_index) in enumerate(
        zip(sampled_faces, object_indices, strict=True)
    ):
        local_face = int(source_faces[object_index][global_face - face_starts[object_index]])
        rows.append(
            {
                "kind": DescriptorKind.BARYCENTRIC,
                "category": PointCategory.ACTOR,
                "object_name": actor_names[object_index],
                "position": np.zeros(3),
                "face_index": local_face,
                "triangle_vertices": parts[object_index][1][local_face],
                "barycentric": barycentric[sample_index],
                "source_view": -1,
                "source_frame": frame,
                "source_pixel_xy": np.full(2, -1.0),
            }
        )
    return _descriptor_table(rows)


def attach_rendered_points(
    world_points: ArrayLike,
    object_names: Sequence[str],
    source_view: int,
    source_frame: int,
    source_pixels_xy: ArrayLike,
    actor_names: Sequence[str],
    *,
    reference_frame: int,
) -> DescriptorTable:
    """Attach rendered surface points, excluding unsupported dynamic topology.

    Unsupported points are omitted and reported with
    :class:`UnsupportedGeometryWarning`; they are never converted to a less
    faithful descriptor kind.
    """

    import bpy

    points = _point_array(world_points, "world_points")
    names = tuple(object_names)
    if len(names) != len(points) or any(
        not isinstance(name, str) or not name for name in names
    ):
        raise ValueError("object_names must contain one non-empty name per point")
    source_view = _integer(source_view, "source_view", minimum=0)
    source_frame = _integer(source_frame, "source_frame")
    pixels = np.asarray(source_pixels_xy)
    if pixels.shape != (len(points), 2):
        raise ValueError("source_pixels_xy must have shape (point_count, 2)")
    if pixels.dtype.kind not in "fiu":
        raise TypeError("source_pixels_xy must contain real numbers")
    pixels = np.asarray(pixels, dtype=np.float64)
    if not np.all(np.isfinite(pixels)):
        raise ValueError("source_pixels_xy must contain only finite values")
    actor_names = frozenset(_name_tuple(actor_names, "actor_names"))
    reference_frame = _integer(reference_frame, "reference_frame")

    unique_objects: dict[str, Any] = {}
    for name in dict.fromkeys(names):
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"scene is missing rendered object {name!r}")
        unique_objects[name] = obj

    source_meshes: dict[str, tuple[FloatArray, IntArray]] = {}
    source_bvhs: dict[str, Any] = {}
    reference_topologies: dict[str, IntArray] = {}
    evaluated_matrices: dict[str, FloatArray] = {}
    kinds: dict[str, DescriptorKind | None] = {}
    reasons: dict[str, str] = {}

    with _evaluated_frame(source_frame) as (_scene, depsgraph):
        instanced_names = _instanced_source_names(depsgraph)
        for name, obj in unique_objects.items():
            if getattr(obj, "type", None) != "MESH":
                kinds[name] = None
                reasons[name] = (
                    f"object type {getattr(obj, 'type', None)!r} is unsupported"
                )
                continue
            if name in instanced_names:
                kinds[name] = None
                reasons[name] = (
                    "object is rendered through one or more non-realized instances"
                )
                continue
            topology_changes = _topology_changes(obj)
            kind = classify_attachment_kind(
                is_actor=name in actor_names,
                transform_animated=_transform_animated(obj),
                deforming=_deforming(obj),
                topology_changes=topology_changes,
            )
            kinds[name] = kind
            if kind is None:
                reasons[name] = "object has time-dependent topology"
                continue
            evaluated = obj.evaluated_get(depsgraph)
            evaluated_matrices[name] = np.asarray(
                evaluated.matrix_world, dtype=np.float64
            )
            source_meshes[name] = evaluate_world_mesh(obj, depsgraph)

    barycentric_names = tuple(
        name for name, kind in kinds.items() if kind == DescriptorKind.BARYCENTRIC
    )
    if barycentric_names:
        if reference_frame == source_frame:
            reference_topologies = {
                name: source_meshes[name][1] for name in barycentric_names
            }
        else:
            with _evaluated_frame(reference_frame) as (_scene, depsgraph):
                for name in barycentric_names:
                    _vertices, triangles = evaluate_world_mesh(
                        unique_objects[name], depsgraph
                    )
                    reference_topologies[name] = triangles
        for name in barycentric_names:
            if not _same_topology(reference_topologies[name], source_meshes[name][1]):
                kinds[name] = None
                reasons[name] = (
                    f"evaluated loop-triangle topology differs between frame "
                    f"{reference_frame} and source frame {source_frame}"
                )

    rows: list[dict[str, Any]] = []
    unsupported: Counter[tuple[str, str]] = Counter()
    for point, name, pixel in zip(points, names, pixels, strict=True):
        kind = kinds[name]
        if kind is None:
            unsupported[(name, reasons[name])] += 1
            continue
        category = (
            PointCategory.ACTOR
            if name in actor_names
            else (
                PointCategory.SCENE
                if kind == DescriptorKind.WORLD
                else PointCategory.DYNAMIC_OBJECT
            )
        )
        position = point.copy()
        face_index = -1
        triangle_vertices = np.full(3, -1, dtype=np.int64)
        barycentric = np.zeros(3, dtype=np.float64)
        if kind == DescriptorKind.OBJECT_LOCAL:
            inverse = np.linalg.inv(evaluated_matrices[name])
            position = (np.append(point, 1.0) @ inverse.T)[:3]
        elif kind == DescriptorKind.BARYCENTRIC:
            if name not in source_bvhs:
                from mathutils import Vector
                from mathutils.bvhtree import BVHTree

                vertices, triangles = source_meshes[name]
                source_bvhs[name] = BVHTree.FromPolygons(
                    [Vector(vertex) for vertex in vertices],
                    [
                        tuple(int(vertex) for vertex in triangle)
                        for triangle in triangles
                    ],
                    all_triangles=True,
                )
            try:
                face_index, triangle_vertices, barycentric = _barycentric_attachment(
                    point,
                    *source_meshes[name],
                    source_bvhs[name],
                )
            except ValueError as exc:
                unsupported[(name, str(exc))] += 1
                continue
            position = np.zeros(3, dtype=np.float64)
        rows.append(
            {
                "kind": kind,
                "category": category,
                "object_name": name,
                "position": position,
                "face_index": face_index,
                "triangle_vertices": triangle_vertices,
                "barycentric": barycentric,
                "source_view": source_view,
                "source_frame": source_frame,
                "source_pixel_xy": pixel,
            }
        )

    if unsupported:
        warnings.warn(
            "excluded rendered points on unsupported geometry: "
            + "; ".join(
                f"{name!r}: {count} ({reason})"
                for (name, reason), count in unsupported.items()
            ),
            UnsupportedGeometryWarning,
            stacklevel=2,
        )
    return _descriptor_table(rows)


def evaluate_descriptors(
    table: DescriptorTable,
    frame: int,
) -> tuple[FloatArray, NDArray[np.str_]]:
    """Evaluate all descriptors at ``frame``, grouped by owning object.

    ``source_frames`` do not gate evaluation, so later-source descriptors are
    valid when evaluation begins at the scene's first frame.
    """

    import bpy

    if not isinstance(table, DescriptorTable):
        raise TypeError("table must be a DescriptorTable")
    frame = _integer(frame, "frame")
    world_positions = np.full((len(table), 3), np.nan, dtype=np.float64)
    expected_names = np.array(table.object_names, copy=True)
    world_mask = table.kinds == DescriptorKind.WORLD
    world_positions[world_mask] = table.positions[world_mask]
    object_mask = ~world_mask
    if not np.any(object_mask):
        return world_positions, expected_names

    with _evaluated_frame(frame) as (_scene, depsgraph):
        for name in np.unique(table.object_names[object_mask]):
            obj = bpy.data.objects.get(str(name))
            if obj is None:
                print(f"tracking: dropping descriptors for missing object {name!r}", flush=True)
                continue
            name_mask = table.object_names == name
            local_indices = np.flatnonzero(
                name_mask & (table.kinds == DescriptorKind.OBJECT_LOCAL)
            )
            if len(local_indices):
                matrix = np.asarray(
                    obj.evaluated_get(depsgraph).matrix_world, dtype=np.float64
                )
                homogeneous = np.column_stack(
                    (
                        table.positions[local_indices],
                        np.ones(len(local_indices), dtype=np.float64),
                    )
                )
                world_positions[local_indices] = (homogeneous @ matrix.T)[:, :3]

            barycentric_indices = np.flatnonzero(
                name_mask & (table.kinds == DescriptorKind.BARYCENTRIC)
            )
            if not len(barycentric_indices):
                continue
            try:
                vertices, triangles = evaluate_world_mesh(obj, depsgraph)
            except ValueError as error:
                print(f"tracking: dropping descriptors for {name!r}: {error}", flush=True)
                continue
            face_indices = table.face_indices[barycentric_indices]
            barycentric_indices = barycentric_indices[(face_indices >= 0) & (face_indices < len(triangles))]
            current_triangles = triangles[table.face_indices[barycentric_indices]]
            usable = np.all(current_triangles == table.triangle_vertices[barycentric_indices], axis=1)
            usable &= np.all((current_triangles >= 0) & (current_triangles < len(vertices)), axis=1)
            barycentric_indices = barycentric_indices[usable]
            current_triangles = current_triangles[usable]
            corners = vertices[current_triangles]
            world_positions[barycentric_indices] = np.einsum(
                "ni,nij->nj",
                table.barycentric[barycentric_indices],
                corners,
            )
    return world_positions, expected_names
