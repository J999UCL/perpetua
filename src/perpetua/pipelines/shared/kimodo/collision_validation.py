# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Lazy Blender, Trimesh, and FCL validation for animated actor meshes."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.resources import files
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .motion_validation import (
    FailureCode,
    SelectiveCollisionPlan,
    ValidationFailure,
    ValidationMeasurement,
    ValidationMetric,
    ValidationResult,
    _frame_labels,
    _nonnegative_threshold,
)

__all__ = [
    "SMPLXCollisionContact",
    "SMPLXCollisionProxy",
    "SMPLXCollisionProxyDefinition",
    "SMPLXCollisionProxyPart",
    "SMPLXCollisionQueryResult",
    "EvaluatedActorFrame",
    "build_actor_collision_manager",
    "build_smplx_collision_proxy",
    "build_static_collision_manager",
    "check_collision_manager_penetration",
    "check_mesh_penetration",
    "check_smplx_collision_proxy_penetration",
    "evaluated_actor_frame",
    "evaluated_actor_mesh",
    "evaluated_object_mesh",
    "evaluated_smplx_joint_positions",
    "load_smplx_collision_proxy_definition",
    "update_smplx_collision_proxy",
    "validate_actor_frames",
    "validate_selected_actor_frames",
    "validate_selected_smplx_proxy_frames",
]


@dataclass(frozen=True)
class EvaluatedActorFrame:
    """One evaluated actor mesh and its object-aligned component meshes."""

    mesh: Any
    parts: tuple[Any, ...]


@dataclass(frozen=True)
class SMPLXCollisionProxyPart:
    """One cached primitive attached to canonical SMPL-X joints."""

    name: str
    shape: str
    joint_a: str
    joint_b: str | None
    radius: float
    length: float | None


@dataclass(frozen=True)
class SMPLXCollisionProxyDefinition:
    """Persistent canonical dimensions for the articulated actor proxy."""

    proxy_id: str
    root_joint: str
    parts: tuple[SMPLXCollisionProxyPart, ...]

    @property
    def joint_names(self) -> tuple[str, ...]:
        names = {self.root_joint}
        for part in self.parts:
            names.add(part.joint_a)
            if part.joint_b is not None:
                names.add(part.joint_b)
        return tuple(sorted(names))


@dataclass
class SMPLXCollisionProxy:
    """One reusable FCL manager whose primitive transforms follow an armature."""

    definition: SMPLXCollisionProxyDefinition
    manager: Any
    object_names: Mapping[str, str]
    root_position: tuple[float, float, float]


@dataclass(frozen=True)
class SMPLXCollisionContact:
    """One articulated body-part contact with static scene geometry."""

    frame: int | None
    sample_index: int | None
    body_part: str
    obstacle: str
    penetration_depth: float
    root_position: tuple[float, float, float]
    contact_point: tuple[float, float, float]


@dataclass(frozen=True)
class SMPLXCollisionQueryResult:
    """Validation result plus body-part-level collision contacts."""

    validation: ValidationResult
    contacts: tuple[SMPLXCollisionContact, ...]


_SMPLX_PROXY_PREFIX = "__smplx_proxy__:"


@lru_cache(maxsize=1)
def load_smplx_collision_proxy_definition() -> SMPLXCollisionProxyDefinition:
    """Load the globally cached canonical SMPL-X proxy asset."""

    path = files(__package__).joinpath("assets", "smplx_collision_proxy.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    parts = tuple(
        SMPLXCollisionProxyPart(
            name=value["name"],
            shape=value["shape"],
            joint_a=value["joint_a"],
            joint_b=value.get("joint_b"),
            radius=float(value["radius_metres"]),
            length=(
                None
                if value["shape"] == "sphere"
                else float(value["length_metres"])
            ),
        )
        for value in document["parts"]
    )
    return SMPLXCollisionProxyDefinition(
        proxy_id=document["proxy_id"],
        root_joint=document["root_joint"],
        parts=parts,
    )


def _load_collision_dependencies() -> tuple[Any, Any]:
    import fcl
    import trimesh

    return trimesh, fcl


def _load_blender() -> Any:
    import bpy

    return bpy


def _transform_matrix(transform: ArrayLike, name: str) -> NDArray[np.float64]:
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be a finite (4, 4) transform")
    return matrix


def _joint_positions(
    values: Mapping[str, ArrayLike],
    definition: SMPLXCollisionProxyDefinition,
) -> dict[str, NDArray[np.float64]]:
    positions = {
        name: np.asarray(values[name], dtype=np.float64)
        for name in definition.joint_names
    }
    invalid = [
        name
        for name, position in positions.items()
        if position.shape != (3,) or not np.all(np.isfinite(position))
    ]
    if invalid:
        raise ValueError(f"joint positions must be finite xyz vectors: {invalid}")
    return positions


def _proxy_part_transform(
    part: SMPLXCollisionProxyPart,
    positions: Mapping[str, NDArray[np.float64]],
    trimesh: Any,
) -> NDArray[np.float64]:
    if part.shape == "sphere":
        transform = np.eye(4, dtype=np.float64)
        transform[:3, 3] = positions[part.joint_a]
        return transform

    start = positions[part.joint_a]
    end = positions[part.joint_b]
    direction = end - start
    if np.linalg.norm(direction) == 0.0:
        raise ValueError(f"proxy joints for {part.name!r} occupy the same point")
    transform = np.asarray(
        trimesh.geometry.align_vectors((0.0, 0.0, 1.0), direction),
        dtype=np.float64,
    )
    transform[:3, 3] = (start + end) * 0.5
    return transform


def build_smplx_collision_proxy(
    joint_positions: Mapping[str, ArrayLike],
    definition: SMPLXCollisionProxyDefinition | None = None,
) -> SMPLXCollisionProxy:
    """Create the reusable articulated manager from cached primitive dimensions."""

    trimesh, _fcl = _load_collision_dependencies()
    definition = (
        load_smplx_collision_proxy_definition()
        if definition is None
        else definition
    )
    positions = _joint_positions(joint_positions, definition)
    manager = trimesh.collision.CollisionManager()
    object_names = {}
    for part in definition.parts:
        if part.shape == "capsule":
            primitive = trimesh.primitives.Capsule(
                radius=part.radius,
                height=part.length,
                sections=16,
            )
        elif part.shape == "sphere":
            primitive = trimesh.primitives.Sphere(
                radius=part.radius,
                subdivisions=2,
            )
        else:
            raise ValueError(f"unsupported proxy shape {part.shape!r}")
        object_name = f"{_SMPLX_PROXY_PREFIX}{part.name}"
        manager.add_object(
            object_name,
            primitive,
            transform=_proxy_part_transform(part, positions, trimesh),
        )
        object_names[object_name] = part.name

    return SMPLXCollisionProxy(
        definition=definition,
        manager=manager,
        object_names=object_names,
        root_position=tuple(float(value) for value in positions[definition.root_joint]),
    )


def update_smplx_collision_proxy(
    proxy: SMPLXCollisionProxy,
    joint_positions: Mapping[str, ArrayLike],
) -> None:
    """Move existing proxy primitives to one evaluated SMPL-X joint pose."""

    trimesh, _fcl = _load_collision_dependencies()
    positions = _joint_positions(joint_positions, proxy.definition)
    for object_name, part in zip(
        proxy.object_names,
        proxy.definition.parts,
        strict=True,
    ):
        proxy.manager.set_transform(
            object_name,
            _proxy_part_transform(part, positions, trimesh),
        )
    proxy.root_position = tuple(
        float(value) for value in positions[proxy.definition.root_joint]
    )


def evaluated_smplx_joint_positions(
    armature: Any,
    depsgraph: Any,
    joint_names: Iterable[str] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Read world-space joint positions from one evaluated SMPL-X armature."""

    names = (
        load_smplx_collision_proxy_definition().joint_names
        if joint_names is None
        else tuple(joint_names)
    )
    evaluated = armature.evaluated_get(depsgraph)
    world = _transform_matrix(evaluated.matrix_world, "armature matrix_world")
    result = {}
    for name in names:
        bone = evaluated.pose.bones.get(name)
        if bone is None:
            raise ValueError(f"evaluated SMPL-X armature has no bone {name!r}")
        head = np.asarray(bone.head, dtype=np.float64)
        result[name] = (world @ np.append(head, 1.0))[:3]
    return result


def build_static_collision_manager(
    meshes: Mapping[str, Any],
    *,
    transforms: Mapping[str, ArrayLike] | None = None,
) -> Any:
    """Build a Trimesh/FCL manager for a fixed set of environment meshes."""

    trimesh, fcl = _load_collision_dependencies()
    if not hasattr(fcl, "CollisionObject"):
        raise RuntimeError("python-fcl does not expose CollisionObject")

    transforms = {} if transforms is None else transforms
    unknown_transforms = set(transforms) - set(meshes)
    if unknown_transforms:
        names = ", ".join(sorted(unknown_transforms))
        raise ValueError(f"transforms provided for unknown meshes: {names}")

    manager = trimesh.collision.CollisionManager()
    for name, mesh in meshes.items():
        if not isinstance(name, str) or not name:
            raise ValueError("collision mesh names must be non-empty strings")
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"collision mesh {name!r} must be a trimesh.Trimesh")
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise ValueError(f"collision mesh {name!r} must not be empty")
        transform = None
        if name in transforms:
            transform = _transform_matrix(transforms[name], f"transform for {name!r}")
        manager.add_object(name, mesh, transform=transform)
    return manager


_ACTOR_COLLISION_NAME = "__actor__"


def build_actor_collision_manager(
    actor_mesh: Any,
    *,
    transform: ArrayLike | None = None,
) -> Any:
    """Build one reusable FCL representation for an evaluated actor mesh."""

    trimesh, _fcl = _load_collision_dependencies()
    if not isinstance(actor_mesh, trimesh.Trimesh):
        raise TypeError("actor_mesh must be a trimesh.Trimesh")
    matrix = None if transform is None else _transform_matrix(transform, "transform")
    manager = trimesh.collision.CollisionManager()
    manager.add_object(_ACTOR_COLLISION_NAME, actor_mesh, transform=matrix)
    return manager


def _penetration_result(
    hit: bool,
    collider_names: Iterable[Any],
    contacts: Sequence[Any],
    max_depth: float,
    *,
    frame: int | None,
    sample_index: int | None,
) -> ValidationResult:
    measurement_kwargs = {
        "metric": ValidationMetric.PENETRATION_DEPTH,
        "sample_index": sample_index,
        "frame": frame,
        "units": "meters",
    }
    if not hit:
        return ValidationResult(
            measurements=(ValidationMeasurement(value=0.0, **measurement_kwargs),)
        )
    if not contacts:
        raise RuntimeError(
            "collision query reported an intersection without contact data"
        )

    depths = np.asarray([contact.depth for contact in contacts], dtype=np.float64)
    depths = depths[np.isfinite(depths) & (depths >= 0.0)]
    if depths.size == 0:
        raise RuntimeError("collision query returned no usable penetration depth")
    max_observed = float(np.max(depths))
    if max_observed <= max_depth:
        return ValidationResult(
            measurements=(
                ValidationMeasurement(value=max_observed, **measurement_kwargs),
            )
        )

    names = tuple(sorted(str(name) for name in collider_names))
    location = (
        f"frame {frame}"
        if frame is not None
        else (f"sample {sample_index}" if sample_index is not None else "actor mesh")
    )
    objects = ", ".join(names) if names else "the environment"
    return ValidationResult(
        failures=(
            ValidationFailure(
                code=FailureCode.PENETRATION_EXCEEDS_THRESHOLD,
                message=(
                    f"{location} penetrates {objects} by {max_observed:.6g}; "
                    f"maximum is {max_depth:.6g}"
                ),
                sample_index=sample_index,
                frame=frame,
                observed=max_observed,
                threshold=max_depth,
                objects=names,
            ),
        ),
        measurements=(ValidationMeasurement(value=max_observed, **measurement_kwargs),),
    )


def check_collision_manager_penetration(
    actor_manager: Any,
    environment_manager: Any,
    max_depth: float,
    *,
    frame: int | None = None,
    sample_index: int | None = None,
) -> ValidationResult:
    """Validate a reusable actor manager against one static collision manager."""

    max_depth = _nonnegative_threshold(max_depth, "max_depth")
    hit, name_pairs, contacts = environment_manager.in_collision_other(
        actor_manager,
        return_names=True,
        return_data=True,
    )
    collider_names = {pair[0] for pair in name_pairs}
    return _penetration_result(
        hit,
        collider_names,
        contacts,
        max_depth,
        frame=frame,
        sample_index=sample_index,
    )


def check_smplx_collision_proxy_penetration(
    proxy: SMPLXCollisionProxy,
    environment_manager: Any,
    max_depth: float,
    *,
    frame: int | None = None,
    sample_index: int | None = None,
) -> SMPLXCollisionQueryResult:
    """Validate one articulated proxy pose and return body-part contacts."""

    max_depth = _nonnegative_threshold(max_depth, "max_depth")
    hit, name_pairs, contact_data = environment_manager.in_collision_other(
        proxy.manager,
        return_names=True,
        return_data=True,
    )
    obstacles = {pair[0] for pair in name_pairs}
    validation = _penetration_result(
        hit,
        obstacles,
        contact_data,
        max_depth,
        frame=frame,
        sample_index=sample_index,
    )
    contacts = []
    for contact in contact_data:
        proxy_names = set(contact.names) & set(proxy.object_names)
        obstacle_names = set(contact.names) - proxy_names
        for proxy_name in sorted(proxy_names):
            for obstacle_name in sorted(obstacle_names):
                contacts.append(
                    SMPLXCollisionContact(
                        frame=frame,
                        sample_index=sample_index,
                        body_part=proxy.object_names[proxy_name],
                        obstacle=str(obstacle_name),
                        penetration_depth=float(contact.depth),
                        root_position=proxy.root_position,
                        contact_point=tuple(float(value) for value in contact.point),
                    )
                )
    return SMPLXCollisionQueryResult(
        validation=validation,
        contacts=tuple(contacts),
    )


def check_mesh_penetration(
    actor_mesh: Any,
    environment_manager: Any,
    max_depth: float,
    *,
    frame: int | None = None,
    sample_index: int | None = None,
    transform: ArrayLike | None = None,
) -> ValidationResult:
    """Validate one actor mesh against a static Trimesh collision manager."""

    max_depth = _nonnegative_threshold(max_depth, "max_depth")
    trimesh, _fcl = _load_collision_dependencies()
    if not isinstance(actor_mesh, trimesh.Trimesh):
        raise TypeError("actor_mesh must be a trimesh.Trimesh")
    matrix = None if transform is None else _transform_matrix(transform, "transform")
    hit, names, contacts = environment_manager.in_collision_single(
        actor_mesh,
        transform=matrix,
        return_names=True,
        return_data=True,
    )
    return _penetration_result(
        hit,
        names,
        contacts,
        max_depth,
        frame=frame,
        sample_index=sample_index,
    )


def evaluated_object_mesh(mesh_object: Any, depsgraph: Any) -> Any | None:
    """Return one evaluated world-space mesh, or ``None`` for empty geometry."""

    trimesh, _fcl = _load_collision_dependencies()
    evaluated = mesh_object.evaluated_get(depsgraph)
    mesh_data = evaluated.to_mesh(
        preserve_all_data_layers=False,
        depsgraph=depsgraph,
    )
    if mesh_data is None:
        return None
    try:
        mesh_data.calc_loop_triangles()
        if len(mesh_data.vertices) == 0 or len(mesh_data.loop_triangles) == 0:
            return None

        vertices = np.empty((len(mesh_data.vertices), 3), dtype=np.float64)
        mesh_data.vertices.foreach_get("co", vertices.reshape(-1))
        faces = np.empty((len(mesh_data.loop_triangles), 3), dtype=np.int64)
        mesh_data.loop_triangles.foreach_get("vertices", faces.reshape(-1))

        world = _transform_matrix(evaluated.matrix_world, "matrix_world")
        homogeneous = np.column_stack((vertices, np.ones(len(vertices))))
        world_vertices = (world @ homogeneous.T).T[:, :3]
        return trimesh.Trimesh(
            vertices=world_vertices,
            faces=faces,
            process=False,
        )
    finally:
        evaluated.to_mesh_clear()


def evaluated_actor_frame(
    actor_objects: Sequence[Any], depsgraph: Any
) -> EvaluatedActorFrame:
    """Evaluate actor objects once and retain both combined and component meshes."""

    trimesh, _fcl = _load_collision_dependencies()
    if not actor_objects:
        raise ValueError("actor_objects must contain at least one mesh object")

    parts = []
    for actor_object in actor_objects:
        part = evaluated_object_mesh(actor_object, depsgraph)
        if part is None:
            raise ValueError(f"actor object {actor_object.name!r} evaluated empty")
        parts.append(part)

    combined = parts[0] if len(parts) == 1 else trimesh.util.concatenate(parts)
    return EvaluatedActorFrame(mesh=combined, parts=tuple(parts))


def evaluated_actor_mesh(actor_objects: Sequence[Any], depsgraph: Any) -> Any:
    """Return one strict world-space Trimesh from evaluated actor objects."""

    return evaluated_actor_frame(actor_objects, depsgraph).mesh


def validate_actor_frames(
    actor_objects: Sequence[Any],
    frames: Iterable[int],
    environment_manager: Any,
    max_penetration_depth: float,
    *,
    scene: Any | None = None,
    progress_callback: Callable[[int, int, float, float, float | None], None]
    | None = None,
) -> ValidationResult:
    """Evaluate actor geometry per frame and validate environment penetration.

    The environment manager is treated as static. The current scene frame is
    restored even if mesh evaluation or collision checking raises.
    """

    bpy = _load_blender()
    actor_objects = tuple(actor_objects)
    if not actor_objects:
        raise ValueError("actor_objects must contain at least one mesh object")
    raw_frames = tuple(frames)
    frame_values = _frame_labels(raw_frames, len(raw_frames))
    if not frame_values:
        return ValidationResult()

    scene = bpy.context.scene if scene is None else scene
    if scene is not bpy.context.scene:
        raise ValueError("scene must be the active Blender context scene")
    original_frame = int(scene.frame_current)
    results = []
    started = time.monotonic()
    total = len(frame_values)
    if progress_callback is not None:
        progress_callback(0, total, 0.0, 0.0, None)
    try:
        for completed, frame in enumerate(frame_values, start=1):
            assert frame is not None
            scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            actor_mesh = evaluated_actor_mesh(actor_objects, depsgraph)
            results.append(
                check_mesh_penetration(
                    actor_mesh,
                    environment_manager,
                    max_penetration_depth,
                    frame=frame,
                    sample_index=completed - 1,
                )
            )
            if progress_callback is not None:
                elapsed = time.monotonic() - started
                rate = completed / elapsed if elapsed > 0.0 else 0.0
                eta = (total - completed) / rate if rate > 0.0 else None
                progress_callback(completed, total, elapsed, rate, eta)
    finally:
        scene.frame_set(original_frame)
    return ValidationResult.combine(*results)


def validate_selected_actor_frames(
    actor_objects: Sequence[Any],
    selection: SelectiveCollisionPlan,
    environment_manager: Any,
    max_penetration_depth: float,
    *,
    scene: Any | None = None,
    validator: Any | None = None,
    progress_callback: Callable[[int, int, float, float, float | None], None]
    | None = None,
) -> ValidationResult:
    """Run the existing actor-frame validator only on selected Blender frames.

    ``validator`` is an injection point for callers that wrap the unchanged
    :func:`validate_actor_frames` API and for lightweight unit tests.
    """

    callback = validate_actor_frames if validator is None else validator
    kwargs = {}
    if scene is not None:
        kwargs["scene"] = scene
    if progress_callback is not None:
        kwargs["progress_callback"] = progress_callback
    result = callback(
        actor_objects,
        selection.blender_frames,
        environment_manager,
        max_penetration_depth,
        **kwargs,
    )
    if not any(failure.sample_index is not None for failure in result.failures):
        return result
    return replace(
        result,
        failures=tuple(
            replace(
                failure,
                sample_index=selection.frames[failure.sample_index].sample_index,
            )
            if failure.sample_index is not None
            else failure
            for failure in result.failures
        ),
    )


def validate_selected_smplx_proxy_frames(
    armature: Any,
    selection: SelectiveCollisionPlan,
    environment_manager: Any,
    max_penetration_depth: float,
    *,
    scene: Any | None = None,
    progress_callback: Callable[[int, int, float, float, float | None], None]
    | None = None,
) -> SMPLXCollisionQueryResult:
    """Validate selected frames with one cached articulated SMPL-X proxy."""

    if not selection.frames:
        return SMPLXCollisionQueryResult(ValidationResult(), ())

    bpy = _load_blender()
    scene = bpy.context.scene if scene is None else scene
    if scene is not bpy.context.scene:
        raise ValueError("scene must be the active Blender context scene")

    original_frame = int(scene.frame_current)
    results = []
    contacts = []
    proxy = None
    started = time.monotonic()
    total = len(selection.frames)
    if progress_callback is not None:
        progress_callback(0, total, 0.0, 0.0, None)
    try:
        for completed, selected in enumerate(selection.frames, start=1):
            scene.frame_set(selected.blender_frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            joints = evaluated_smplx_joint_positions(armature, depsgraph)
            if proxy is None:
                proxy = build_smplx_collision_proxy(joints)
            else:
                update_smplx_collision_proxy(proxy, joints)
            query = check_smplx_collision_proxy_penetration(
                proxy,
                environment_manager,
                max_penetration_depth,
                frame=selected.blender_frame,
                sample_index=selected.sample_index,
            )
            results.append(query.validation)
            contacts.extend(query.contacts)
            if progress_callback is not None:
                elapsed = time.monotonic() - started
                rate = completed / elapsed if elapsed > 0.0 else 0.0
                eta = (total - completed) / rate if rate > 0.0 else None
                progress_callback(completed, total, elapsed, rate, eta)
    finally:
        scene.frame_set(original_frame)
    return SMPLXCollisionQueryResult(
        validation=ValidationResult.combine(*results),
        contacts=tuple(contacts),
    )
