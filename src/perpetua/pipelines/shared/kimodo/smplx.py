# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Strict SMPL-X assembly through the official Blender add-on.

The public helpers in this module do not import Blender.  ``bpy`` is loaded
only when :func:`assemble_smplx_animation` is called, and all Blender probes
can be injected for focused tests.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .envelope import (
    AUDITED_SMPLX_ENVELOPE,
    GeneratedEnvelopeSample,
    GeneratedEnvelopeSummary,
    summarize_generated_envelope,
)

__all__ = [
    "AMASSMetadata",
    "CameraTargetSpec",
    "SMPLXAssemblyConfig",
    "SMPLXAssemblyError",
    "SMPLXAssemblyResult",
    "SMPLXFrameProfile",
    "SMPLXImportedActor",
    "SMPLX_UV_LAYOUT",
    "TopologySignature",
    "assemble_smplx_animation",
    "camera_target_spec",
    "constant_grounding_offset",
    "file_sha256",
    "inspect_amass_npz",
    "import_smplx_animation_clip",
    "validate_exact_frame_set",
    "validate_stable_topology",
]

SMPLX_ASSEMBLY_SCHEMA_VERSION = 1
SMPLX_TARGET_FPS = 30
SMPLX_OPERATOR = "bpy.ops.object.smplx_add_animation"
SMPLX_UV_LAYOUT = "UV_2021"
SMPLX_POSE_CORRESPONDENCE_SAMPLE_COUNT = 5
SMPLX_POSE_CORRESPONDENCE_TOLERANCE = 1e-5
_BLEND_MAGIC = b"BLENDER"

# This is the official SMPL-X add-on's AMASS joint order.  The add-on assigns
# each consecutive Rodrigues vector directly to the matching pose bone.
SMPLX_AMASS_JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "jaw", "left_eye_smplhf", "right_eye_smplhf",
    "left_index1", "left_index2", "left_index3",
    "left_middle1", "left_middle2", "left_middle3",
    "left_pinky1", "left_pinky2", "left_pinky3",
    "left_ring1", "left_ring2", "left_ring3",
    "left_thumb1", "left_thumb2", "left_thumb3",
    "right_index1", "right_index2", "right_index3",
    "right_middle1", "right_middle2", "right_middle3",
    "right_pinky1", "right_pinky2", "right_pinky3",
    "right_ring1", "right_ring2", "right_ring3",
    "right_thumb1", "right_thumb2", "right_thumb3",
)


class SMPLXAssemblyError(RuntimeError):
    """Raised when strict preflight or post-import validation fails."""


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_float(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _resolved_file(value: str | Path, name: str, suffix: str) -> Path:
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() != suffix:
        raise ValueError(f"{name} must be a {suffix} file: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _require_blend_file(path: Path, name: str) -> None:
    with path.open("rb") as handle:
        magic = handle.read(len(_BLEND_MAGIC))
    if magic != _BLEND_MAGIC:
        raise ValueError(f"{name} is not a Blender file: {path}")


@dataclass(frozen=True)
class SMPLXAssemblyConfig:
    """Inputs required to add one AMASS animation to a completed scene."""

    source_scene: Path
    output_scene: Path
    animation_npz: Path
    model_file: Path
    expected_frame_count: int
    support_height: float
    foot_vertex_indices: tuple[int, ...] | None = None
    fps: int = SMPLX_TARGET_FPS
    start_frame: int = 1
    grounding_tolerance: float = 1e-5
    grounding_offset_override: float | None = None
    overwrite_output: bool = False
    save_scene: bool = True
    evaluate_frame_profiles: bool = True

    def __post_init__(self) -> None:
        source_scene = _resolved_file(self.source_scene, "source_scene", ".blend")
        animation_npz = _resolved_file(self.animation_npz, "animation_npz", ".npz")
        model_file = _resolved_file(self.model_file, "model_file", ".blend")
        _require_blend_file(source_scene, "source_scene")
        _require_blend_file(model_file, "model_file")

        output_scene = Path(self.output_scene).expanduser().resolve()
        if output_scene.suffix.lower() != ".blend":
            raise ValueError("output_scene must be a .blend file")
        if output_scene == source_scene:
            raise ValueError("output_scene must differ from source_scene")
        if not isinstance(self.overwrite_output, bool):
            raise TypeError("overwrite_output must be a boolean")
        if not isinstance(self.save_scene, bool):
            raise TypeError("save_scene must be a boolean")
        if not isinstance(self.evaluate_frame_profiles, bool):
            raise TypeError("evaluate_frame_profiles must be a boolean")
        if self.save_scene and output_scene.exists() and not self.overwrite_output:
            raise FileExistsError(output_scene)

        fps = _positive_int(self.fps, "fps")
        if fps != SMPLX_TARGET_FPS:
            raise ValueError("SMPL-X assembly requires exactly 30 fps")
        if self.start_frame != 1:
            raise ValueError("the official SMPL-X AMASS operator starts at frame 1")
        expected_frame_count = _positive_int(
            self.expected_frame_count, "expected_frame_count"
        )
        support_height = _finite_float(self.support_height, "support_height")
        indices = self.foot_vertex_indices
        if indices is not None:
            indices = tuple(indices)
            if not indices:
                raise ValueError("foot_vertex_indices cannot be empty")
            if any(
                isinstance(index, bool) or not isinstance(index, int)
                for index in indices
            ):
                raise TypeError("foot_vertex_indices must contain integers")
            if any(index < 0 for index in indices):
                raise ValueError("foot_vertex_indices cannot contain negative values")
            if len(set(indices)) != len(indices):
                raise ValueError("foot_vertex_indices cannot contain duplicates")

        grounding_tolerance = _finite_float(
            self.grounding_tolerance, "grounding_tolerance"
        )
        if grounding_tolerance < 0.0:
            raise ValueError("grounding_tolerance must be nonnegative")
        grounding_offset_override = self.grounding_offset_override
        if grounding_offset_override is not None:
            grounding_offset_override = _finite_float(
                grounding_offset_override, "grounding_offset_override"
            )

        object.__setattr__(self, "source_scene", source_scene)
        object.__setattr__(self, "output_scene", output_scene)
        object.__setattr__(self, "animation_npz", animation_npz)
        object.__setattr__(self, "model_file", model_file)
        object.__setattr__(self, "expected_frame_count", expected_frame_count)
        object.__setattr__(self, "foot_vertex_indices", indices)
        object.__setattr__(
            self, "support_height", support_height
        )
        object.__setattr__(self, "fps", fps)
        object.__setattr__(self, "grounding_tolerance", grounding_tolerance)
        object.__setattr__(
            self, "grounding_offset_override", grounding_offset_override
        )

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.expected_frame_count - 1


@dataclass(frozen=True)
class AMASSMetadata:
    frame_count: int
    fps: int
    gender: str
    pose_dimensions: int
    beta_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_count": self.frame_count,
            "fps": self.fps,
            "gender": self.gender,
            "pose_dimensions": self.pose_dimensions,
            "beta_count": self.beta_count,
        }


@dataclass(frozen=True)
class TopologySignature:
    vertex_count: int
    edge_count: int
    polygon_count: int
    connectivity_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "vertex_count": self.vertex_count,
            "edge_count": self.edge_count,
            "polygon_count": self.polygon_count,
            "connectivity_sha256": self.connectivity_sha256,
        }


@dataclass(frozen=True)
class CameraTargetSpec:
    source_object: str
    source_bone: str = "pelvis"
    coordinate_space: str = "WORLD"
    sample: str = "BONE_HEAD"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_object": self.source_object,
            "source_bone": self.source_bone,
            "coordinate_space": self.coordinate_space,
            "sample": self.sample,
        }


@dataclass(frozen=True)
class SMPLXAssemblyResult:
    armature: Any
    mesh: Any
    grounding_offset: float
    topology: TopologySignature
    frame_profiles: tuple["SMPLXFrameProfile", ...]
    envelope_summary: GeneratedEnvelopeSummary
    camera_target: CameraTargetSpec
    recipe: Mapping[str, Any]
    validation: Mapping[str, Any]


@dataclass(frozen=True)
class SMPLXImportedActor:
    """A permanent actor receiving one or more imported AMASS clips."""

    armature: Any
    mesh: Any


@dataclass(frozen=True)
class SMPLXFrameProfile:
    """Evaluated actor geometry relative to its support at one frame."""

    frame: int
    topology: TopologySignature
    root_world: tuple[float, float, float]
    horizontal_radius: float
    support_relative_top: float

    def __post_init__(self) -> None:
        if isinstance(self.frame, bool) or not isinstance(self.frame, int):
            raise TypeError("frame must be an integer")
        root = tuple(float(value) for value in self.root_world)
        if len(root) != 3 or not np.all(np.isfinite(root)):
            raise ValueError("root_world must contain three finite values")
        radius = float(self.horizontal_radius)
        top = float(self.support_relative_top)
        if not math.isfinite(radius) or radius < 0.0:
            raise ValueError("horizontal_radius must be finite and nonnegative")
        if not math.isfinite(top):
            raise ValueError("support_relative_top must be finite")
        object.__setattr__(self, "root_world", root)
        object.__setattr__(self, "horizontal_radius", radius)
        object.__setattr__(self, "support_relative_top", top)

    def translated_z(self, offset: float) -> "SMPLXFrameProfile":
        offset = _finite_float(offset, "offset")
        return SMPLXFrameProfile(
            frame=self.frame,
            topology=self.topology,
            root_world=(self.root_world[0], self.root_world[1], self.root_world[2] + offset),
            horizontal_radius=self.horizontal_radius,
            support_relative_top=self.support_relative_top + offset,
        )

def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scalar_int(value: Any, name: str) -> int:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"{name} must be scalar")
    number = float(array.reshape(-1)[0])
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(number)


def _gender_string(value: Any) -> str:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError("gender must be scalar")
    gender = array.reshape(-1)[0]
    if isinstance(gender, bytes):
        gender = gender.decode("utf-8")
    result = str(gender).strip().lower()
    if result not in {"female", "male", "neutral"}:
        raise ValueError(f"unsupported SMPL-X gender: {result!r}")
    return result


def inspect_amass_npz(
    path: str | Path,
    *,
    expected_frame_count: int,
    expected_fps: int = SMPLX_TARGET_FPS,
    loader: Callable[..., Any] = np.load,
) -> AMASSMetadata:
    """Validate the exact AMASS subset consumed by the official add-on."""

    path = Path(path).expanduser().resolve()
    expected_frame_count = _positive_int(expected_frame_count, "expected_frame_count")
    expected_fps = _positive_int(expected_fps, "expected_fps")
    data = loader(path, allow_pickle=False)
    try:
        keys = set(data.keys())
        required = {"trans", "gender", "betas", "poses"}
        missing = sorted(required - keys)
        if missing:
            raise ValueError(f"AMASS animation is missing fields: {missing}")
        fps_key = (
            "mocap_frame_rate"
            if "mocap_frame_rate" in keys
            else "mocap_framerate"
            if "mocap_framerate" in keys
            else None
        )
        if fps_key is None:
            raise ValueError("AMASS animation is missing its mocap frame rate")
        fps = _scalar_int(data[fps_key], fps_key)
        if fps != expected_fps:
            raise ValueError(
                f"AMASS animation is {fps} fps; exact {expected_fps} fps is required"
            )

        trans = np.asarray(data["trans"])
        poses = np.asarray(data["poses"])
        betas = np.asarray(data["betas"])
        if trans.ndim != 2 or trans.shape[1] != 3:
            raise ValueError(f"trans must have shape (F, 3), got {trans.shape}")
        if poses.ndim != 2 or poses.shape[1] < 55 * 3 or poses.shape[1] % 3:
            raise ValueError(
                f"poses must have shape (F, 165+) divisible by 3, got {poses.shape}"
            )
        if poses.shape[0] != trans.shape[0]:
            raise ValueError("poses and trans have different frame counts")
        if trans.shape[0] != expected_frame_count:
            raise ValueError(
                f"AMASS animation has {trans.shape[0]} frames; "
                f"expected {expected_frame_count}"
            )
        if betas.ndim == 0 or betas.size < 10:
            raise ValueError("betas must contain at least 10 shape coefficients")
        for name, array in (("trans", trans), ("poses", poses), ("betas", betas)):
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} contains non-finite values")
        gender = _gender_string(data["gender"])
        return AMASSMetadata(
            frame_count=int(trans.shape[0]),
            fps=fps,
            gender=gender,
            pose_dimensions=int(poses.shape[1]),
            beta_count=int(betas.size),
        )
    finally:
        close = getattr(data, "close", None)
        if callable(close):
            close()


def _first_amass_translation_xy(
    path: str | Path,
    loader: Callable[..., Any],
) -> np.ndarray:
    data = loader(path, allow_pickle=False)
    try:
        return np.asarray(data["trans"][0, :2], dtype=np.float64)
    finally:
        close = getattr(data, "close", None)
        if callable(close):
            close()


def constant_grounding_offset(
    foot_vertex_heights: Iterable[float], support_height: float
) -> float:
    heights = np.asarray(tuple(foot_vertex_heights), dtype=np.float64)
    if heights.ndim != 1 or heights.size == 0:
        raise ValueError("foot_vertex_heights must be a nonempty one-dimensional list")
    if not np.all(np.isfinite(heights)):
        raise ValueError("foot_vertex_heights contains non-finite values")
    support_height = _finite_float(support_height, "support_height")
    return support_height - float(np.min(heights))


def validate_exact_frame_set(
    observed_frames: Iterable[float], *, start_frame: int, frame_count: int
) -> tuple[int, ...]:
    frame_count = _positive_int(frame_count, "frame_count")
    if isinstance(start_frame, bool) or not isinstance(start_frame, int):
        raise TypeError("start_frame must be an integer")
    observed: set[int] = set()
    for value in observed_frames:
        number = float(value)
        rounded = int(round(number))
        if not math.isfinite(number) or not math.isclose(number, rounded, abs_tol=1e-6):
            raise ValueError(f"animation contains a non-integer keyframe: {value!r}")
        observed.add(rounded)
    expected = set(range(start_frame, start_frame + frame_count))
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        raise ValueError(
            f"animation keyframes do not match the required frame set; "
            f"missing={missing[:10]}, extra={extra[:10]}"
        )
    return tuple(sorted(observed))


def validate_stable_topology(
    signatures: Sequence[TopologySignature],
) -> TopologySignature:
    if not signatures:
        raise ValueError("topology signatures cannot be empty")
    reference = signatures[0]
    for index, signature in enumerate(signatures[1:], start=1):
        if signature != reference:
            raise ValueError(
                f"SMPL-X evaluated topology changes at sample {index}: "
                f"{signature} != {reference}"
            )
    return reference


def camera_target_spec(*, armature_name: str) -> CameraTargetSpec:
    if not armature_name:
        raise ValueError("armature name cannot be empty")
    return CameraTargetSpec(source_object=armature_name)


def _connectivity_signature(mesh: Any) -> TopologySignature:
    digest = hashlib.sha256()
    vertices = tuple(mesh.vertices)
    edges = tuple(mesh.edges)
    polygons = tuple(mesh.polygons)
    digest.update(struct.pack("<III", len(vertices), len(edges), len(polygons)))
    for edge in edges:
        edge_vertices = tuple(int(value) for value in edge.vertices)
        digest.update(struct.pack("<I", len(edge_vertices)))
        digest.update(struct.pack(f"<{len(edge_vertices)}I", *edge_vertices))
    for polygon in polygons:
        polygon_vertices = tuple(int(value) for value in polygon.vertices)
        digest.update(struct.pack("<I", len(polygon_vertices)))
        digest.update(struct.pack(f"<{len(polygon_vertices)}I", *polygon_vertices))
    return TopologySignature(
        vertex_count=len(vertices),
        edge_count=len(edges),
        polygon_count=len(polygons),
        connectivity_sha256=digest.hexdigest(),
    )


def _evaluated_connectivity_signature(
    mesh_object: Any,
    frame: int,
    bpy_module: Any,
) -> TopologySignature:
    bpy_module.context.scene.frame_set(frame)
    depsgraph = bpy_module.context.evaluated_depsgraph_get()
    evaluated_object = mesh_object.evaluated_get(depsgraph)
    evaluated_mesh = evaluated_object.to_mesh()
    try:
        return _connectivity_signature(evaluated_mesh)
    finally:
        evaluated_object.to_mesh_clear()


def _default_frame_profile_sampler(
    mesh_object: Any,
    armature: Any,
    frame: int,
    support_height: float,
    bpy_module: Any,
    topology: TopologySignature,
) -> SMPLXFrameProfile:
    """Evaluate conservative root-relative bounds with fixed actor topology."""

    bpy_module.context.scene.frame_set(frame)
    depsgraph = bpy_module.context.evaluated_depsgraph_get()
    evaluated_object = mesh_object.evaluated_get(depsgraph)
    evaluated_armature = armature.evaluated_get(depsgraph)
    evaluated_mesh = evaluated_object.to_mesh()
    try:
        pelvis = evaluated_armature.pose.bones.get("pelvis")
        if pelvis is None:
            raise SMPLXAssemblyError("evaluated SMPL-X armature has no pelvis bone")
        root = evaluated_armature.matrix_world @ pelvis.head
        vertex_count = len(evaluated_mesh.vertices)
        if vertex_count == 0:
            raise SMPLXAssemblyError("evaluated SMPL-X mesh has no vertices")
        local_vertices = np.empty((vertex_count, 3), dtype=np.float64)
        evaluated_mesh.vertices.foreach_get("co", local_vertices.reshape(-1))
        homogeneous = np.column_stack(
            (local_vertices, np.ones(vertex_count, dtype=np.float64))
        )
        world_vertices = (
            np.asarray(evaluated_object.matrix_world, dtype=np.float64)
            @ homogeneous.T
        ).T[:, :3]
        horizontal_radius = float(
            np.max(
                np.linalg.norm(
                    world_vertices[:, :2] - np.asarray((root.x, root.y)),
                    axis=1,
                )
            )
        )
        maximum_z = float(np.max(world_vertices[:, 2]))
        return SMPLXFrameProfile(
            frame=frame,
            topology=topology,
            root_world=(float(root.x), float(root.y), float(root.z)),
            horizontal_radius=horizontal_radius,
            support_relative_top=maximum_z - support_height,
        )
    finally:
        evaluated_object.to_mesh_clear()


def _default_foot_height_sampler(
    mesh_object: Any,
    vertex_indices: Sequence[int],
    frame: int,
    bpy_module: Any,
) -> tuple[float, ...]:
    bpy_module.context.scene.frame_set(frame)
    depsgraph = bpy_module.context.evaluated_depsgraph_get()
    evaluated_object = mesh_object.evaluated_get(depsgraph)
    evaluated_mesh = evaluated_object.to_mesh()
    try:
        vertex_count = len(evaluated_mesh.vertices)
        invalid = [index for index in vertex_indices if index >= vertex_count]
        if invalid:
            raise ValueError(
                f"foot vertex indices exceed SMPL-X vertex count {vertex_count}: {invalid}"
            )
        matrix_world = evaluated_object.matrix_world
        return tuple(
            float((matrix_world @ evaluated_mesh.vertices[index].co).z)
            for index in vertex_indices
        )
    finally:
        evaluated_object.to_mesh_clear()


def _action_fcurves(action: Any) -> tuple[Any, ...]:
    if hasattr(action, "fcurves"):
        return tuple(action.fcurves)
    curves: list[Any] = []
    for layer in getattr(action, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for channelbag in getattr(strip, "channelbags", ()):
                curves.extend(channelbag.fcurves)
    return tuple(curves)


def _default_keyframe_sampler(armature: Any) -> tuple[float, ...]:
    animation_data = getattr(armature, "animation_data", None)
    action = getattr(animation_data, "action", None)
    if action is None:
        raise ValueError("imported SMPL-X armature has no active action")
    frames = []
    for curve in _action_fcurves(action):
        frames.extend(float(point.co.x) for point in curve.keyframe_points)
    if not frames:
        raise ValueError("imported SMPL-X action has no keyframes")
    return tuple(frames)


def _axis_angle_quaternion(axis_angle: np.ndarray) -> np.ndarray:
    """Return a normalized Blender-order quaternion for one Rodrigues vector."""

    vector = np.asarray(axis_angle, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise SMPLXAssemblyError("AMASS pose vector must contain three finite values")
    angle = float(np.linalg.norm(vector))
    if angle <= np.finfo(np.float64).eps:
        return np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
    scale = math.sin(angle * 0.5) / angle
    return np.asarray(
        (math.cos(angle * 0.5), *(vector * scale)), dtype=np.float64
    )


def _correspondence_frames(*, start_frame: int, frame_count: int) -> tuple[int, ...]:
    count = min(SMPLX_POSE_CORRESPONDENCE_SAMPLE_COUNT, frame_count)
    samples = np.linspace(
        start_frame,
        start_frame + frame_count - 1,
        num=count,
        dtype=np.float64,
    )
    return tuple(sorted({int(round(value)) for value in samples}))


def _pose_bone(armature: Any, name: str) -> Any:
    bones = getattr(getattr(armature, "pose", None), "bones", None)
    getter = getattr(bones, "get", None)
    bone = getter(name) if callable(getter) else None
    if bone is None:
        raise SMPLXAssemblyError(
            f"imported SMPL-X armature has no AMASS pose bone {name!r}"
        )
    return bone


def _validate_amass_pose_correspondence(
    armature: Any,
    animation_path: Path,
    *,
    start_frame: int,
    frame_count: int,
    bpy_module: Any,
) -> dict[str, Any]:
    """Check that the add-on imported sampled AMASS joint rotations faithfully."""

    with np.load(animation_path, allow_pickle=False) as data:
        poses = np.asarray(data["poses"], dtype=np.float64)
    if poses.shape[0] != frame_count or poses.shape[1] < 3 * len(
        SMPLX_AMASS_JOINT_NAMES
    ):
        raise SMPLXAssemblyError(
            f"AMASS pose array does not match the imported timeline: {poses.shape}"
        )

    sampled_frames = _correspondence_frames(
        start_frame=start_frame, frame_count=frame_count
    )
    minimum_alignment = 1.0
    minimum_frame = sampled_frames[0]
    minimum_bone = SMPLX_AMASS_JOINT_NAMES[0]
    for frame in sampled_frames:
        bpy_module.context.scene.frame_set(frame)
        pose_row = poses[frame - start_frame]
        for joint_index, bone_name in enumerate(SMPLX_AMASS_JOINT_NAMES):
            expected = _axis_angle_quaternion(
                pose_row[3 * joint_index : 3 * joint_index + 3]
            )
            actual = np.asarray(
                tuple(_pose_bone(armature, bone_name).rotation_quaternion),
                dtype=np.float64,
            )
            if actual.shape != (4,) or not np.all(np.isfinite(actual)):
                raise SMPLXAssemblyError(
                    f"imported pose quaternion is invalid at frame {frame}, bone {bone_name}"
                )
            actual_norm = float(np.linalg.norm(actual))
            if actual_norm <= np.finfo(np.float64).eps:
                raise SMPLXAssemblyError(
                    f"imported pose quaternion is zero at frame {frame}, bone {bone_name}"
                )
            alignment = abs(float(np.dot(expected, actual / actual_norm)))
            if alignment < minimum_alignment:
                minimum_alignment = alignment
                minimum_frame = frame
                minimum_bone = bone_name
            if alignment < 1.0 - SMPLX_POSE_CORRESPONDENCE_TOLERANCE:
                raise SMPLXAssemblyError(
                    "AMASS pose correspondence failed at "
                    f"frame {frame}, bone {bone_name}: alignment={alignment:.8f}"
                )
    return {
        "sampled_frames": list(sampled_frames),
        "joint_count": len(SMPLX_AMASS_JOINT_NAMES),
        "minimum_quaternion_alignment": minimum_alignment,
        "minimum_alignment_frame": minimum_frame,
        "minimum_alignment_bone": minimum_bone,
        "tolerance": SMPLX_POSE_CORRESPONDENCE_TOLERANCE,
    }


def _default_save_scene(path: Path, bpy_module: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    result = bpy_module.ops.wm.save_as_mainfile(
        filepath=str(path), check_existing=False
    )
    if result != {"FINISHED"}:
        raise SMPLXAssemblyError(
            f"Blender failed to save {path}: {sorted(result)}"
        )


def _operator(bpy_module: Any) -> Any:
    try:
        operator = bpy_module.ops.object.smplx_add_animation
    except AttributeError as error:
        raise SMPLXAssemblyError(
            f"official SMPL-X operator is unavailable: {SMPLX_OPERATOR}"
        ) from error
    poll = getattr(operator, "poll", None)
    if callable(poll) and not poll():
        raise SMPLXAssemblyError(
            f"official SMPL-X operator cannot run in the current context: {SMPLX_OPERATOR}"
        )
    return operator


def _clear_active_object_before_import(bpy_module: Any) -> None:
    """Give the SMPL-X add-on an object-independent import context."""

    view_objects = bpy_module.context.view_layer.objects
    active = getattr(view_objects, "active", None)
    view_objects.active = None
    for obj in bpy_module.data.objects:
        try:
            obj.select_set(False)
        except (AttributeError, RuntimeError):
            pass
    if active is not None:
        try:
            active.select_set(False)
        except (AttributeError, RuntimeError):
            pass


def _new_actor_objects(before_ids: set[int], bpy_module: Any) -> tuple[Any, Any]:
    created = tuple(obj for obj in bpy_module.data.objects if id(obj) not in before_ids)
    armatures = tuple(obj for obj in created if getattr(obj, "type", None) == "ARMATURE")
    if len(armatures) != 1:
        raise SMPLXAssemblyError(
            f"SMPL-X import must create exactly one armature, found {len(armatures)}"
        )
    armature = armatures[0]
    meshes = tuple(
        obj
        for obj in created
        if getattr(obj, "type", None) == "MESH"
        and getattr(obj, "parent", None) is armature
    )
    if len(meshes) != 1:
        raise SMPLXAssemblyError(
            f"SMPL-X import must create exactly one skinned mesh, found {len(meshes)}"
        )
    bone_names = {
        getattr(bone, "name", name)
        for name, bone in (
            getattr(armature.pose, "bones", {}).items()
            if hasattr(getattr(armature.pose, "bones", {}), "items")
            else ((getattr(bone, "name", ""), bone) for bone in armature.pose.bones)
        )
    }
    if "pelvis" not in bone_names:
        raise SMPLXAssemblyError("imported SMPL-X armature has no pelvis bone")
    return armature, meshes[0]


def _active_action(armature: Any) -> Any:
    animation_data = getattr(armature, "animation_data", None)
    action = getattr(animation_data, "action", None)
    if action is None:
        raise SMPLXAssemblyError("imported SMPL-X armature has no active action")
    return action


def _copy_pose_action_clip(source: Any, destination: Any, frame_offset: int) -> None:
    """Append pose-bone curves, shifting importer-local frames into the scene."""

    destination_curves = {
        (curve.data_path, int(curve.array_index)): curve
        for curve in _action_fcurves(_active_action(destination))
    }
    for source_curve in _action_fcurves(_active_action(source)):
        if not str(source_curve.data_path).startswith('pose.bones['):
            continue
        key = (source_curve.data_path, int(source_curve.array_index))
        destination_curve = destination_curves.get(key)
        if destination_curve is None:
            raise SMPLXAssemblyError(
                f"SMPL-X clip introduced an unknown pose curve: {key}"
            )
        for source_point in source_curve.keyframe_points:
            point = destination_curve.keyframe_points.insert(
                float(source_point.co.x) + frame_offset,
                float(source_point.co.y),
                options={"FAST"},
            )
            point.interpolation = source_point.interpolation
            point.easing = source_point.easing
            point.handle_left_type = source_point.handle_left_type
            point.handle_right_type = source_point.handle_right_type
            point.handle_left = (
                float(source_point.handle_left.x) + frame_offset,
                float(source_point.handle_left.y),
            )
            point.handle_right = (
                float(source_point.handle_right.x) + frame_offset,
                float(source_point.handle_right.y),
            )
        destination_curve.update()


def import_smplx_animation_clip(
    animation_npz: str | Path,
    *,
    expected_frame_count: int,
    frame_offset: int,
    actor: SMPLXImportedActor | None = None,
    bpy_module: Any | None = None,
    amass_loader: Callable[..., Any] = np.load,
) -> SMPLXImportedActor:
    """Import one clip and append it to a permanent SMPL-X actor action."""

    if frame_offset < 0:
        raise ValueError("frame_offset must be nonnegative")
    if actor is None and frame_offset != 0:
        raise ValueError("the first SMPL-X clip must start at frame offset zero")
    bpy_module = (
        importlib.import_module("bpy") if bpy_module is None else bpy_module
    )
    animation_path = Path(animation_npz).expanduser().resolve()
    inspect_amass_npz(
        animation_path,
        expected_frame_count=expected_frame_count,
        expected_fps=SMPLX_TARGET_FPS,
        loader=amass_loader,
    )
    _clear_active_object_before_import(bpy_module)
    bpy_module.context.window_manager.smplx_tool.smplx_uv = SMPLX_UV_LAYOUT
    before_ids = {id(obj) for obj in bpy_module.data.objects}
    result = _operator(bpy_module)(
        filepath=str(animation_path),
        anim_format="AMASS",
        rest_position="SMPL-X",
        keyframe_corrective_pose_weights=False,
        target_framerate=SMPLX_TARGET_FPS,
    )
    if result != {"FINISHED"}:
        raise SMPLXAssemblyError(
            f"official SMPL-X animation import failed: {sorted(result)}"
        )
    temporary_armature, temporary_mesh = _new_actor_objects(before_ids, bpy_module)
    if actor is None:
        return SMPLXImportedActor(temporary_armature, temporary_mesh)

    temporary_action = _active_action(temporary_armature)
    _copy_pose_action_clip(temporary_armature, actor.armature, frame_offset)
    bpy_module.data.objects.remove(temporary_mesh, do_unlink=True)
    bpy_module.data.objects.remove(temporary_armature, do_unlink=True)
    bpy_module.data.actions.remove(temporary_action)
    return actor


def _foot_vertices_from_groups(mesh: Any) -> tuple[int, ...]:
    """Resolve sole candidates from the official SMPL-X skinning groups."""

    group_ids = {
        int(group.index)
        for group in mesh.vertex_groups
        if any(
            token in str(group.name).lower().replace("-", "_")
            for token in (
                "left_ankle",
                "right_ankle",
                "left_foot",
                "right_foot",
                "left_toe",
                "right_toe",
            )
        )
    }
    if not group_ids:
        raise SMPLXAssemblyError(
            "imported SMPL-X mesh has no foot or ankle vertex groups"
        )
    indices = tuple(
        int(vertex.index)
        for vertex in mesh.data.vertices
        if any(
            int(membership.group) in group_ids and float(membership.weight) > 0.0
            for membership in vertex.groups
        )
    )
    if not indices:
        raise SMPLXAssemblyError(
            "SMPL-X foot and ankle vertex groups contain no weighted vertices"
        )
    return indices


def _check_document(name: str, **details: Any) -> dict[str, Any]:
    return {"name": name, "valid": True, "details": details}


def _align_initial_pelvis_xy(
    armature: Any,
    requested_xy: np.ndarray,
    *,
    frame: int,
    bpy_module: Any,
) -> dict[str, Any]:
    scene = bpy_module.context.scene
    scene.frame_set(frame)
    depsgraph = bpy_module.context.evaluated_depsgraph_get()
    evaluated_armature = armature.evaluated_get(depsgraph)
    pelvis = evaluated_armature.pose.bones.get("pelvis")
    if pelvis is None:
        raise SMPLXAssemblyError("evaluated SMPL-X armature has no pelvis bone")
    pelvis_world = evaluated_armature.matrix_world @ pelvis.head
    evaluated_before = np.asarray(
        (pelvis_world.x, pelvis_world.y),
        dtype=np.float64,
    )
    offset = np.asarray(requested_xy, dtype=np.float64) - evaluated_before
    armature.location.x = float(armature.location.x) + float(offset[0])
    armature.location.y = float(armature.location.y) + float(offset[1])
    update = getattr(bpy_module.context.view_layer, "update", None)
    if callable(update):
        update()
    return {
        "requested_first_frame_xy": requested_xy.tolist(),
        "evaluated_first_frame_xy_before": evaluated_before.tolist(),
        "offset": offset.tolist(),
        "evaluated_first_frame_xy_after": (evaluated_before + offset).tolist(),
        "per_frame": False,
    }


def assemble_smplx_animation(
    config: SMPLXAssemblyConfig,
    *,
    imported_actor: SMPLXImportedActor | None = None,
    bpy_module: Any | None = None,
    frame_profile_sampler: Callable[
        [Any, Any, int, float, Any], SMPLXFrameProfile
    ] = _default_frame_profile_sampler,
    foot_height_sampler: Callable[
        [Any, Sequence[int], int, Any], Sequence[float]
    ] = _default_foot_height_sampler,
    keyframe_sampler: Callable[[Any], Iterable[float]] = _default_keyframe_sampler,
    scene_saver: Callable[[Path, Any], None] = _default_save_scene,
    hasher: Callable[[str | Path], str] = file_sha256,
    amass_loader: Callable[..., Any] = np.load,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> SMPLXAssemblyResult:
    """Import, ground, validate, and save one stable-topology SMPL-X actor."""

    if not isinstance(config, SMPLXAssemblyConfig):
        raise TypeError("config must be an SMPLXAssemblyConfig")
    bpy_module = (
        importlib.import_module("bpy") if bpy_module is None else bpy_module
    )
    source_before = hasher(config.source_scene)
    current_scene = Path(str(getattr(bpy_module.data, "filepath", ""))).resolve()
    if imported_actor is None and current_scene != config.source_scene:
        raise SMPLXAssemblyError(
            f"loaded Blender file is {current_scene}; expected {config.source_scene}"
        )

    amass = inspect_amass_npz(
        config.animation_npz,
        expected_frame_count=config.expected_frame_count,
        expected_fps=config.fps,
        loader=amass_loader,
    )
    operator_arguments = {
        "filepath": str(config.animation_npz),
        "anim_format": "AMASS",
        "rest_position": "SMPL-X",
        "keyframe_corrective_pose_weights": False,
        "target_framerate": config.fps,
    }
    if imported_actor is None:
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "actor",
                    "phase": "smplx_import",
                    "completed": 0,
                    "total": 1,
                }
            )
        imported_actor = import_smplx_animation_clip(
            config.animation_npz,
            expected_frame_count=config.expected_frame_count,
            frame_offset=0,
            bpy_module=bpy_module,
            amass_loader=amass_loader,
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "actor",
                    "phase": "smplx_import",
                    "completed": 1,
                    "total": 1,
                }
            )
    armature, mesh = imported_actor.armature, imported_actor.mesh

    scene = bpy_module.context.scene
    scene.render.fps = config.fps
    scene.render.fps_base = 1.0
    scene.frame_start = config.start_frame
    scene.frame_end = config.end_frame
    scene.frame_set(config.start_frame)
    validate_exact_frame_set(
        keyframe_sampler(armature),
        start_frame=config.start_frame,
        frame_count=config.expected_frame_count,
    )
    pose_correspondence = _validate_amass_pose_correspondence(
        armature,
        config.animation_npz,
        start_frame=config.start_frame,
        frame_count=config.expected_frame_count,
        bpy_module=bpy_module,
    )
    xy_correction = _align_initial_pelvis_xy(
        armature,
        _first_amass_translation_xy(config.animation_npz, amass_loader),
        frame=config.start_frame,
        bpy_module=bpy_module,
    )

    total_profile_frames = config.end_frame - config.start_frame + 1
    profile_stride = max(1, total_profile_frames // 100)

    def sample_profile(frame: int, topology: TopologySignature | None) -> SMPLXFrameProfile:
        if topology is None:
            profile = frame_profile_sampler(
                mesh,
                armature,
                frame,
                config.support_height,
                bpy_module,
            )
        else:
            profile = frame_profile_sampler(
                mesh,
                armature,
                frame,
                config.support_height,
                bpy_module,
                topology,
            )
        return profile

    def sample_profiles(topology: TopologySignature | None) -> tuple[SMPLXFrameProfile, ...]:
        profiles: list[SMPLXFrameProfile] = []
        for index, frame in enumerate(
            range(config.start_frame, config.end_frame + 1),
            start=1,
        ):
            profiles.append(sample_profile(frame, topology))
            if progress_callback is not None and (
                index == 1
                or index == total_profile_frames
                or index % profile_stride == 0
            ):
                progress_callback(
                    {
                        "kind": "actor",
                        "phase": "frame_profile_sampling",
                        "completed": index,
                        "total": total_profile_frames,
                        "frame": frame,
                        "start_frame": config.start_frame,
                        "end_frame": config.end_frame,
                    }
                )
        return tuple(profiles)

    if not config.evaluate_frame_profiles:
        topology = _evaluated_connectivity_signature(
            mesh,
            config.start_frame,
            bpy_module,
        )
        profiles_before_grounding = (sample_profile(config.start_frame, topology),)
    elif frame_profile_sampler is _default_frame_profile_sampler:
        topology = _evaluated_connectivity_signature(
            mesh,
            config.start_frame,
            bpy_module,
        )
        profiles_before_grounding = sample_profiles(topology)
    else:
        profiles_before_grounding = sample_profiles(None)
        topology = validate_stable_topology(
            tuple(profile.topology for profile in profiles_before_grounding)
        )
    if progress_callback is not None:
        progress_callback(
            {
                "kind": "actor",
                "phase": "smplx_grounding",
                "completed": 0,
                "total": 1,
            }
        )
    foot_vertex_indices: tuple[int, ...] = ()
    foot_heights_before: Sequence[float] = ()
    if config.grounding_offset_override is None:
        foot_vertex_indices = (
            _foot_vertices_from_groups(mesh)
            if config.foot_vertex_indices is None
            else config.foot_vertex_indices
        )
        if max(foot_vertex_indices) >= topology.vertex_count:
            raise SMPLXAssemblyError(
                f"foot vertex index {max(foot_vertex_indices)} exceeds "
                f"SMPL-X vertex count {topology.vertex_count}"
            )
        foot_heights_before = foot_height_sampler(
            mesh, foot_vertex_indices, config.start_frame, bpy_module
        )
        grounding_offset = constant_grounding_offset(
            foot_heights_before, config.support_height
        )
    else:
        grounding_offset = config.grounding_offset_override
    armature.location.z = float(armature.location.z) + grounding_offset
    update = getattr(bpy_module.context.view_layer, "update", None)
    if callable(update):
        update()
    grounded_height = None
    if config.grounding_offset_override is None:
        foot_heights_after = foot_height_sampler(
            mesh, foot_vertex_indices, config.start_frame, bpy_module
        )
        grounded_height = float(
            np.min(np.asarray(foot_heights_after, dtype=np.float64))
        )
        if not math.isclose(
            grounded_height,
            config.support_height,
            rel_tol=0.0,
            abs_tol=config.grounding_tolerance,
        ):
            raise SMPLXAssemblyError(
                f"constant grounding left feet at {grounded_height}, "
                f"expected {config.support_height}"
            )
    if progress_callback is not None:
        progress_callback(
            {
                "kind": "actor",
                "phase": "smplx_grounding",
                "completed": 1,
                "total": 1,
            }
        )

    frame_profiles = tuple(
        profile.translated_z(grounding_offset)
        for profile in profiles_before_grounding
    )
    envelope_summary = summarize_generated_envelope(
        (
            GeneratedEnvelopeSample(
                frame=profile.frame,
                horizontal_radius=profile.horizontal_radius,
                grounded_body_height=profile.support_relative_top,
            )
            for profile in frame_profiles
        ),
    )
    envelope_observed = {
        "maximum_horizontal_radius_metres": envelope_summary.maximum_horizontal_radius,
        "maximum_horizontal_radius_frame": envelope_summary.maximum_horizontal_radius_frame,
        "maximum_grounded_body_height_metres": (
            envelope_summary.maximum_grounded_body_height
        ),
        "maximum_grounded_body_height_frame": (
            envelope_summary.maximum_grounded_body_height_frame
        ),
    }

    if int(scene.render.fps) != config.fps or not math.isclose(
        float(scene.render.fps_base), 1.0, abs_tol=1e-12
    ):
        raise SMPLXAssemblyError("Blender scene timebase is not exactly 30 fps")
    if (int(scene.frame_start), int(scene.frame_end)) != (
        config.start_frame,
        config.end_frame,
    ):
        raise SMPLXAssemblyError("Blender scene frame range changed during assembly")
    if hasher(config.source_scene) != source_before:
        raise SMPLXAssemblyError("source scene changed during SMPL-X assembly")

    if progress_callback is not None:
        progress_callback(
            {
                "kind": "actor",
                "phase": "smplx_finalize",
                "completed": 0,
                "total": 1,
            }
        )
    target = camera_target_spec(armature_name=str(armature.name))
    scene.frame_set(config.start_frame)
    output_sha256 = None
    if config.save_scene:
        scene_saver(config.output_scene, bpy_module)
        if not config.output_scene.is_file():
            raise SMPLXAssemblyError(f"scene saver did not create {config.output_scene}")
        _require_blend_file(config.output_scene, "output_scene")
        if hasher(config.source_scene) != source_before:
            raise SMPLXAssemblyError("source scene changed while saving derived scene")
        output_sha256 = hasher(config.output_scene)

    checks = [
        _check_document("official_operator", idname=SMPLX_OPERATOR),
        _check_document("model_file", path=str(config.model_file)),
        _check_document("source_preserved", sha256=source_before),
        _check_document("amass_input", **amass.to_dict()),
        _check_document("amass_pose_correspondence", **pose_correspondence),
        _check_document(
            "scene_timebase",
            fps=config.fps,
            fps_base=1.0,
            start_frame=config.start_frame,
            end_frame=config.end_frame,
        ),
        _check_document("stable_topology", **topology.to_dict()),
        _check_document("one_time_xy_correction", **xy_correction),
        _check_document(
            "constant_initial_grounding",
            support_height=config.support_height,
            foot_vertex_count=len(foot_vertex_indices),
            foot_vertex_source=(
                "smplx_skinning_groups"
                if config.foot_vertex_indices is None
                else "configured_indices"
            ),
            initial_minimum_height=(
                None
                if not foot_heights_before
                else float(np.min(foot_heights_before))
            ),
            offset=grounding_offset,
            grounded_minimum_height=grounded_height,
            offset_source=(
                "initial_floor_contact"
                if config.grounding_offset_override is None
                else "inherited_full_sequence"
            ),
            per_frame_grounding=False,
        ),
    ]
    if config.evaluate_frame_profiles:
        checks.append(
            _check_document(
                "generated_envelope",
                specification=AUDITED_SMPLX_ENVELOPE.to_dict(),
                observed=envelope_observed,
            )
        )
    validation: dict[str, Any] = {
        "schema_version": SMPLX_ASSEMBLY_SCHEMA_VERSION,
        "valid": True,
        "checks": tuple(checks),
    }
    recipe: dict[str, Any] = {
        "schema_version": SMPLX_ASSEMBLY_SCHEMA_VERSION,
        "adapter": "official_smplx_blender_addon",
        "source": {
            "scene": str(config.source_scene),
            "sha256": source_before,
            "preserved": True,
        },
        "output": {
            "scene": str(config.output_scene),
            "saved": config.save_scene,
            "sha256": output_sha256,
        },
        "assets": {
            "animation_npz": str(config.animation_npz),
            "model_file": str(config.model_file),
        },
        "operator": {
            "idname": SMPLX_OPERATOR,
            "arguments": operator_arguments,
            "uv_layout": SMPLX_UV_LAYOUT,
        },
        "actor": {
            "armature": str(armature.name),
            "mesh": str(mesh.name),
            "amass": amass.to_dict(),
            "topology": topology.to_dict(),
        },
        "timeline": {
            "fps": config.fps,
            "start_frame": config.start_frame,
            "end_frame": config.end_frame,
            "frame_count": config.expected_frame_count,
        },
        "grounding": next(
            check["details"]
            for check in checks
            if check["name"] == "constant_initial_grounding"
        ),
        "xy_correction": xy_correction,
        "envelope": {
            "specification": AUDITED_SMPLX_ENVELOPE.to_dict(),
            "observed": envelope_observed,
        },
        "camera_target": target.to_dict(),
    }
    if progress_callback is not None:
        progress_callback(
            {
                "kind": "actor",
                "phase": "smplx_finalize",
                "completed": 1,
                "total": 1,
            }
        )
    return SMPLXAssemblyResult(
        armature=armature,
        mesh=mesh,
        grounding_offset=grounding_offset,
        topology=topology,
        frame_profiles=frame_profiles,
        envelope_summary=envelope_summary,
        camera_target=target,
        recipe=recipe,
        validation=validation,
    )
