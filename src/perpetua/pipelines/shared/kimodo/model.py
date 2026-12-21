# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Pinned, dependency-light contract for NVIDIA Kimodo-SMPLX-RP-v1."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from perpetua.pipelines.shared.contracts.actor_scene import MODEL_ID

__all__ = [
    "FPS",
    "MAX_SEGMENT_FRAMES",
    "MODEL_ID",
    "MOTION_KEYS",
    "UPSTREAM_COMMIT",
    "MotionShape",
    "blender_to_kimodo_points",
    "validate_motion_dict",
]

UPSTREAM_COMMIT = "1aece8c124d73d255ceff5086d983b844c9f4e94"
FPS = 30
MAX_SEGMENT_FRAMES = 300

MOTION_KEYS = frozenset(
    {
        "posed_joints",
        "global_rot_mats",
        "local_rot_mats",
        "foot_contacts",
        "smooth_root_pos",
        "root_positions",
        "global_root_heading",
    }
)

_ROTATION_KEYS = ("global_rot_mats", "local_rot_mats")
_BLENDER_KIMODO_BASIS = np.array(
    ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    dtype=np.float64,
)


@dataclass(frozen=True)
class MotionShape:
    """Frame and joint dimensions of a validated Kimodo motion."""

    frames: int
    joints: int


def _expected_dimension(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _float_array(
    motion: Mapping[str, np.ndarray],
    key: str,
    shape: tuple[int | None, ...],
) -> np.ndarray:
    value = motion[key]
    if not isinstance(value, np.ndarray):
        raise TypeError(f"motion[{key!r}] must be a NumPy array")
    if not np.issubdtype(value.dtype, np.floating):
        raise TypeError(f"motion[{key!r}] must have a floating dtype")
    if value.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(value.shape, shape)
    ):
        raise ValueError(f"motion[{key!r}] has invalid shape {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"motion[{key!r}] contains non-finite values")
    return value


def validate_motion_dict(
    motion: Mapping[str, np.ndarray],
    *,
    expected_frames: int | None = None,
    expected_joints: int | None = None,
    rotation_tolerance: float = 1e-4,
) -> MotionShape:
    """Validate the arrays emitted by NVIDIA Kimodo's default NPZ export."""

    if not isinstance(motion, Mapping):
        raise TypeError("motion must be a mapping")
    keys = frozenset(motion)
    if keys != MOTION_KEYS:
        missing = sorted(MOTION_KEYS - keys)
        extra = sorted(keys - MOTION_KEYS)
        raise ValueError(f"motion keys mismatch; missing={missing}, extra={extra}")

    posed = _float_array(motion, "posed_joints", (None, None, 3))
    frames, joints = posed.shape[:2]
    if frames < 1 or joints < 1:
        raise ValueError("motion must contain at least one frame and one joint")
    required_frames = _expected_dimension(expected_frames, "expected_frames")
    required_joints = _expected_dimension(expected_joints, "expected_joints")
    if required_frames is not None and frames != required_frames:
        raise ValueError(f"expected {required_frames} frames, got {frames}")
    if required_joints is not None and joints != required_joints:
        raise ValueError(f"expected {required_joints} joints, got {joints}")

    identity = np.eye(3)
    for key in _ROTATION_KEYS:
        rotations = _float_array(motion, key, (frames, joints, 3, 3))
        gram = np.matmul(np.swapaxes(rotations, -1, -2), rotations)
        if not np.allclose(gram, identity, atol=rotation_tolerance, rtol=0.0):
            raise ValueError(f"motion[{key!r}] contains non-orthonormal rotations")
        if not np.allclose(
            np.linalg.det(rotations),
            1.0,
            atol=rotation_tolerance,
            rtol=0.0,
        ):
            raise ValueError(f"motion[{key!r}] contains improper rotations")

    _float_array(motion, "smooth_root_pos", (frames, 3))
    _float_array(motion, "root_positions", (frames, 3))
    heading = _float_array(motion, "global_root_heading", (frames, 2))
    if np.any(np.linalg.norm(heading, axis=1) <= 0.0):
        raise ValueError("global_root_heading cannot contain zero directions")

    contacts = motion["foot_contacts"]
    if not isinstance(contacts, np.ndarray):
        raise TypeError("motion['foot_contacts'] must be a NumPy array")
    if contacts.shape != (frames, 4):
        raise ValueError(f"motion['foot_contacts'] has invalid shape {contacts.shape}")
    if not (
        np.issubdtype(contacts.dtype, np.bool_)
        or np.issubdtype(contacts.dtype, np.integer)
        or np.issubdtype(contacts.dtype, np.floating)
    ):
        raise TypeError("motion['foot_contacts'] must have a numeric or bool dtype")
    if not np.all(np.isfinite(contacts)):
        raise ValueError("motion['foot_contacts'] contains non-finite values")
    if not np.all((contacts == 0) | (contacts == 1)):
        raise ValueError("motion['foot_contacts'] must be binary")
    return MotionShape(frames=frames, joints=joints)


def blender_to_kimodo_points(points: np.ndarray) -> np.ndarray:
    """Map Blender ``(X, Y, Z-up)`` points to Kimodo ``(-X, Y-up, Z)``."""

    points = np.asarray(points)
    if not np.issubdtype(points.dtype, np.floating):
        raise TypeError("points must have a floating dtype")
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError("points must end in three coordinates")
    if not np.all(np.isfinite(points)):
        raise ValueError("points contain non-finite values")
    return np.matmul(points, _BLENDER_KIMODO_BASIS.T).astype(
        points.dtype,
        copy=False,
    )
