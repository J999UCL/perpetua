"""Array contracts for indoor SDF-Adam camera planning."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _float_array(value: object, shape: tuple[int, ...] | None = None) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if shape is not None and array.shape != shape:
        raise ValueError(f"expected shape {shape}; got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("array contains non-finite values")
    result = np.array(array, dtype=np.float64, copy=True, order="C")
    result.setflags(write=False)
    return result


def _int_array(value: object, shape: tuple[int, ...] | None = None) -> IntArray:
    array = np.asarray(value)
    if array.dtype.kind not in "iu":
        raise TypeError("expected an integer array")
    result = np.ascontiguousarray(array, dtype=np.int64)
    if shape is not None and result.shape != shape:
        raise ValueError(f"expected shape {shape}; got {result.shape}")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class TriangleMesh:
    vertices: FloatArray
    faces: IntArray

    def __post_init__(self) -> None:
        vertices = _float_array(self.vertices)
        faces = _int_array(self.faces)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
            raise ValueError("vertices must have shape (N, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
            raise ValueError("faces must have shape (M, 3)")
        if np.any(faces < 0) or np.any(faces >= len(vertices)):
            raise ValueError("faces contain invalid vertex indices")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)

    @property
    def triangles(self) -> IntArray:
        return self.faces


@dataclass(frozen=True)
class MultiActorMotion:
    """Per-actor world-space bounding boxes shared across every camera view."""

    bounds_min: FloatArray
    bounds_max: FloatArray

    def __post_init__(self) -> None:
        bounds_min = _float_array(self.bounds_min)
        if bounds_min.ndim != 3 or bounds_min.shape[-1] != 3:
            raise ValueError("bounds_min must have shape (actors, frames, 3)")
        bounds_max = _float_array(self.bounds_max, bounds_min.shape)
        if np.any(bounds_min > bounds_max):
            raise ValueError("actor bounds are reversed")
        object.__setattr__(self, "bounds_min", bounds_min)
        object.__setattr__(self, "bounds_max", bounds_max)

    @property
    def actor_count(self) -> int:
        return self.bounds_min.shape[0]

    @property
    def frame_count(self) -> int:
        return self.bounds_min.shape[1]

    @property
    def centers(self) -> FloatArray:
        return (self.bounds_min + self.bounds_max) * 0.5


@dataclass(frozen=True)
class CameraPathBatch:
    frames: IntArray
    positions: FloatArray

    def __post_init__(self) -> None:
        frames = _int_array(self.frames)
        positions = _float_array(self.positions)
        if positions.ndim != 4 or positions.shape[-1] != 3:
            raise ValueError(
                "positions must have shape (population, views, frames, 3)"
            )
        if len(frames) != positions.shape[2]:
            raise ValueError("frames do not match trajectory samples")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "positions", positions)


@dataclass(frozen=True)
class CameraTrajectory:
    view_index: int
    frames: IntArray
    positions: FloatArray
    aim_targets: FloatArray
    rolls: FloatArray
    lens_mm: float = 50.0

    def __post_init__(self) -> None:
        frames = _int_array(self.frames)
        count = len(frames)
        object.__setattr__(self, "frames", frames)
        object.__setattr__(
            self, "positions", _float_array(self.positions, (count, 3))
        )
        object.__setattr__(
            self, "aim_targets", _float_array(self.aim_targets, (count, 3))
        )
        object.__setattr__(self, "rolls", _float_array(self.rolls, (count,)))


@dataclass(frozen=True)
class CameraPlan:
    trajectories: tuple[CameraTrajectory, ...]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        trajectories = tuple(self.trajectories)
        if not trajectories:
            raise ValueError("camera plan must contain trajectories")
        if len({item.view_index for item in trajectories}) != len(trajectories):
            raise ValueError("camera view indices must be unique")
        if any(
            not np.array_equal(item.frames, trajectories[0].frames)
            for item in trajectories[1:]
        ):
            raise ValueError("camera trajectories must be synchronized")
        object.__setattr__(self, "trajectories", trajectories)
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics))
        )

    @property
    def view_count(self) -> int:
        return len(self.trajectories)


class CameraPlanningError(RuntimeError):
    """Raised when optimization cannot produce a fully valid camera plan."""


__all__ = [
    "CameraPathBatch",
    "CameraPlan",
    "CameraPlanningError",
    "CameraTrajectory",
    "MultiActorMotion",
    "TriangleMesh",
]
