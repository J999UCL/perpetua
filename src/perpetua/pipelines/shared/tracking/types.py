# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Immutable contracts for global multi-view point tracking."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DescriptorKind",
    "DescriptorTable",
    "PointCategory",
    "TrackingConfig",
]


class DescriptorKind(IntEnum):
    WORLD = 0
    OBJECT_LOCAL = 1
    BARYCENTRIC = 2


class PointCategory(IntEnum):
    ACTOR = 0
    SCENE = 1
    DYNAMIC_OBJECT = 2


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _positive(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


@dataclass(frozen=True)
class TrackingConfig:
    """Sampling and frame contract for one synchronized sequence."""

    start_frame: int
    end_frame: int
    fps: float
    camera_names: tuple[str, ...]
    points_per_view: int = 5120
    actor_fraction: float = 0.30
    anchor_interval_seconds: float = 60.0
    seed: int = 0
    actor_oversample_factor: float = 2.0
    deduplication_radius_m: float = 0.005
    stable_border_pixels: int = 2
    visibility_depth_abs_m: float = 0.005
    visibility_depth_relative: float = 0.001
    source_projection_tolerance_px: float = 0.25
    backend: Literal["numpy", "warp"] = "numpy"
    device: str = "cuda:0"
    visibility_batch_frames: int = 32
    visibility_method: Literal["depth", "raycast"] = "depth"

    def __post_init__(self) -> None:
        start = _integer(self.start_frame, "start_frame", 0)
        end = _integer(self.end_frame, "end_frame", 0)
        if end < start:
            raise ValueError("end_frame must not precede start_frame")
        cameras = tuple(self.camera_names)
        if not cameras:
            raise ValueError("camera_names must contain at least one camera")
        if any(not isinstance(name, str) or not name for name in cameras):
            raise ValueError("camera names must be non-empty strings")
        if len(set(cameras)) != len(cameras):
            raise ValueError("camera names must be unique")
        actor_fraction = float(self.actor_fraction)
        if not math.isfinite(actor_fraction) or not 0.0 < actor_fraction < 1.0:
            raise ValueError("actor_fraction must be in (0, 1)")
        seed = _integer(self.seed, "seed", 0)
        border = _integer(self.stable_border_pixels, "stable_border_pixels", 1)
        if self.backend not in ("numpy", "warp"):
            raise ValueError("backend must be 'numpy' or 'warp'")
        if self.visibility_method not in ("depth", "raycast"):
            raise ValueError("visibility_method must be depth or raycast")
        if self.visibility_method == "raycast" and self.backend != "warp":
            raise ValueError("raycast visibility requires the Warp backend")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a non-empty string")
        if self.backend == "warp" and not self.device.startswith("cuda:"):
            raise ValueError("Warp tracking requires a CUDA device")

        object.__setattr__(self, "start_frame", start)
        object.__setattr__(self, "end_frame", end)
        object.__setattr__(self, "fps", _positive(self.fps, "fps"))
        object.__setattr__(self, "camera_names", cameras)
        object.__setattr__(
            self,
            "points_per_view",
            _integer(self.points_per_view, "points_per_view", 1),
        )
        object.__setattr__(self, "actor_fraction", actor_fraction)
        object.__setattr__(
            self,
            "anchor_interval_seconds",
            _positive(self.anchor_interval_seconds, "anchor_interval_seconds"),
        )
        object.__setattr__(self, "seed", seed)
        object.__setattr__(
            self,
            "actor_oversample_factor",
            _positive(self.actor_oversample_factor, "actor_oversample_factor"),
        )
        object.__setattr__(
            self,
            "deduplication_radius_m",
            _positive(self.deduplication_radius_m, "deduplication_radius_m"),
        )
        object.__setattr__(self, "stable_border_pixels", border)
        object.__setattr__(
            self,
            "visibility_batch_frames",
            _integer(
                self.visibility_batch_frames,
                "visibility_batch_frames",
                1,
            ),
        )
        object.__setattr__(
            self,
            "visibility_depth_abs_m",
            _positive(self.visibility_depth_abs_m, "visibility_depth_abs_m"),
        )
        object.__setattr__(
            self,
            "visibility_depth_relative",
            _positive(self.visibility_depth_relative, "visibility_depth_relative"),
        )
        object.__setattr__(
            self,
            "source_projection_tolerance_px",
            _positive(
                self.source_projection_tolerance_px,
                "source_projection_tolerance_px",
            ),
        )

    @property
    def frames(self) -> tuple[int, ...]:
        return tuple(range(self.start_frame, self.end_frame + 1))

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame + 1

    @property
    def view_count(self) -> int:
        return len(self.camera_names)

    @property
    def scene_points_per_view(self) -> int:
        return int(round(self.points_per_view * (1.0 - self.actor_fraction)))

    @property
    def maximum_point_count(self) -> int:
        return self.points_per_view * self.view_count


@dataclass(frozen=True)
class DescriptorTable:
    """Columnar attachment descriptors suitable for deterministic NPZ storage."""

    kinds: NDArray[np.uint8]
    categories: NDArray[np.uint8]
    object_names: NDArray[np.str_]
    positions: NDArray[np.float64]
    face_indices: NDArray[np.int64]
    triangle_vertices: NDArray[np.int64]
    barycentric: NDArray[np.float64]
    source_views: NDArray[np.int32]
    source_frames: NDArray[np.int32]
    source_pixels_xy: NDArray[np.float64]

    def __post_init__(self) -> None:
        arrays = {
            "kinds": np.asarray(self.kinds, dtype=np.uint8),
            "categories": np.asarray(self.categories, dtype=np.uint8),
            "object_names": np.asarray(self.object_names, dtype=np.str_),
            "positions": np.asarray(self.positions, dtype=np.float64),
            "face_indices": np.asarray(self.face_indices, dtype=np.int64),
            "triangle_vertices": np.asarray(self.triangle_vertices, dtype=np.int64),
            "barycentric": np.asarray(self.barycentric, dtype=np.float64),
            "source_views": np.asarray(self.source_views, dtype=np.int32),
            "source_frames": np.asarray(self.source_frames, dtype=np.int32),
            "source_pixels_xy": np.asarray(self.source_pixels_xy, dtype=np.float64),
        }
        point_count = len(arrays["kinds"])
        expected = {
            "kinds": (point_count,),
            "categories": (point_count,),
            "object_names": (point_count,),
            "positions": (point_count, 3),
            "face_indices": (point_count,),
            "triangle_vertices": (point_count, 3),
            "barycentric": (point_count, 3),
            "source_views": (point_count,),
            "source_frames": (point_count,),
            "source_pixels_xy": (point_count, 2),
        }
        for name, array in arrays.items():
            if array.shape != expected[name]:
                raise ValueError(
                    f"{name} must have shape {expected[name]}; got {array.shape}"
                )
            if array.dtype.kind in "fc" and not np.all(np.isfinite(array)):
                raise ValueError(f"{name} contains non-finite values")
            array = np.array(array, copy=True, order="C")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if not set(np.unique(self.kinds)).issubset(
            {int(item) for item in DescriptorKind}
        ):
            raise ValueError("kinds contains an unknown descriptor kind")
        if not set(np.unique(self.categories)).issubset(
            {int(item) for item in PointCategory}
        ):
            raise ValueError("categories contains an unknown point category")
        bary_mask = self.kinds == DescriptorKind.BARYCENTRIC
        if np.any(self.face_indices[bary_mask] < 0) or np.any(
            self.triangle_vertices[bary_mask] < 0
        ):
            raise ValueError(
                "barycentric descriptors require valid face and vertex indices"
            )
        if np.any(~np.isclose(self.barycentric[bary_mask].sum(axis=1), 1.0, atol=1e-6)):
            raise ValueError("barycentric weights must sum to one")

    def __len__(self) -> int:
        return len(self.kinds)

    def take(self, indices: Any) -> "DescriptorTable":
        indices = np.asarray(indices)
        return DescriptorTable(
            **{name: getattr(self, name)[indices] for name in self.__dataclass_fields__}
        )

    def save(self, path: str | Path, metadata: dict[str, Any]) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            destination,
            **{name: getattr(self, name) for name in self.__dataclass_fields__},
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )

    @classmethod
    def load(cls, path: str | Path) -> tuple["DescriptorTable", dict[str, Any]]:
        with np.load(Path(path), allow_pickle=False) as archive:
            table = cls(**{name: archive[name] for name in cls.__dataclass_fields__})
            metadata = json.loads(str(archive["metadata_json"].item()))
        if not isinstance(metadata, dict):
            raise ValueError("descriptor metadata must be a JSON object")
        return table, metadata
