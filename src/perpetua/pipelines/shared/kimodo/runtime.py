# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Dependency-isolated GPU runtime for official Kimodo-SMPLX generation.

The module-level code depends only on NumPy and the local dependency-light
Kimodo contracts. PyTorch and NVIDIA Kimodo are imported only after the CLI has
validated its request, so this module can be imported by Blender and test
processes that do not install the GPU runtime.

JSON requests use the documented nested ``constraint`` object. For NPZ
requests, ``constraint`` is a scalar JSON string and all other fields retain
their JSON names.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TextIO

import numpy as np

from .model import (
    FPS,
    MAX_SEGMENT_FRAMES,
    MODEL_ID,
    UPSTREAM_COMMIT,
    validate_motion_dict,
)

__all__ = [
    "RUNTIME_SCHEMA_VERSION",
    "KimodoRuntimeRequest",
    "KimodoBatchRuntimeRequest",
    "NvidiaKimodoRuntime",
    "Root2DConstraint",
    "canonicalize_amass_npz",
    "load_batch_runtime_request",
    "load_runtime_request",
    "main",
    "run_batch_runtime",
    "run_runtime",
    "serve_runtime_requests",
]

RUNTIME_SCHEMA_VERSION = 3
RUNTIME_RESPONSE_PREFIX = "PERPETUA_KIMODO_RESPONSE "
_RESOLVED_MODEL_NAME = "kimodo-smplx-rp"
EXPECTED_JOINTS = 22
_REQUEST_FIELDS = frozenset(
    {
        "schema_version",
        "model_name",
        "prompts",
        "segment_frames",
        "num_transition_frames",
        "boundary_keyframes",
        "denoising_steps",
        "candidate_seeds",
        "first_heading_angle",
        "constraint",
        "output_dir",
        "continuation_motion_path",
        "successor_motion_path",
    }
)
# boundary_keyframes is optional so a request written before it was split out of
# num_transition_frames still loads, at the two-keyframe default.
_REQUIRED_REQUEST_FIELDS = _REQUEST_FIELDS - {
    "successor_motion_path",
    "boundary_keyframes",
}
_AMASS_POSE_FIELDS = (
    "root_orient",
    "pose_body",
    "pose_jaw",
    "pose_eye",
    "pose_hand",
)


def _strict_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _path_string(path: Path | None) -> str | None:
    return None if path is None else str(path.resolve())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(document, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@dataclass(frozen=True)
class Root2DConstraint:
    frame_indices: tuple[int, ...]
    smooth_root_2d: np.ndarray
    global_root_heading: np.ndarray | None = None

    def __post_init__(self) -> None:
        frame_indices = tuple(
            _strict_int(value, "constraint.frame_indices value")
            for value in self.frame_indices
        )
        if not frame_indices:
            raise ValueError("constraint.frame_indices cannot be empty")
        if any(left >= right for left, right in zip(frame_indices, frame_indices[1:])):
            raise ValueError("constraint.frame_indices must be strictly increasing")

        smooth_root_2d = np.asarray(self.smooth_root_2d, dtype=np.float32)
        if smooth_root_2d.shape != (len(frame_indices), 2):
            raise ValueError(
                "constraint.smooth_root_2d must have shape "
                f"({len(frame_indices)}, 2), got {smooth_root_2d.shape}"
            )
        if not np.all(np.isfinite(smooth_root_2d)):
            raise ValueError("constraint.smooth_root_2d contains non-finite values")

        global_root_heading = self.global_root_heading
        if global_root_heading is not None:
            global_root_heading = np.asarray(global_root_heading, dtype=np.float32)
            if global_root_heading.shape != (len(frame_indices), 2):
                raise ValueError(
                    "constraint.global_root_heading must have shape "
                    f"({len(frame_indices)}, 2), got {global_root_heading.shape}"
                )
            if not np.all(np.isfinite(global_root_heading)):
                raise ValueError(
                    "constraint.global_root_heading contains non-finite values"
                )
            if np.any(np.linalg.norm(global_root_heading, axis=1) <= 0.0):
                raise ValueError(
                    "constraint.global_root_heading cannot contain zero directions"
                )

        object.__setattr__(self, "frame_indices", frame_indices)
        object.__setattr__(self, "smooth_root_2d", smooth_root_2d)
        object.__setattr__(self, "global_root_heading", global_root_heading)

    def to_dict(self) -> dict[str, Any]:
        document = {
            "frame_indices": list(self.frame_indices),
            "smooth_root_2d": self.smooth_root_2d.tolist(),
        }
        if self.global_root_heading is not None:
            document["global_root_heading"] = self.global_root_heading.tolist()
        return document


@dataclass(frozen=True)
class KimodoRuntimeRequest:
    schema_version: int
    model_name: str
    prompts: tuple[str, ...]
    segment_frames: tuple[int, ...]
    num_transition_frames: int
    denoising_steps: int
    candidate_seeds: tuple[int, ...]
    first_heading_angle: float
    constraint: Root2DConstraint
    output_dir: Path
    continuation_motion_path: Path | None
    successor_motion_path: Path | None = None
    # Poses pinned to the neighbouring motion at each end of a repaired span. Separate
    # from num_transition_frames because that is a blend width and this is keyframing.
    boundary_keyframes: int = 2

    def __post_init__(self) -> None:
        schema_version = _strict_int(self.schema_version, "schema_version", minimum=1)
        if schema_version != RUNTIME_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must equal {RUNTIME_SCHEMA_VERSION}, got {schema_version}"
            )

        model_name = _nonempty_string(self.model_name, "model_name")
        if model_name != MODEL_ID:
            raise ValueError(f"model_name must equal {MODEL_ID!r}")

        if not isinstance(self.prompts, (list, tuple)) or not self.prompts:
            raise ValueError("prompts must be a nonempty list or tuple")
        prompts = tuple(_nonempty_string(prompt, "prompt") for prompt in self.prompts)
        if (
            not isinstance(self.segment_frames, (list, tuple))
            or not self.segment_frames
        ):
            raise ValueError("segment_frames must be a nonempty list or tuple")
        segment_frames = tuple(
            _strict_int(frame_count, "segment frame count", minimum=1)
            for frame_count in self.segment_frames
        )
        if len(segment_frames) != len(prompts):
            raise ValueError("segment_frames must have the same length as prompts")
        if any(frame_count > MAX_SEGMENT_FRAMES for frame_count in segment_frames):
            raise ValueError(f"segment frame counts cannot exceed {MAX_SEGMENT_FRAMES}")
        num_transition_frames = _strict_int(
            self.num_transition_frames, "num_transition_frames", minimum=1
        )
        boundary_keyframes = _strict_int(
            self.boundary_keyframes, "boundary_keyframes", minimum=1
        )
        if any(boundary_keyframes > frame_count for frame_count in segment_frames):
            raise ValueError(
                "boundary_keyframes cannot exceed any segment frame count"
            )
        object.__setattr__(self, "boundary_keyframes", boundary_keyframes)
        if len(segment_frames) > 1 and any(
            num_transition_frames >= frame_count for frame_count in segment_frames
        ):
            raise ValueError(
                "num_transition_frames must be less than every segment frame count"
            )
        denoising_steps = _strict_int(
            self.denoising_steps, "denoising_steps", minimum=1
        )
        candidate_seeds = tuple(
            _strict_int(seed, "candidate seed") for seed in self.candidate_seeds
        )
        if not candidate_seeds:
            raise ValueError("candidate_seeds cannot be empty")
        if len(set(candidate_seeds)) != len(candidate_seeds):
            raise ValueError("candidate_seeds must be unique")
        if any(seed >= 2**31 for seed in candidate_seeds):
            raise ValueError("candidate seeds must be less than 2**31")
        total_frames = sum(segment_frames)
        if self.constraint.frame_indices != tuple(range(total_frames)):
            raise ValueError(
                "Kimodo root constraints must provide one target for every frame"
            )

        output_dir = Path(self.output_dir).expanduser().resolve()
        if output_dir.exists() and not output_dir.is_dir():
            raise NotADirectoryError(output_dir)
        continuation = self.continuation_motion_path
        if continuation is not None:
            continuation = Path(continuation).expanduser().resolve()
        successor = self.successor_motion_path
        if successor is not None:
            successor = Path(successor).expanduser().resolve()

        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "model_name", model_name)
        object.__setattr__(self, "prompts", prompts)
        object.__setattr__(self, "segment_frames", segment_frames)
        object.__setattr__(self, "num_transition_frames", num_transition_frames)
        object.__setattr__(self, "denoising_steps", denoising_steps)
        object.__setattr__(self, "candidate_seeds", candidate_seeds)
        object.__setattr__(
            self,
            "first_heading_angle",
            _finite_float(self.first_heading_angle, "first_heading_angle"),
        )
        object.__setattr__(self, "output_dir", output_dir)
        object.__setattr__(self, "continuation_motion_path", continuation)
        object.__setattr__(self, "successor_motion_path", successor)

    @property
    def total_frames(self) -> int:
        return sum(self.segment_frames)

    @property
    def overlap_frames(self) -> int:
        return (
            self.num_transition_frames
            if self.continuation_motion_path is not None
            else 0
        )

    @property
    def generation_frames(self) -> int:
        return self.total_frames + self.overlap_frames

    @classmethod
    def from_mapping(
        cls, document: Mapping[str, Any], *, request_directory: Path
    ) -> "KimodoRuntimeRequest":
        if not isinstance(document, Mapping):
            raise TypeError("runtime request must be a mapping")
        keys = frozenset(document)
        if not _REQUIRED_REQUEST_FIELDS <= keys or not keys <= _REQUEST_FIELDS:
            missing = sorted(_REQUIRED_REQUEST_FIELDS - keys)
            extra = sorted(keys - _REQUEST_FIELDS)
            raise ValueError(
                f"request fields mismatch; missing={missing}, extra={extra}"
            )

        constraint_document = document["constraint"]
        if not isinstance(constraint_document, Mapping):
            raise TypeError("constraint must be a mapping")
        constraint_keys = frozenset(constraint_document)
        required_constraint_keys = {"frame_indices", "smooth_root_2d"}
        allowed_constraint_keys = required_constraint_keys | {"global_root_heading"}
        if not required_constraint_keys <= constraint_keys <= allowed_constraint_keys:
            missing = sorted(required_constraint_keys - constraint_keys)
            extra = sorted(constraint_keys - allowed_constraint_keys)
            raise ValueError(
                f"constraint fields mismatch; missing={missing}, extra={extra}"
            )

        output_dir = Path(_nonempty_string(document["output_dir"], "output_dir"))
        if not output_dir.is_absolute():
            output_dir = request_directory / output_dir
        continuation_path = document["continuation_motion_path"]
        if continuation_path is not None:
            continuation_path = Path(
                _nonempty_string(continuation_path, "continuation_motion_path")
            )
            if not continuation_path.is_absolute():
                continuation_path = request_directory / continuation_path
        successor_path = document.get("successor_motion_path")
        if successor_path is not None:
            successor_path = Path(
                _nonempty_string(successor_path, "successor_motion_path")
            )
            if not successor_path.is_absolute():
                successor_path = request_directory / successor_path
        return cls(
            schema_version=document["schema_version"],
            model_name=document["model_name"],
            prompts=document["prompts"],
            segment_frames=document["segment_frames"],
            num_transition_frames=document["num_transition_frames"],
            # Absent in requests written before the boundary width was split from the
            # transition width, when the two shared one value.
            boundary_keyframes=document.get("boundary_keyframes", 2),
            denoising_steps=document["denoising_steps"],
            candidate_seeds=tuple(document["candidate_seeds"]),
            first_heading_angle=document["first_heading_angle"],
            constraint=Root2DConstraint(
                frame_indices=tuple(constraint_document["frame_indices"]),
                smooth_root_2d=np.asarray(
                    constraint_document["smooth_root_2d"], dtype=np.float32
                ),
                global_root_heading=(
                    None
                    if "global_root_heading" not in constraint_document
                    else np.asarray(
                        constraint_document["global_root_heading"], dtype=np.float32
                    )
                ),
            ),
            output_dir=output_dir,
            continuation_motion_path=continuation_path,
            successor_motion_path=successor_path,
        )

    def to_dict(self) -> dict[str, Any]:
        document = {
            "schema_version": self.schema_version,
            "model_name": self.model_name,
            "prompts": list(self.prompts),
            "segment_frames": list(self.segment_frames),
            "num_transition_frames": self.num_transition_frames,
            "boundary_keyframes": self.boundary_keyframes,
            "denoising_steps": self.denoising_steps,
            "candidate_seeds": list(self.candidate_seeds),
            "first_heading_angle": self.first_heading_angle,
            "constraint": self.constraint.to_dict(),
            "output_dir": str(self.output_dir),
            "continuation_motion_path": (
                None
                if self.continuation_motion_path is None
                else str(self.continuation_motion_path)
            ),
        }
        if self.successor_motion_path is not None:
            document["successor_motion_path"] = str(self.successor_motion_path)
        return document


@dataclass(frozen=True)
class KimodoBatchRuntimeRequest:
    """Independent fixed-length requests executed in one Kimodo model call."""

    items: tuple[KimodoRuntimeRequest, ...]
    seed: int
    numpy_seed: int

    def __post_init__(self) -> None:
        if not self.items:
            raise ValueError("Kimodo batch cannot be empty")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**63
        ):
            raise ValueError("Kimodo batch seed must be in [0, 2**63)")
        if (
            isinstance(self.numpy_seed, bool)
            or not isinstance(self.numpy_seed, int)
            or not 0 <= self.numpy_seed < 2**32
        ):
            raise ValueError("Kimodo NumPy seed must be in [0, 2**32)")
        if any(len(item.prompts) != 1 for item in self.items):
            raise ValueError("batched Kimodo items must contain exactly one prompt segment")
        if any(item.generation_frames > MAX_SEGMENT_FRAMES for item in self.items):
            raise ValueError("batched Kimodo calls must contain at most 300 frames")
        if len({item.model_name for item in self.items}) != 1:
            raise ValueError("a Kimodo batch cannot mix models")
        if len({item.generation_frames for item in self.items}) != 1:
            raise ValueError("batched Kimodo calls must have equal frame counts")
        if len({item.overlap_frames for item in self.items}) != 1:
            raise ValueError("a Kimodo batch cannot mix continuation states")


def _npz_scalar(value: np.ndarray, name: str) -> Any:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"NPZ request field {name!r} must be scalar")
    item = array.reshape(-1)[0]
    if isinstance(item, bytes):
        return item.decode("utf-8")
    if isinstance(item, np.generic):
        return item.item()
    return item


def _load_npz_request(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        keys = frozenset(data.files)
        if not _REQUIRED_REQUEST_FIELDS <= keys or not keys <= _REQUEST_FIELDS:
            missing = sorted(_REQUIRED_REQUEST_FIELDS - keys)
            extra = sorted(keys - _REQUEST_FIELDS)
            raise ValueError(
                f"request fields mismatch; missing={missing}, extra={extra}"
            )
        document = {}
        for key in data.files:
            if key in {"prompts", "segment_frames", "candidate_seeds"}:
                document[key] = np.asarray(data[key]).tolist()
            elif key in {"continuation_motion_path", "successor_motion_path"}:
                value = _npz_scalar(data[key], key)
                document[key] = None if value == "" else value
            else:
                document[key] = _npz_scalar(data[key], key)
    document.setdefault("successor_motion_path", None)
    constraint = document["constraint"]
    if not isinstance(constraint, str):
        raise TypeError("NPZ constraint field must be a scalar JSON string")
    document["constraint"] = json.loads(constraint)
    return document


def load_runtime_request(path: str | Path) -> KimodoRuntimeRequest:
    request_path = Path(path).expanduser().resolve()
    if not request_path.is_file():
        raise FileNotFoundError(request_path)
    if request_path.suffix.lower() == ".json":
        with request_path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
    elif request_path.suffix.lower() == ".npz":
        document = _load_npz_request(request_path)
    else:
        raise ValueError("request path must end in .json or .npz")
    return KimodoRuntimeRequest.from_mapping(
        document, request_directory=request_path.parent
    )


def load_batch_runtime_request(path: str | Path) -> KimodoBatchRuntimeRequest:
    """Load a batch request file: ``{"schema_version": ..., "items": [<paths>]}``.

    Each listed path is itself a normal single-item request file, loaded via
    :func:`load_runtime_request` and combined into one batch.
    """

    request_path = Path(path).expanduser().resolve()
    if not request_path.is_file():
        raise FileNotFoundError(request_path)
    with request_path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, Mapping) or set(document) != {
        "schema_version",
        "items",
        "seed",
        "numpy_seed",
    }:
        raise ValueError(
            "batch runtime request must contain exactly schema_version, items, "
            "seed, and numpy_seed"
        )
    if document["schema_version"] != RUNTIME_SCHEMA_VERSION:
        raise ValueError(
            f"batch runtime request must use schema version {RUNTIME_SCHEMA_VERSION}"
        )
    item_paths = document["items"]
    if not isinstance(item_paths, list) or not item_paths:
        raise ValueError("batch runtime request items must be a nonempty list")
    items = tuple(
        load_runtime_request(
            item_path
            if Path(item_path).is_absolute()
            else request_path.parent / item_path
        )
        for item_path in item_paths
    )
    return KimodoBatchRuntimeRequest(
        items=items,
        seed=_strict_int(document["seed"], "batch seed"),
        numpy_seed=_strict_int(document["numpy_seed"], "batch NumPy seed"),
    )


def canonicalize_amass_npz(source: str | Path, destination: str | Path) -> Path:
    """Add the canonical packed 165-D ``poses`` array to official AMASS output."""

    source_path = Path(source).expanduser().resolve()
    destination_path = Path(destination).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if source_path == destination_path:
        raise ValueError("source and destination AMASS paths must differ")

    with np.load(source_path, allow_pickle=False) as data:
        missing = sorted(
            ({"trans", "betas", "gender"} | set(_AMASS_POSE_FIELDS)) - set(data.files)
        )
        if missing:
            raise ValueError(f"official AMASS output is missing fields: {missing}")
        arrays = {key: np.asarray(data[key]) for key in data.files}

    trans = np.asarray(arrays["trans"], dtype=np.float32)
    if trans.ndim != 2 or trans.shape[1] != 3 or trans.shape[0] < 1:
        raise ValueError(f"AMASS trans must have shape (F, 3), got {trans.shape}")
    frame_count = trans.shape[0]
    expected_dimensions = {
        "root_orient": 3,
        "pose_body": 63,
        "pose_jaw": 3,
        "pose_eye": 6,
        "pose_hand": 90,
    }
    packed_fields = []
    for name in _AMASS_POSE_FIELDS:
        value = np.asarray(arrays[name], dtype=np.float32)
        expected_shape = (frame_count, expected_dimensions[name])
        if value.shape != expected_shape:
            raise ValueError(
                f"AMASS {name} must have shape {expected_shape}, got {value.shape}"
            )
        if not np.all(np.isfinite(value)):
            raise ValueError(f"AMASS {name} contains non-finite values")
        arrays[name] = value
        packed_fields.append(value)
    if not np.all(np.isfinite(trans)):
        raise ValueError("AMASS trans contains non-finite values")

    arrays["trans"] = trans
    arrays["poses"] = np.concatenate(packed_fields, axis=1).astype(
        np.float32, copy=False
    )
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination_path, **arrays)
    return destination_path


@dataclass(frozen=True)
class _NvidiaDependencies:
    torch: Any
    load_model: Any
    root_constraint_type: Any
    full_body_constraint_type: Any
    end_effector_constraint_type: Any
    seed_everything: Any
    save_kimodo_npz: Any
    complete_motion_dict: Any
    amass_converter_type: Any


def _load_nvidia_dependencies() -> _NvidiaDependencies:
    import torch
    from kimodo import load_model
    from kimodo.constraints import (
        EndEffectorConstraintSet,
        FullBodyConstraintSet,
        Root2DConstraintSet,
    )
    from kimodo.exports.motion_io import complete_motion_dict, save_kimodo_npz
    from kimodo.exports.smplx import AMASSConverter
    from kimodo.tools import seed_everything

    return _NvidiaDependencies(
        torch=torch,
        load_model=load_model,
        root_constraint_type=Root2DConstraintSet,
        full_body_constraint_type=FullBodyConstraintSet,
        end_effector_constraint_type=EndEffectorConstraintSet,
        seed_everything=seed_everything,
        save_kimodo_npz=save_kimodo_npz,
        complete_motion_dict=complete_motion_dict,
        amass_converter_type=AMASSConverter,
    )


class NvidiaKimodoRuntime:
    """Direct adapter over NVIDIA Kimodo's supported Python API."""

    def __init__(
        self,
        model_name: str,
        *,
        dependencies: _NvidiaDependencies | None = None,
    ) -> None:
        dependencies = dependencies or _load_nvidia_dependencies()
        if not dependencies.torch.cuda.is_available():
            raise RuntimeError("official Kimodo runtime requires a CUDA GPU")
        self._dependencies = dependencies
        self.device = "cuda:0"
        self._model, self.resolved_model_name = dependencies.load_model(
            model_name,
            device=self.device,
            default_family="Kimodo",
            return_resolved_name=True,
        )
        if self.resolved_model_name != _RESOLVED_MODEL_NAME:
            raise RuntimeError(
                "loaded model did not resolve to Kimodo-SMPLX-RP-v1: "
                f"{self.resolved_model_name!r}"
            )
        fps = float(self._model.fps)
        if not math.isclose(fps, FPS, rel_tol=0.0, abs_tol=1e-6):
            raise RuntimeError(f"Kimodo-SMPLX model must run at 30 fps, got {fps}")
        self.fps = FPS
        self._converter = dependencies.amass_converter_type(
            skeleton=self._model.skeleton, fps=self._model.fps
        )

    def generate(
        self, request: KimodoRuntimeRequest, seed: int
    ) -> Mapping[str, np.ndarray]:
        dependencies = self._dependencies
        dependencies.seed_everything(seed, deterministic=True)
        constraint = dependencies.root_constraint_type(
            self._model.skeleton,
            dependencies.torch.tensor(
                request.constraint.frame_indices,
                dtype=dependencies.torch.long,
                device=self.device,
            ),
            dependencies.torch.tensor(
                request.constraint.smooth_root_2d,
                dtype=dependencies.torch.float32,
                device=self.device,
            ),
            global_root_heading=(
                None
                if request.constraint.global_root_heading is None
                else dependencies.torch.tensor(
                    request.constraint.global_root_heading,
                    dtype=dependencies.torch.float32,
                    device=self.device,
                )
            ),
        )
        constraints: list[Any] = [constraint]
        if request.continuation_motion_path is not None:
            constraints.extend(self._continuation_constraints(request))
        if request.successor_motion_path is not None:
            constraints.extend(self._successor_constraints(request))
        batched_motion = self._model(
            list(request.prompts),
            list(request.segment_frames),
            request.denoising_steps,
            multi_prompt=len(request.prompts) > 1,
            num_transition_frames=request.num_transition_frames,
            constraint_lst=constraints,
            num_samples=1,
            return_numpy=True,
            first_heading_angle=request.first_heading_angle,
            post_processing=True,
        )
        return {
            key: value[0]
            if hasattr(value, "shape") and len(value.shape) > 0 and value.shape[0] == 1
            else value
            for key, value in batched_motion.items()
        }

    def generate_batch(
        self, request: KimodoBatchRuntimeRequest
    ) -> tuple[Mapping[str, np.ndarray], ...]:
        """Generate independent constrained motions in one model invocation."""

        items = request.items
        dependencies = self._dependencies
        # Kimodo's batch sampler accepts one constraint list per independent sample.
        dependencies.seed_everything(request.numpy_seed, deterministic=True)
        random.seed(request.seed)
        dependencies.torch.manual_seed(request.seed)
        dependencies.torch.cuda.manual_seed_all(request.seed)
        constraint_lists: list[list[Any]] = []
        origins: list[np.ndarray] = []
        first_heading_angles: list[float] = []
        for item in items:
            overlap_constraints, overlap_root, origin, first_heading = (
                self._streaming_overlap(item)
            )
            root_2d = np.concatenate(
                (overlap_root, item.constraint.smooth_root_2d), axis=0
            )
            root_2d = root_2d - origin
            global_root_heading = item.constraint.global_root_heading
            if global_root_heading is not None and item.overlap_frames:
                with np.load(item.continuation_motion_path, allow_pickle=False) as data:
                    overlap_heading = np.asarray(data["global_root_heading"])[
                        -item.overlap_frames :
                    ]
                global_root_heading = np.concatenate(
                    (overlap_heading, global_root_heading), axis=0
                )
            root = dependencies.root_constraint_type(
                self._model.skeleton,
                dependencies.torch.arange(
                    item.generation_frames,
                    dtype=dependencies.torch.long,
                    device=self.device,
                ),
                dependencies.torch.tensor(
                    root_2d,
                    dtype=dependencies.torch.float32,
                    device=self.device,
                ),
                global_root_heading=(
                    None
                    if global_root_heading is None
                    else dependencies.torch.tensor(
                        global_root_heading,
                        dtype=dependencies.torch.float32,
                        device=self.device,
                    )
                ),
            )
            constraints: list[Any] = [root, *overlap_constraints]
            if item.successor_motion_path is not None:
                constraints.extend(self._successor_constraints(item))
            constraint_lists.append(constraints)
            origins.append(origin)
            first_heading_angles.append(first_heading)
        motion = self._model(
            [item.prompts[0] for item in items],
            [items[0].generation_frames] * len(items),
            items[0].denoising_steps,
            multi_prompt=False,
            num_transition_frames=items[0].num_transition_frames,
            constraint_lst=constraint_lists,
            num_samples=len(items),
            return_numpy=True,
            first_heading_angle=np.asarray(first_heading_angles, dtype=np.float32),
            post_processing=True,
        )
        return tuple(
            self._complete_motion(
                {key: np.asarray(value)[index] for key, value in motion.items()},
                origin,
            )
            for index, origin in enumerate(origins)
        )

    def _complete_motion(
        self,
        motion: Mapping[str, np.ndarray],
        origin: np.ndarray,
    ) -> Mapping[str, np.ndarray]:
        torch = self._dependencies.torch
        root_positions = torch.tensor(
            np.asarray(motion["root_positions"]),
            dtype=torch.float32,
            device=self.device,
        )
        root_positions[:, 0] += float(origin[0])
        root_positions[:, 2] += float(origin[1])
        completed = self._dependencies.complete_motion_dict(
            torch.tensor(
                np.asarray(motion["local_rot_mats"]),
                dtype=torch.float32,
                device=self.device,
            ),
            root_positions,
            self._model.skeleton,
            float(self.fps),
        )
        return {
            key: value.detach().cpu().numpy()
            for key, value in completed.items()
        }

    def _streaming_overlap(
        self, request: KimodoRuntimeRequest
    ) -> tuple[list[Any], np.ndarray, np.ndarray, float]:
        path = request.continuation_motion_path
        if path is None:
            return (
                [],
                np.empty((0, 2), dtype=np.float32),
                np.zeros(2),
                request.first_heading_angle,
            )
        if not path.is_file():
            raise FileNotFoundError(path)
        overlap_frames = request.num_transition_frames
        with np.load(path, allow_pickle=False) as data:
            required = {
                "posed_joints",
                "global_rot_mats",
                "smooth_root_pos",
                "global_root_heading",
            }
            missing = sorted(required - set(data.files))
            if missing:
                raise ValueError(
                    f"continuation motion is missing required fields: {missing}"
                )
            posed = np.asarray(data["posed_joints"])[-overlap_frames:].copy()
            rotations = np.asarray(data["global_rot_mats"])[-overlap_frames:]
            smooth_root = np.asarray(data["smooth_root_pos"])[
                -overlap_frames:, (0, 2)
            ].copy()
            heading = np.asarray(data["global_root_heading"])[-overlap_frames]
        if posed.shape[0] != overlap_frames:
            raise ValueError("continuation motion is shorter than the overlap")
        origin = smooth_root[0].copy()
        posed[..., 0] -= origin[0]
        posed[..., 2] -= origin[1]
        smooth_root -= origin
        frames = self._dependencies.torch.arange(
            overlap_frames,
            dtype=self._dependencies.torch.long,
            device=self.device,
        )
        posed_tensor = self._dependencies.torch.tensor(
            posed, dtype=self._dependencies.torch.float32, device=self.device
        )
        rotations_tensor = self._dependencies.torch.tensor(
            rotations, dtype=self._dependencies.torch.float32, device=self.device
        )
        root_tensor = self._dependencies.torch.tensor(
            smooth_root, dtype=self._dependencies.torch.float32, device=self.device
        )
        full_body = self._dependencies.full_body_constraint_type(
            self._model.skeleton,
            frames,
            posed_tensor,
            rotations_tensor,
            root_tensor,
        ).to(device=self.device)
        end_effectors = self._end_effector_constraint(
            frames, posed_tensor, rotations_tensor, root_tensor
        )
        return (
            [full_body, end_effectors],
            smooth_root + origin,
            origin,
            float(np.arctan2(heading[1], heading[0])),
        )

    def _continuation_constraints(
        self, request: KimodoRuntimeRequest
    ) -> list[Any]:
        path = request.continuation_motion_path
        assert path is not None
        return self._boundary_constraints(request, path, at_start=True)

    def _successor_constraints(self, request: KimodoRuntimeRequest) -> list[Any]:
        path = request.successor_motion_path
        assert path is not None
        return self._boundary_constraints(request, path, at_start=False)

    def _boundary_constraints(
        self,
        request: KimodoRuntimeRequest,
        path: Path,
        *,
        at_start: bool,
    ) -> list[Any]:
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as data:
            required = {"posed_joints", "global_rot_mats", "smooth_root_pos"}
            missing = sorted(required - set(data.files))
            if missing:
                raise ValueError(
                    "boundary motion is missing required fields: "
                    f"{missing}"
                )
            # Two adjacent poses, not a window. Kimodo's FullBodyConstraintSet is a
            # keyframing tool - its own docstring says "on given keyframes", and NVIDIA's
            # demo builds it from the handful of frames a user keyed. Pinning the whole
            # transition width would fix forty-five consecutive fully specified poses at
            # each seam. Adjacency is what carries velocity: no constraint set has a
            # velocity term, so two neighbouring frames are the only way to say which way
            # the body was moving.
            transition_frames = request.boundary_keyframes
            frame_slice = slice(-transition_frames, None) if at_start else slice(
                0, transition_frames
            )
            posed = np.asarray(data["posed_joints"])[frame_slice]
            rotations = np.asarray(data["global_rot_mats"])[frame_slice]
            smooth_root = np.asarray(data["smooth_root_pos"])[frame_slice, [0, 2]]
        if (
            posed.shape[0] != transition_frames
            or rotations.shape[0] != transition_frames
        ):
            raise ValueError("boundary motion is shorter than the pinned keyframes")
        torch = self._dependencies.torch
        if at_start:
            frames = torch.arange(
                transition_frames, dtype=torch.long, device=self.device
            )
        else:
            frame_indices = np.arange(
                request.total_frames - transition_frames,
                request.total_frames,
                dtype=np.int64,
            )
            frames = torch.tensor(
                frame_indices, dtype=torch.long, device=self.device
            )
        posed_tensor = torch.tensor(posed, dtype=torch.float32, device=self.device)
        rotations_tensor = torch.tensor(
            rotations, dtype=torch.float32, device=self.device
        )
        root_tensor = torch.tensor(
            smooth_root, dtype=torch.float32, device=self.device
        )
        full_body = self._dependencies.full_body_constraint_type(
            self._model.skeleton,
            frames,
            posed_tensor,
            rotations_tensor,
            root_tensor,
        ).to(device=self.device)

        end_effectors = self._end_effector_constraint(
            frames, posed_tensor, rotations_tensor, root_tensor
        )
        return [full_body, end_effectors]

    def _end_effector_constraint(
        self,
        frames: Any,
        posed: Any,
        rotations: Any,
        smooth_root: Any,
    ) -> Any:
        base_type = self._dependencies.end_effector_constraint_type

        class DeviceEndEffectorConstraint(base_type):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                device = args[1].device
                self.pos_indices = self.pos_indices.to(device)
                self.rot_indices = self.rot_indices.to(device)

        return DeviceEndEffectorConstraint(
            self._model.skeleton,
            frames,
            posed,
            rotations,
            smooth_root,
            joint_names=["LeftHand", "RightHand", "LeftFoot", "RightFoot"],
        ).to(device=self.device)

    def save_motion(self, motion: Mapping[str, np.ndarray], output_path: Path) -> None:
        self._dependencies.save_kimodo_npz(str(output_path), dict(motion))

    def export_amass(self, motion: Mapping[str, np.ndarray], output_path: Path) -> None:
        self._converter.convert_save_npz(dict(motion), str(output_path))


def _constraint_metrics(
    request: KimodoRuntimeRequest,
    motion: Mapping[str, np.ndarray],
    *,
    frame_offset: int = 0,
) -> dict[str, Any]:
    frame_indices = (
        np.asarray(request.constraint.frame_indices, dtype=np.int64) + frame_offset
    )
    root_positions = np.asarray(motion["root_positions"], dtype=np.float64)
    generated = root_positions[frame_indices][:, (0, 2)]
    reported_smooth = np.asarray(motion["smooth_root_pos"], dtype=np.float64)[
        frame_indices
    ][:, (0, 2)]
    expected = request.constraint.smooth_root_2d.astype(np.float64)
    errors = np.linalg.norm(generated - expected, axis=1)
    reported_smooth_errors = np.linalg.norm(reported_smooth - expected, axis=1)
    segment_ends = np.cumsum(request.segment_frames) + frame_offset
    waypoint_diagnostics = []
    for waypoint_index, frame_index in enumerate(frame_indices):
        prompt_index = int(np.searchsorted(segment_ends, frame_index, side="right"))
        segment_start = (
            frame_offset
            if prompt_index == 0
            else int(segment_ends[prompt_index - 1])
        )
        waypoint_diagnostics.append(
            {
                "waypoint_index": waypoint_index,
                "frame_index": int(frame_index),
                "prompt_index": prompt_index,
                "prompt": request.prompts[prompt_index],
                "segment_start_frame": segment_start,
                "segment_end_frame": int(segment_ends[prompt_index] - 1),
                "expected_root_2d": expected[waypoint_index].tolist(),
                "generated_root_2d": generated[waypoint_index].tolist(),
                "error_metres": float(errors[waypoint_index]),
                "reported_smooth_root_2d": reported_smooth[waypoint_index].tolist(),
                "reported_smooth_root_error_metres": float(
                    reported_smooth_errors[waypoint_index]
                ),
            }
        )
    worst_waypoint = waypoint_diagnostics[int(np.argmax(errors))]
    root = root_positions[:, (0, 2)]
    velocity = np.diff(root, axis=0)
    acceleration = np.diff(velocity, axis=0)
    posed = np.asarray(motion["posed_joints"], dtype=np.float64)
    contacts = np.asarray(motion["foot_contacts"], dtype=bool)
    foot_joint_indices = np.asarray((7, 10, 8, 11), dtype=np.int64)
    foot_velocity = np.linalg.norm(
        np.diff(posed[:, foot_joint_indices, :][:, :, (0, 2)], axis=0), axis=2
    )
    contact_velocity = foot_velocity[contacts[1:]]
    return {
        "maximum_root_constraint_error_metres": float(np.max(errors)),
        "mean_root_constraint_error_metres": float(np.mean(errors)),
        "maximum_reported_smooth_root_error_metres": float(
            np.max(reported_smooth_errors)
        ),
        "maximum_route_error": float(np.max(errors)),
        "worst_constraint": worst_waypoint,
        "constraint_waypoints": waypoint_diagnostics,
        "foot_skate": (
            float(np.mean(contact_velocity)) if contact_velocity.size else 0.0
        ),
        "acceleration_discontinuity": (
            float(np.max(np.linalg.norm(acceleration, axis=1)))
            if acceleration.size
            else 0.0
        ),
    }


def _candidate_error(
    *, index: int, seed: int, stage: str, error: BaseException
) -> dict[str, Any]:
    return {
        "schema_version": RUNTIME_SCHEMA_VERSION,
        "candidate_index": index,
        "seed": seed,
        "stage": stage,
        "error_type": type(error).__name__,
        "message": str(error),
        "traceback": traceback.format_exc(),
    }


def _process_candidate(
    runtime: NvidiaKimodoRuntime,
    request: KimodoRuntimeRequest,
    *,
    candidate_index: int,
    seed: int,
    output_dir: Path,
    motion_factory: Callable[[], Mapping[str, np.ndarray]],
    expected_frames: int | None = None,
    constraint_frame_offset: int = 0,
) -> dict[str, Any]:
    """Validate, save, and export one already-planned candidate.

    ``motion_factory`` either calls the single-request ``generate()`` or
    returns an already-generated motion from a batch call; both the single
    and batched runtime paths share this post-generation processing.
    """

    candidate_dir = (output_dir / f"candidate_{candidate_index:02d}").resolve()
    candidate_dir.mkdir(parents=True, exist_ok=False)
    motion_path = candidate_dir / "motion.npz"
    split_amass_path = candidate_dir / "amass.official-split.npz"
    amass_path = candidate_dir / "amass.npz"
    error_path = candidate_dir / "error.json"
    candidate_started = time.time()
    stage = "generate"
    constraint_metrics = None
    try:
        motion = motion_factory()
        stage = "validate_motion"
        shape = validate_motion_dict(
            motion,
            expected_frames=(
                request.total_frames if expected_frames is None else expected_frames
            ),
            expected_joints=EXPECTED_JOINTS,
        )
        constraint_metrics = _constraint_metrics(
            request, motion, frame_offset=constraint_frame_offset
        )
        stage = "save_motion"
        runtime.save_motion(motion, motion_path)
        if not motion_path.is_file():
            raise RuntimeError("Kimodo motion writer did not create motion.npz")

        stage = "export_amass"
        runtime.export_amass(motion, split_amass_path)
        if not split_amass_path.is_file():
            raise RuntimeError("official AMASSConverter did not create its output")
        stage = "canonicalize_amass"
        canonicalize_amass_npz(split_amass_path, amass_path)
        split_amass_path.unlink()

        return {
            "candidate_index": candidate_index,
            "seed": seed,
            "status": "complete",
            "frames": shape.frames,
            "joints": shape.joints,
            "duration_seconds": time.time() - candidate_started,
            "validation": constraint_metrics,
            "paths": {
                "candidate_dir": _path_string(candidate_dir),
                "motion_npz": _path_string(motion_path),
                "amass_npz": _path_string(amass_path),
                "official_split_amass_npz": None,
                "error_json": None,
            },
            "sha256": {
                "motion_npz": _sha256(motion_path),
                "amass_npz": _sha256(amass_path),
            },
        }
    except Exception as error:
        error_document = _candidate_error(
            index=candidate_index, seed=seed, stage=stage, error=error
        )
        if constraint_metrics is not None:
            error_document["validation"] = constraint_metrics
        _atomic_json(error_path, error_document)
        candidate_document = {
            "candidate_index": candidate_index,
            "seed": seed,
            "status": "failed",
            "duration_seconds": time.time() - candidate_started,
            "error": {
                "stage": stage,
                "type": type(error).__name__,
                "message": str(error),
            },
            "paths": {
                "candidate_dir": _path_string(candidate_dir),
                "motion_npz": (
                    _path_string(motion_path) if motion_path.is_file() else None
                ),
                "amass_npz": (
                    _path_string(amass_path) if amass_path.is_file() else None
                ),
                "official_split_amass_npz": (
                    _path_string(split_amass_path)
                    if split_amass_path.is_file()
                    else None
                ),
                "error_json": _path_string(error_path),
            },
        }
        if constraint_metrics is not None:
            candidate_document["validation"] = constraint_metrics
        return candidate_document


def run_runtime(
    request: KimodoRuntimeRequest,
    *,
    request_path: str | Path,
    runtime: NvidiaKimodoRuntime | None = None,
) -> dict[str, Any]:
    """Generate candidates sequentially and persist a complete runtime manifest."""

    request_path = Path(request_path).expanduser().resolve()
    output_dir = request.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "runtime_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(manifest_path)

    started = time.time()
    try:
        runtime = runtime or NvidiaKimodoRuntime(request.model_name)
        if runtime.fps != FPS:
            raise RuntimeError(f"NVIDIA Kimodo must use 30 fps, got {runtime.fps}")
    except Exception as error:
        error_path = output_dir / "runtime_error.json"
        error_document = {
            "schema_version": RUNTIME_SCHEMA_VERSION,
            "status": "failed",
            "stage": "load_nvidia_runtime",
            "error_type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        _atomic_json(error_path, error_document)
        manifest = {
            "schema_version": RUNTIME_SCHEMA_VERSION,
            "status": "failed",
            "request": request.to_dict(),
            "request_path": _path_string(request_path),
            "request_sha256": _sha256(request_path),
            "output_dir": _path_string(output_dir),
            "runtime_manifest_path": _path_string(manifest_path),
            "runtime_error_path": _path_string(error_path),
            "model": {
                "requested_name": request.model_name,
                "resolved_name": None,
                "upstream_commit": UPSTREAM_COMMIT,
                "fps": None,
                "device": None,
            },
            "candidate_count": len(request.candidate_seeds),
            "completed_candidate_count": 0,
            "duration_seconds": time.time() - started,
            "candidates": [],
        }
        _atomic_json(manifest_path, manifest)
        return manifest

    candidate_documents: list[dict[str, Any]] = []
    for candidate_index, seed in enumerate(request.candidate_seeds):
        candidate_documents.append(
            _process_candidate(
                runtime,
                request,
                candidate_index=candidate_index,
                seed=seed,
                output_dir=output_dir,
                motion_factory=lambda seed=seed: runtime.generate(request, seed),
            )
        )

    completed = sum(
        candidate["status"] == "complete" for candidate in candidate_documents
    )
    status = (
        "complete"
        if completed == len(candidate_documents)
        else "partial"
        if completed
        else "failed"
    )
    manifest = {
        "schema_version": RUNTIME_SCHEMA_VERSION,
        "status": status,
        "request": request.to_dict(),
        "request_path": _path_string(request_path),
        "request_sha256": _sha256(request_path),
        "output_dir": _path_string(output_dir),
        "runtime_manifest_path": _path_string(manifest_path),
        "model": {
            "requested_name": request.model_name,
            "resolved_name": runtime.resolved_model_name,
            "upstream_commit": UPSTREAM_COMMIT,
            "fps": runtime.fps,
            "device": runtime.device,
        },
        "candidate_count": len(candidate_documents),
        "completed_candidate_count": completed,
        "duration_seconds": time.time() - started,
        "candidates": candidate_documents,
    }
    _atomic_json(manifest_path, manifest)
    return manifest


def _batch_load_failure_manifests(
    batch: KimodoBatchRuntimeRequest,
    manifest_paths: Sequence[Path],
    *,
    stage: str,
    error: BaseException,
    request_path: Path,
    started: float,
    resolved_model_name: str | None,
    fps: float | None,
    device: str | None,
) -> list[dict[str, Any]]:
    manifests = []
    for item, manifest_path in zip(batch.items, manifest_paths):
        error_path = item.output_dir / "runtime_error.json"
        error_document = {
            "schema_version": RUNTIME_SCHEMA_VERSION,
            "status": "failed",
            "stage": stage,
            "error_type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        _atomic_json(error_path, error_document)
        manifest = {
            "schema_version": RUNTIME_SCHEMA_VERSION,
            "status": "failed",
            "request": item.to_dict(),
            "request_path": _path_string(request_path),
            "request_sha256": _sha256(request_path),
            "output_dir": _path_string(item.output_dir),
            "runtime_manifest_path": _path_string(manifest_path),
            "runtime_error_path": _path_string(error_path),
            "model": {
                "requested_name": item.model_name,
                "resolved_name": resolved_model_name,
                "upstream_commit": UPSTREAM_COMMIT,
                "fps": fps,
                "device": device,
            },
            "candidate_count": len(item.candidate_seeds),
            "completed_candidate_count": 0,
            "duration_seconds": time.time() - started,
            "candidates": [],
        }
        _atomic_json(manifest_path, manifest)
        manifests.append(manifest)
    return manifests


def run_batch_runtime(
    batch: KimodoBatchRuntimeRequest,
    *,
    request_path: str | Path,
    runtime: NvidiaKimodoRuntime | None = None,
) -> list[dict[str, Any]]:
    """Generate every item's one candidate in a single Kimodo batch call.

    Persists one complete runtime manifest per item, in the same shape
    :func:`run_runtime` produces, so downstream readers (``read_runtime_manifest``)
    don't need to know whether a manifest came from a solo or batched call.
    """

    request_path = Path(request_path).expanduser().resolve()
    manifest_paths = []
    for item in batch.items:
        item.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = item.output_dir / "runtime_manifest.json"
        if manifest_path.exists():
            raise FileExistsError(manifest_path)
        manifest_paths.append(manifest_path)

    started = time.time()
    try:
        runtime = runtime or NvidiaKimodoRuntime(batch.items[0].model_name)
        if runtime.fps != FPS:
            raise RuntimeError(f"NVIDIA Kimodo must use 30 fps, got {runtime.fps}")
    except Exception as error:
        return _batch_load_failure_manifests(
            batch,
            manifest_paths,
            stage="load_nvidia_runtime",
            error=error,
            request_path=request_path,
            started=started,
            resolved_model_name=None,
            fps=None,
            device=None,
        )

    try:
        motions = runtime.generate_batch(batch)
    except Exception as error:
        return _batch_load_failure_manifests(
            batch,
            manifest_paths,
            stage="generate_batch",
            error=error,
            request_path=request_path,
            started=started,
            resolved_model_name=runtime.resolved_model_name,
            fps=runtime.fps,
            device=runtime.device,
        )

    manifests = []
    for item, manifest_path, motion in zip(batch.items, manifest_paths, motions):
        candidate_document = _process_candidate(
            runtime,
            item,
            candidate_index=0,
            seed=batch.seed,
            output_dir=item.output_dir,
            motion_factory=lambda motion=motion: motion,
            expected_frames=item.generation_frames,
            constraint_frame_offset=item.overlap_frames,
        )
        status = "complete" if candidate_document["status"] == "complete" else "failed"
        manifest = {
            "schema_version": RUNTIME_SCHEMA_VERSION,
            "status": status,
            "request": item.to_dict(),
            "request_path": _path_string(request_path),
            "request_sha256": _sha256(request_path),
            "output_dir": _path_string(item.output_dir),
            "runtime_manifest_path": _path_string(manifest_path),
            "model": {
                "requested_name": item.model_name,
                "resolved_name": runtime.resolved_model_name,
                "upstream_commit": UPSTREAM_COMMIT,
                "fps": runtime.fps,
                "device": runtime.device,
            },
            "candidate_count": 1,
            "batch_seeds": {
                "python_torch": batch.seed,
                "numpy": batch.numpy_seed,
            },
            "completed_candidate_count": int(status == "complete"),
            "duration_seconds": time.time() - started,
            "candidates": [candidate_document],
        }
        _atomic_json(manifest_path, manifest)
        manifests.append(manifest)
    return manifests


def _fatal_error_path(request_path: Path) -> Path:
    try:
        request = load_runtime_request(request_path)
    except Exception:
        return request_path.with_suffix(request_path.suffix + ".runtime_error.json")
    request.output_dir.mkdir(parents=True, exist_ok=True)
    return request.output_dir / "runtime_error.json"


def serve_runtime_requests(
    input_stream: TextIO,
    output_stream: TextIO,
    *,
    runtime_factory: Callable[[str], NvidiaKimodoRuntime] = NvidiaKimodoRuntime,
    runner: Callable[..., Mapping[str, Any]] = run_runtime,
    batch_runner: Callable[..., Sequence[Mapping[str, Any]]] = run_batch_runtime,
) -> int:
    runtime = None
    model_name = None
    for line in input_stream:
        if not line.strip():
            continue
        request_path = Path(line.strip()).expanduser().resolve()
        try:
            is_batch = request_path.name.endswith(".batch.json")
            if is_batch:
                batch = load_batch_runtime_request(request_path)
                if runtime is None:
                    model_name = batch.items[0].model_name
                    runtime = runtime_factory(model_name)
                elif batch.items[0].model_name != model_name:
                    raise ValueError("one Kimodo worker cannot mix model names")
                manifests = batch_runner(
                    batch, request_path=request_path, runtime=runtime
                )
                completed = sum(
                    manifest["status"] == "complete" for manifest in manifests
                )
                response = {
                    "status": (
                        "complete"
                        if completed == len(manifests)
                        else "partial"
                        if completed
                        else "failed"
                    ),
                    "runtime_manifest_paths": [
                        manifest["runtime_manifest_path"] for manifest in manifests
                    ],
                }
            else:
                request = load_runtime_request(request_path)
                if runtime is None:
                    model_name = request.model_name
                    runtime = runtime_factory(model_name)
                elif request.model_name != model_name:
                    raise ValueError("one Kimodo worker cannot mix model names")
                manifest = runner(request, request_path=request_path, runtime=runtime)
                response = {
                    "status": manifest["status"],
                    "runtime_manifest_path": manifest["runtime_manifest_path"],
                }
        except Exception as error:
            response = {
                "status": "failed",
                "error_type": type(error).__name__,
                "message": str(error),
            }
        output_stream.write(
            RUNTIME_RESPONSE_PREFIX
            + json.dumps(response, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
        output_stream.flush()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request", type=Path)
    mode.add_argument("--serve", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.serve:
        return serve_runtime_requests(sys.stdin, sys.stdout)
    assert arguments.request is not None
    request_path = arguments.request.expanduser().resolve()
    try:
        request = load_runtime_request(request_path)
        manifest = run_runtime(request, request_path=request_path)
    except Exception as error:
        error_path = _fatal_error_path(request_path)
        _atomic_json(
            error_path,
            {
                "schema_version": RUNTIME_SCHEMA_VERSION,
                "status": "failed",
                "request_path": _path_string(request_path),
                "error_type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        print(f"Kimodo runtime failed; details: {error_path}")
        return 2
    print(f"Kimodo runtime {manifest['status']}: {manifest['runtime_manifest_path']}")
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
