# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Request, manifest, and artifact I/O for the isolated Kimodo runtime."""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import queue
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from perpetua.pipelines.indoor.adam_contract import AdamActorRoute
from perpetua.pipelines.shared.kimodo.model import MAX_SEGMENT_FRAMES
from perpetua.pipelines.shared.kimodo.runtime import (
    RUNTIME_RESPONSE_PREFIX,
)
from perpetua.pipelines.shared.kimodo.smplx import inspect_amass_npz
from perpetua.pipelines.shared.segments import split_segment_frames

from .config import ActorPipelineConfig
from .prompt_bank import MotionMode, PromptSection

RUNTIME_SCHEMA_VERSION = 3
VALIDATION_BLOCK_FRAMES = 120
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_TQDM_PROGRESS = re.compile(r"(?P<completed>\d+)\s*/\s*(?P<total>\d+)\s+\[")

__all__ = [
    "GenerationBlock",
    "GenerationSegment",
    "RUNTIME_SCHEMA_VERSION",
    "RuntimeCandidate",
    "VALIDATION_BLOCK_FRAMES",
    "canonicalize_amass_npz",
    "concatenate_amass_npz",
    "generation_motion_blocks",
    "generation_motion_segments",
    "split_segment_frames",
    "read_runtime_manifest",
    "concatenate_runtime_motion_npz",
    "replace_amass_npz",
    "replace_runtime_motion_npz",
    "slice_amass_range_npz",
    "slice_amass_npz",
    "slice_runtime_motion_range_npz",
    "slice_runtime_motion_npz",
    "translate_amass_npz",
    "write_block_generation_request",
]


def _json_dump(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, path)


@dataclass(frozen=True)
class RuntimeCandidate:
    candidate_index: int
    seed: int
    motion_path: Path
    amass_path: Path
    valid: bool
    metrics: Mapping[str, float]
    rejection_reasons: tuple[str, ...] = ()

    @property
    def rank(self) -> tuple[float, float, float, int]:
        return (
            float(self.metrics.get("maximum_route_error", math.inf)),
            float(self.metrics.get("foot_skate", math.inf)),
            float(self.metrics.get("acceleration_discontinuity", math.inf)),
            self.candidate_index,
        )


@dataclass(frozen=True)
class GenerationSegment:
    index: int
    start_frame: int
    frames: int
    section: PromptSection
    motion_mode: MotionMode
    route_distance_metres: float

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.frames


@dataclass(frozen=True)
class GenerationBlock:
    """One independently generated and validated Kimodo time block."""

    index: int
    start_frame: int
    frames: int
    segments: tuple[GenerationSegment, ...]

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.frames


def block_candidate_seed(
    seed: int, block_index: int, retry_index: int, candidate_index: int
) -> int:
    payload = (
        f"kimodo-block:{seed}:{block_index}:{retry_index}:{candidate_index}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF



def generation_motion_segments(
    config: ActorPipelineConfig,
    route: AdamActorRoute,
) -> tuple[GenerationSegment, ...]:
    """Split a dense Adam path into Kimodo-sized prompt spans."""

    target_frames = config.target_frames
    if len(route.positions_world) != target_frames:
        raise ValueError("Adam route and motion schedule must have equal frame counts")

    content_frame_cap = min(
        config.prompt_frames,
        MAX_SEGMENT_FRAMES - config.num_transition_frames,
    )
    if target_frames <= config.prompt_frames:
        content_frame_cap = min(config.prompt_frames, MAX_SEGMENT_FRAMES)

    result: list[GenerationSegment] = []
    frame = 0
    while frame < target_frames:
        for length in split_segment_frames(target_frames - frame, content_frame_cap):
            end = frame + length
            route_distance = float(
                np.linalg.norm(
                    np.diff(route.positions_world[frame:end, :2], axis=0), axis=1
                ).sum()
            )
            result.append(
                GenerationSegment(
                    index=len(result),
                    start_frame=frame,
                    frames=length,
                    section="free",
                    motion_mode="moving",
                    route_distance_metres=route_distance,
                )
            )
            frame = end
        break
    return tuple(result)


def generation_motion_blocks(
    config: ActorPipelineConfig,
    route: AdamActorRoute,
) -> tuple[GenerationBlock, ...]:
    """Generate the complete schedule as one Kimodo multi-prompt sequence."""

    segments = generation_motion_segments(config, route)
    return (
        GenerationBlock(
            index=0,
            start_frame=segments[0].start_frame,
            frames=sum(segment.frames for segment in segments),
            segments=segments,
        ),
    )


def write_block_generation_request(
    path: str | Path,
    config: ActorPipelineConfig,
    route: AdamActorRoute,
    block: GenerationBlock,
    output_dir: str | Path,
    *,
    prompts: Sequence[str],
    candidate_seed: int,
    continuation_motion_path: str | Path | None,
    successor_motion_path: str | Path | None = None,
    global_root_heading: np.ndarray | None = None,
) -> Path:
    """Write one Kimodo request for one validation block."""

    path = Path(path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if len(prompts) != len(block.segments):
        raise ValueError("block prompts must match its internal segments")
    frame_indices = np.arange(block.frames, dtype=np.int64)
    global_frames = frame_indices + block.start_frame
    smooth_root = np.asarray(route.smooth_root_2d, dtype=np.float32)[global_frames]
    for segment in block.segments:
        if segment.motion_mode != "in_place":
            continue
        local_start = segment.start_frame - block.start_frame
        local_end = local_start + segment.frames
        stationary_root = smooth_root[local_start:local_end]
        if not np.allclose(stationary_root, stationary_root[0], atol=1e-6, rtol=0.0):
            raise ValueError("in-place motion segment has a moving root constraint")
    document: dict[str, Any] = {
        "schema_version": RUNTIME_SCHEMA_VERSION,
        "model_name": config.model_name,
        "prompts": list(prompts),
        "segment_frames": [segment.frames for segment in block.segments],
        "num_transition_frames": config.num_transition_frames,
        "boundary_keyframes": config.boundary_keyframes,
        "denoising_steps": config.denoising_steps,
        "candidate_seeds": [int(candidate_seed)],
        "first_heading_angle": route.first_heading_angle,
        "constraint": {
            "frame_indices": frame_indices.tolist(),
            "smooth_root_2d": smooth_root.tolist(),
        },
        "output_dir": str(output_dir),
        "continuation_motion_path": (
            None
            if continuation_motion_path is None
            else str(Path(continuation_motion_path).expanduser().resolve())
        ),
        "successor_motion_path": (
            None
            if successor_motion_path is None
            else str(Path(successor_motion_path).expanduser().resolve())
        ),
    }
    if global_root_heading is not None:
        heading = np.asarray(global_root_heading, dtype=np.float32)
        if heading.shape != (block.frames, 2):
            raise ValueError(
                "global_root_heading must match the generated block frame count"
            )
        document["constraint"]["global_root_heading"] = heading.tolist()
    _json_dump(path, document)
    return path


def read_runtime_manifest(path: str | Path) -> tuple[RuntimeCandidate, ...]:
    path = Path(path).expanduser().resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != RUNTIME_SCHEMA_VERSION:
        raise ValueError("runtime manifest schema does not match")
    candidates = []
    for raw in document.get("candidates", ()):
        paths = raw.get("paths", {})
        validation = raw.get("validation", {})
        complete = raw.get("status") == "complete"
        motion_path = paths.get("motion_npz")
        amass_path = paths.get("amass_npz")
        candidate = RuntimeCandidate(
            candidate_index=int(raw["candidate_index"]),
            seed=int(raw["seed"]),
            motion_path=(
                Path(motion_path).expanduser().resolve()
                if motion_path is not None
                else path.parent / "missing-motion.npz"
            ),
            amass_path=(
                Path(amass_path).expanduser().resolve()
                if amass_path is not None
                else path.parent / "missing-amass.npz"
            ),
            valid=complete,
            metrics={
                "maximum_route_error": float(
                    validation.get(
                        "maximum_route_error",
                        validation.get(
                            "maximum_root_constraint_error_metres", math.inf
                        ),
                    )
                ),
                "foot_skate": float(validation.get("foot_skate", math.inf)),
                "acceleration_discontinuity": float(
                    validation.get("acceleration_discontinuity", math.inf)
                ),
            },
            rejection_reasons=(
                ()
                if complete
                else (str(raw.get("error", {}).get("message", "runtime failure")),)
            ),
        )
        if candidate.valid and (
            not candidate.motion_path.is_file() or not candidate.amass_path.is_file()
        ):
            raise FileNotFoundError(
                f"valid runtime candidate {candidate.candidate_index} is missing artifacts"
            )
        candidates.append(candidate)
    if not candidates:
        raise ValueError("runtime manifest contains no candidates")
    indices = tuple(candidate.candidate_index for candidate in candidates)
    if len(indices) != len(set(indices)):
        raise ValueError("runtime manifest contains duplicate candidate indices")
    return tuple(candidates)


def canonicalize_amass_npz(
    input_path: str | Path,
    output_path: str | Path,
    *,
    world_xy: Sequence[float],
    expected_frames: int = 120,
) -> Path:
    """Pack Kimodo's official split AMASS arrays for the Blender add-on."""

    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    xy = np.asarray(world_xy, dtype=np.float32)
    if xy.shape != (2,) or not np.all(np.isfinite(xy)):
        raise ValueError("world_xy must contain two finite coordinates")
    with np.load(input_path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    required = {"trans", "gender", "betas"}
    missing = sorted(required - arrays.keys())
    if missing:
        raise ValueError(f"AMASS candidate is missing fields: {missing}")
    trans = np.asarray(arrays["trans"], dtype=np.float32).copy()
    if trans.shape != (expected_frames, 3):
        raise ValueError(
            f"AMASS trans must have shape {(expected_frames, 3)}, got {trans.shape}"
        )
    trans[:, :2] -= trans[0, :2].copy()
    trans[:, :2] += xy
    if "poses" in arrays:
        poses = np.asarray(arrays["poses"], dtype=np.float32)
    else:
        split = ("root_orient", "pose_body", "pose_jaw", "pose_eye", "pose_hand")
        missing = [name for name in split if name not in arrays]
        if missing:
            raise ValueError(f"split AMASS candidate is missing fields: {missing}")
        poses = np.concatenate(
            tuple(np.asarray(arrays[name], dtype=np.float32) for name in split),
            axis=1,
        )
    if poses.shape != (expected_frames, 165):
        raise ValueError(
            f"packed SMPL-X poses must have shape {(expected_frames, 165)}, got {poses.shape}"
        )
    if not np.all(np.isfinite(trans)) or not np.all(np.isfinite(poses)):
        raise ValueError("AMASS translation or pose contains non-finite values")
    fps = arrays.get("mocap_frame_rate", arrays.get("mocap_framerate"))
    if fps is None or int(np.asarray(fps).reshape(-1)[0]) != 30:
        raise ValueError("AMASS candidate must declare exactly 30 fps")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        trans=trans,
        poses=poses,
        gender=arrays["gender"],
        betas=np.asarray(arrays["betas"], dtype=np.float32),
        mocap_frame_rate=np.asarray(30, dtype=np.int32),
    )
    return output_path


def translate_amass_npz(
    input_path: str | Path,
    output_path: str | Path,
    *,
    xy_offset: Sequence[float],
    expected_frames: int,
) -> Path:
    """Pack one Kimodo block with the sequence's already-fixed world offset."""

    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    offset = np.asarray(xy_offset, dtype=np.float32)
    if offset.shape != (2,) or not np.all(np.isfinite(offset)):
        raise ValueError("xy_offset must contain two finite coordinates")
    with np.load(input_path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    required = {"trans", "gender", "betas"}
    missing = sorted(required - arrays.keys())
    if missing:
        raise ValueError(f"AMASS candidate is missing fields: {missing}")
    trans = np.asarray(arrays["trans"], dtype=np.float32).copy()
    if trans.shape != (expected_frames, 3):
        raise ValueError(
            f"AMASS trans must have shape {(expected_frames, 3)}, got {trans.shape}"
        )
    trans[:, :2] += offset
    if "poses" not in arrays:
        raise ValueError("AMASS candidate is missing packed poses")
    poses = np.asarray(arrays["poses"], dtype=np.float32)
    if poses.shape != (expected_frames, 165):
        raise ValueError(
            f"packed SMPL-X poses must have shape {(expected_frames, 165)}, got {poses.shape}"
        )
    fps = arrays.get("mocap_frame_rate", arrays.get("mocap_framerate"))
    if fps is None or int(np.asarray(fps).reshape(-1)[0]) != 30:
        raise ValueError("AMASS candidate must declare exactly 30 fps")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        trans=trans,
        poses=poses,
        gender=arrays["gender"],
        betas=np.asarray(arrays["betas"], dtype=np.float32),
        mocap_frame_rate=np.asarray(30, dtype=np.int32),
    )
    return output_path


def concatenate_amass_npz(
    inputs: Sequence[str | Path],
    output_path: str | Path,
    *,
    world_xy: Sequence[float],
    expected_frames: int,
) -> Path:
    """Join accepted raw Kimodo blocks and apply the sole world placement offset."""

    paths = tuple(Path(path).expanduser().resolve() for path in inputs)
    if not paths:
        raise ValueError("at least one AMASS block is required")
    arrays: list[dict[str, np.ndarray]] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            arrays.append({key: np.asarray(data[key]) for key in data.files})
    first = arrays[0]
    required = {"trans", "poses", "gender", "betas", "mocap_frame_rate"}
    if not required <= set(first):
        raise ValueError("AMASS block is missing required fields")
    for array in arrays[1:]:
        if not required <= set(array):
            raise ValueError("AMASS block is missing required fields")
        if array["gender"].tobytes() != first["gender"].tobytes():
            raise ValueError("accepted Kimodo blocks have different genders")
        if not np.array_equal(array["betas"], first["betas"]):
            raise ValueError("accepted Kimodo blocks have different body shapes")
        if int(np.asarray(array["mocap_frame_rate"]).reshape(-1)[0]) != 30:
            raise ValueError("accepted Kimodo block is not 30 fps")
    trans = np.concatenate([array["trans"] for array in arrays], axis=0).astype(
        np.float32
    )
    poses = np.concatenate([array["poses"] for array in arrays], axis=0).astype(
        np.float32
    )
    if trans.shape != (expected_frames, 3) or poses.shape != (expected_frames, 165):
        raise ValueError("joined AMASS blocks have an unexpected timeline shape")
    xy = np.asarray(world_xy, dtype=np.float32)
    if xy.shape != (2,) or not np.all(np.isfinite(xy)):
        raise ValueError("world_xy must contain two finite coordinates")
    trans[:, :2] -= trans[0, :2].copy()
    trans[:, :2] += xy
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        trans=trans,
        poses=poses,
        gender=first["gender"],
        betas=first["betas"].astype(np.float32),
        mocap_frame_rate=np.asarray(30, dtype=np.int32),
    )
    return output_path


def _timeline_arrays(path: Path, frame_count: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    if not arrays:
        raise ValueError(f"timeline archive is empty: {path}")
    if not any(
        array.ndim and array.shape[0] == frame_count for array in arrays.values()
    ):
        raise ValueError(f"timeline archive has no {frame_count}-frame array: {path}")
    return arrays


def _slice_timeline_npz(
    input_path: str | Path,
    output_path: str | Path,
    *,
    frame_count: int,
    start_frame: int,
    end_frame: int,
) -> Path:
    if not 0 <= start_frame < end_frame <= frame_count:
        raise ValueError("timeline slice lies outside the source frame range")
    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    arrays = _timeline_arrays(input_path, frame_count)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        **{
            key: array[start_frame:end_frame]
            if array.ndim and array.shape[0] == frame_count
            else array
            for key, array in arrays.items()
        },
    )
    return output_path


def _replace_timeline_npz(
    source_path: str | Path,
    replacement_path: str | Path,
    output_path: str | Path,
    *,
    frame_count: int,
    start_frame: int,
    end_frame: int,
    required_fields: set[str],
) -> Path:
    if not 0 <= start_frame < end_frame <= frame_count:
        raise ValueError("replacement interval lies outside the source frame range")
    replacement_frames = end_frame - start_frame
    source = _timeline_arrays(
        Path(source_path).expanduser().resolve(), frame_count
    )
    replacement = _timeline_arrays(
        Path(replacement_path).expanduser().resolve(), replacement_frames
    )
    missing = sorted(required_fields - source.keys())
    if missing:
        raise ValueError(f"source timeline is missing fields: {missing}")
    missing = sorted(required_fields - replacement.keys())
    if missing:
        raise ValueError(f"replacement timeline is missing fields: {missing}")

    output: dict[str, np.ndarray] = {}
    for key, source_array in source.items():
        if not source_array.ndim or source_array.shape[0] != frame_count:
            output[key] = source_array
            continue
        if key not in replacement:
            raise ValueError(f"replacement timeline is missing frame field {key!r}")
        replacement_array = replacement[key]
        expected_shape = (replacement_frames, *source_array.shape[1:])
        if replacement_array.shape != expected_shape:
            raise ValueError(
                f"replacement field {key!r} must have shape {expected_shape}, "
                f"got {replacement_array.shape}"
            )
        repaired = source_array.copy()
        repaired[start_frame:end_frame] = replacement_array
        output[key] = repaired

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **output)
    return output_path


def replace_runtime_motion_npz(
    source_path: str | Path,
    replacement_path: str | Path,
    output_path: str | Path,
    *,
    frame_count: int,
    start_frame: int,
    end_frame: int,
) -> Path:
    """Replace one raw Kimodo interval while preserving accepted frames."""

    return _replace_timeline_npz(
        source_path,
        replacement_path,
        output_path,
        frame_count=frame_count,
        start_frame=start_frame,
        end_frame=end_frame,
        required_fields={"posed_joints", "global_rot_mats", "smooth_root_pos"},
    )


def replace_amass_npz(
    source_path: str | Path,
    replacement_path: str | Path,
    output_path: str | Path,
    *,
    frame_count: int,
    start_frame: int,
    end_frame: int,
) -> Path:
    """Replace one AMASS interval while preserving accepted metadata."""

    return _replace_timeline_npz(
        source_path,
        replacement_path,
        output_path,
        frame_count=frame_count,
        start_frame=start_frame,
        end_frame=end_frame,
        required_fields={"trans", "poses"},
    )


def slice_runtime_motion_npz(
    input_path: str | Path,
    output_path: str | Path,
    *,
    frame_count: int,
    end_frame: int,
) -> Path:
    """Keep a raw Kimodo prefix for a later continuation request."""

    input_path = Path(input_path).expanduser().resolve()
    arrays = _timeline_arrays(input_path, frame_count)
    required = {"posed_joints", "global_rot_mats", "smooth_root_pos"}
    if not required <= set(arrays):
        raise ValueError("raw Kimodo motion lacks continuation fields")
    return slice_runtime_motion_range_npz(
        input_path,
        output_path,
        frame_count=frame_count,
        start_frame=0,
        end_frame=end_frame,
    )


def slice_runtime_motion_range_npz(
    input_path: str | Path,
    output_path: str | Path,
    *,
    frame_count: int,
    start_frame: int,
    end_frame: int,
) -> Path:
    """Extract an accepted raw Kimodo interval for a repair boundary."""

    input_path = Path(input_path).expanduser().resolve()
    arrays = _timeline_arrays(input_path, frame_count)
    required = {"posed_joints", "global_rot_mats", "smooth_root_pos"}
    if not required <= set(arrays):
        raise ValueError("raw Kimodo motion lacks boundary fields")
    return _slice_timeline_npz(
        input_path,
        output_path,
        frame_count=frame_count,
        start_frame=start_frame,
        end_frame=end_frame,
    )


def slice_amass_npz(
    input_path: str | Path,
    output_path: str | Path,
    *,
    frame_count: int,
    end_frame: int,
) -> Path:
    """Keep the matching AMASS prefix for Blender assembly."""

    return _slice_timeline_npz(
        input_path,
        output_path,
        frame_count=frame_count,
        start_frame=0,
        end_frame=end_frame,
    )


def slice_amass_range_npz(
    source: str | Path,
    output: str | Path,
    frame_count: int,
    start_frame: int,
    end_frame: int,
) -> Path:
    """Extract one frame interval without altering AMASS values or metadata."""

    if any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in (start_frame, end_frame)
    ):
        raise ValueError("AMASS slice bounds must be integers")
    start_frame = int(start_frame)
    end_frame = int(end_frame)
    if not 0 <= start_frame < end_frame <= frame_count:
        raise ValueError("timeline slice lies outside the source frame range")

    source = Path(source).expanduser().resolve()
    inspect_amass_npz(source, expected_frame_count=frame_count)
    return _slice_timeline_npz(
        source,
        output,
        frame_count=frame_count,
        start_frame=start_frame,
        end_frame=end_frame,
    )


def concatenate_runtime_motion_npz(
    inputs: Sequence[tuple[str | Path, int]], output_path: str | Path
) -> Path:
    """Join compatible raw Kimodo timelines without modifying their motion."""

    if not inputs:
        raise ValueError("at least one raw Kimodo timeline is required")
    loaded = [
        _timeline_arrays(Path(path).expanduser().resolve(), frame_count)
        for path, frame_count in inputs
    ]
    keys = set(loaded[0])
    if any(set(arrays) != keys for arrays in loaded[1:]):
        raise ValueError("raw Kimodo timelines have different fields")
    output: dict[str, np.ndarray] = {}
    frame_counts = tuple(frame_count for _path, frame_count in inputs)
    for key in sorted(keys):
        values = [arrays[key] for arrays in loaded]
        if all(
            value.ndim and value.shape[0] == count
            for value, count in zip(values, frame_counts)
        ):
            output[key] = np.concatenate(values, axis=0)
        elif all(np.array_equal(value, values[0]) for value in values[1:]):
            output[key] = values[0]
        else:
            raise ValueError(f"raw Kimodo metadata differs for {key}")
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **output)
    return output_path


def _runtime_command(kimodo_python: Path) -> list[str]:
    return [
        str(kimodo_python),
        "-u",
        "-m",
        "perpetua.pipelines.shared.kimodo.runtime",
        "--serve",
    ]


def _parse_kimodo_progress_line(line: str) -> tuple[str, int, int] | None:
    """Parse the two tqdm progress bars emitted by the pinned Kimodo runtime."""

    clean = _ANSI_ESCAPE.sub("", line)
    if "|" not in clean:
        return None
    match = _TQDM_PROGRESS.search(clean)
    if match is None:
        return None
    completed = int(match.group("completed"))
    total = int(match.group("total"))
    if total <= 0 or completed > total:
        return None
    phase = (
        "kimodo_model_loading"
        if "loading weights" in clean.lower()
        else "kimodo_inference"
    )
    return phase, completed, total


@dataclass
class _PendingRequest:
    """One in-flight request's context, matched to its eventual response by
    strict FIFO order -- the worker subprocess reads and answers stdin lines
    one at a time, in the order it receives them."""

    log_path: Path
    is_batch: bool
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None
    progress_details: Mapping[str, Any] | None = None


class _KimodoRuntimeWorker:
    """Persistent Kimodo runtime subprocess with non-blocking batch submission.

    A background thread does nothing but read the subprocess's stdout and
    resolve each response as it arrives -- no ``bpy`` calls happen there, so
    it's safe to run concurrently with ``bpy``-touching work on the caller's
    thread. Callers can submit many requests up front (``submit``/
    ``submit_batch``) without blocking, then collect results (``wait_one``/
    ``wait_next_batch_result``) whenever they're ready to consume them, so
    the GPU worker is never left idle waiting on the caller.
    """

    def __init__(self, kimodo_python: Path) -> None:
        self.process = subprocess.Popen(
            _runtime_command(kimodo_python),
            env=os.environ.copy(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._pending: deque[_PendingRequest] = deque()
        self._results: queue.Queue[Path | list[Path] | RuntimeError] = queue.Queue()
        self._reader_thread = threading.Thread(
            target=self._read_responses, daemon=True
        )
        self._reader_thread.start()

    def _resolve_response(
        self, pending: _PendingRequest, response: Mapping[str, Any]
    ) -> Path | list[Path] | RuntimeError:
        if pending.is_batch and "runtime_manifest_paths" in response:
            manifest_paths = [
                Path(path).resolve() for path in response["runtime_manifest_paths"]
            ]
        elif not pending.is_batch and "runtime_manifest_path" in response:
            manifest_paths = [Path(response["runtime_manifest_path"]).resolve()]
        else:
            return RuntimeError(
                f"Kimodo runtime failed: {response.get('error_type', 'RuntimeError')}: "
                f"{response.get('message', 'no manifest was produced')}; "
                f"see {pending.log_path}"
            )
        for manifest in manifest_paths:
            document = json.loads(manifest.read_text(encoding="utf-8"))
            if int(document.get("completed_candidate_count", 0)) < 1:
                return RuntimeError(
                    f"Kimodo runtime produced no valid candidate; see {manifest}"
                )
        return manifest_paths if pending.is_batch else manifest_paths[0]

    def _read_responses(self) -> None:
        assert self.process.stdout is not None
        current: _PendingRequest | None = None
        log_handle = None
        started_at = time.monotonic()
        try:
            for line in self.process.stdout:
                if current is None:
                    try:
                        current = self._pending.popleft()
                    except IndexError:
                        # Output with no pending request yet -- e.g. the
                        # subprocess's own startup banner, printed before
                        # anything was ever submitted. Not attributable to
                        # any request's log; drop it.
                        continue
                    current.log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_handle = current.log_path.open("a", encoding="utf-8")
                    started_at = time.monotonic()
                progress = _parse_kimodo_progress_line(line)
                if progress is not None and current.progress_callback is not None:
                    phase, completed, total = progress
                    details = dict(current.progress_details or {})
                    details.update(
                        {
                            "elapsed_seconds": time.monotonic() - started_at,
                            "runtime_progress_label": phase,
                        }
                    )
                    current.progress_callback(
                        {
                            "kind": "actor",
                            "phase": phase,
                            "completed": completed,
                            "total": total,
                            **details,
                        }
                    )
                response_start = line.find(RUNTIME_RESPONSE_PREFIX)
                if response_start < 0:
                    log_handle.write(line)
                    log_handle.flush()
                    continue
                log_handle.write(line[:response_start])
                log_handle.close()
                log_handle = None
                response = json.loads(
                    line[response_start + len(RUNTIME_RESPONSE_PREFIX) :]
                )
                self._results.put(self._resolve_response(current, response))
                current = None
        finally:
            if log_handle is not None:
                log_handle.close()
            if current is not None:
                self._results.put(
                    RuntimeError("Kimodo worker exited without a response")
                )
            while True:
                try:
                    self._pending.popleft()
                except IndexError:
                    break
                self._results.put(
                    RuntimeError("Kimodo worker exited without a response")
                )

    def _submit_line(self, line: str, pending: _PendingRequest) -> None:
        if self.process.poll() is not None:
            raise RuntimeError(
                f"Kimodo worker exited with code {self.process.returncode}"
            )
        assert self.process.stdin is not None
        self._pending.append(pending)
        self.process.stdin.write(f"{line}\n")
        self.process.stdin.flush()

    def submit(
        self,
        request_path: Path,
        log_path: Path,
        *,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
        progress_details: Mapping[str, Any] | None = None,
    ) -> None:
        """Queue one single-item request without blocking for its result."""

        self._submit_line(
            str(request_path),
            _PendingRequest(
                log_path=log_path,
                is_batch=False,
                progress_callback=progress_callback,
                progress_details=progress_details,
            ),
        )

    def wait_one(self) -> Path:
        """Block for the result of the oldest not-yet-collected single request."""

        result = self._results.get()
        if isinstance(result, RuntimeError):
            raise result
        assert isinstance(result, Path)
        return result

    def run(
        self,
        request_path: Path,
        log_path: Path,
        *,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
        progress_details: Mapping[str, Any] | None = None,
    ) -> Path:
        self.submit(
            request_path,
            log_path,
            progress_callback=progress_callback,
            progress_details=progress_details,
        )
        return self.wait_one()

    def submit_batch(
        self,
        request_paths: Sequence[Path],
        batch_request_path: Path,
        log_path: Path,
        *,
        seed: int,
        numpy_seed: int,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
        progress_details: Mapping[str, Any] | None = None,
    ) -> None:
        """Write and queue a batch request without blocking for its result."""

        document = {
            "schema_version": RUNTIME_SCHEMA_VERSION,
            "seed": seed,
            "numpy_seed": numpy_seed,
            "items": [
                str(Path(path).expanduser().resolve()) for path in request_paths
            ],
        }
        _json_dump(batch_request_path, document)
        self._submit_line(
            str(batch_request_path),
            _PendingRequest(
                log_path=log_path,
                is_batch=True,
                progress_callback=progress_callback,
                progress_details=progress_details,
            ),
        )

    def wait_next_batch_result(self) -> list[Path]:
        """Block for the result of the oldest not-yet-collected batch request."""

        result = self._results.get()
        if isinstance(result, RuntimeError):
            raise result
        assert isinstance(result, list)
        return result

    def close(self) -> None:
        if self.process.poll() is not None:
            return
        assert self.process.stdin is not None
        self.process.stdin.close()
        self.process.wait()
        self._reader_thread.join(timeout=5.0)


_RUNTIME_WORKERS: dict[Path, _KimodoRuntimeWorker] = {}


def _close_runtime_workers() -> None:
    for worker in _RUNTIME_WORKERS.values():
        worker.close()
    _RUNTIME_WORKERS.clear()


atexit.register(_close_runtime_workers)


def _get_runtime_worker(kimodo_python: Path) -> _KimodoRuntimeWorker:
    worker = _RUNTIME_WORKERS.get(kimodo_python)
    if worker is None:
        worker = _KimodoRuntimeWorker(kimodo_python)
        _RUNTIME_WORKERS[kimodo_python] = worker
    return worker


def _submit_batch_runtime(
    kimodo_python: Path,
    request_paths: Sequence[Path],
    batch_request_path: Path,
    log_path: Path,
    *,
    seed: int,
    numpy_seed: int,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    progress_details: Mapping[str, Any] | None = None,
) -> None:
    """Queue a batch of independent requests on the persistent worker, without
    blocking for the result -- pair with :func:`_wait_batch_runtime_result`."""

    _get_runtime_worker(kimodo_python).submit_batch(
        request_paths,
        batch_request_path,
        log_path,
        seed=seed,
        numpy_seed=numpy_seed,
        progress_callback=progress_callback,
        progress_details=progress_details,
    )


def _wait_batch_runtime_result(kimodo_python: Path) -> list[Path]:
    """Block for the oldest not-yet-collected batch submitted on this worker."""

    return _get_runtime_worker(kimodo_python).wait_next_batch_result()
