# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Configuration and motion schedule for one Kimodo actor."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from perpetua.pipelines.shared.kimodo.model import (
    MAX_SEGMENT_FRAMES,
    MODEL_ID,
)

from .prompt_bank import SECTIONS, PromptSection

__all__ = [
    "ActorPipelineConfig",
    "MotionSegment",
]


def _plain_filename(value: str, name: str, suffix: str) -> str:
    if not value or Path(value).name != value or not value.lower().endswith(suffix):
        raise ValueError(f"{name} must be a plain {suffix} filename")
    return value


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_float(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


@dataclass(frozen=True)
class MotionSegment:
    """One prompt-bank section and its preferred route allocation."""

    section: PromptSection
    frames: int
    distance_metres: float

    def __post_init__(self) -> None:
        section = str(self.section).strip().lower()
        if section not in SECTIONS:
            raise ValueError(
                f"segment section must be one of {SECTIONS}, got {section!r}"
            )
        frames = _positive_int(self.frames, "segment frames")
        if frames > MAX_SEGMENT_FRAMES:
            raise ValueError(
                f"NVIDIA Kimodo segments contain at most {MAX_SEGMENT_FRAMES} frames"
            )
        object.__setattr__(self, "section", section)
        object.__setattr__(self, "frames", frames)
        object.__setattr__(
            self,
            "distance_metres",
            _nonnegative_float(self.distance_metres, "segment distance_metres"),
        )


@dataclass(frozen=True)
class ActorPipelineConfig:
    """Kimodo generation and validation policy for indoor actors."""

    segments: tuple[MotionSegment, ...] = (MotionSegment("free", 300, 0.0),)
    # Frames of predecessor context Kimodo regenerates at each prompt boundary.
    num_transition_frames: int = 5
    # How many poses a collision retry pins to the motion either side of it. Two adjacent
    # frames fix position and, through their difference, velocity - so the repaired span
    # leaves each seam moving the way its neighbour was. This is deliberately not the
    # transition width: Kimodo's FullBodyConstraintSet is a keyframing tool.
    boundary_keyframes: int = 2
    fps: int = 30
    start_frame: int = 1
    seed: int = 42
    denoising_steps: int = 100
    prompt_frames: int = 300
    kimodo_microbatch_size: int | None = None
    maximum_penetration_depth: float = 0.01
    scene_filename: str = "scene.blend"
    semantic_metadata_filename: str = "MaskTag.json"
    solve_state_filename: str = "solve_state.json"
    scene_layout_filename: str = "scene_layout.json"
    overwrite: bool = False
    bedlam_body_texture: str | Path | None = field(default=None, kw_only=True)
    bedlam_clothing_overlay: str | Path | None = field(default=None, kw_only=True)
    bedlam_wardrobe_catalog: str | Path | None = field(default=None, kw_only=True)
    bedlam_clothing_overlays: tuple[str | Path, ...] | None = field(default=None, kw_only=True)
    bedlam_shoe_texture: str | Path | None = field(default=None, kw_only=True)
    bedlam_groom_path: str | Path | None = field(default=None, kw_only=True)
    bedlam_hair_preset: str | None = field(default=None, kw_only=True)
    bedlam_hair_melanin: float | None = field(default=None, kw_only=True)
    bedlam_hair_redness: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if self.bedlam_clothing_overlays is not None:
            if self.bedlam_clothing_overlay is not None:
                raise ValueError("bedlam_clothing_overlay conflicts with bedlam_clothing_overlays")
            if self.bedlam_wardrobe_catalog is None:
                raise ValueError("bedlam_clothing_overlays requires bedlam_wardrobe_catalog")
            if not self.bedlam_clothing_overlays:
                raise ValueError("bedlam_clothing_overlays must not be empty")
        hair_values = (
            self.bedlam_hair_preset,
            self.bedlam_hair_melanin,
            self.bedlam_hair_redness,
        )
        if any(value is not None for value in hair_values) and not all(
            value is not None for value in hair_values
        ):
            raise ValueError("BEDLAM hair preset, melanin, and redness must be set together")
        if all(value is not None for value in hair_values):
            if not isinstance(self.bedlam_hair_preset, str) or not self.bedlam_hair_preset:
                raise ValueError("BEDLAM hair preset must be a nonempty string")
            for value, name in (
                (self.bedlam_hair_melanin, "melanin"),
                (self.bedlam_hair_redness, "redness"),
            ):
                number = float(value)
                if not 0.0 <= number <= 1.0:
                    raise ValueError(f"BEDLAM hair {name} must be in [0, 1]")
                object.__setattr__(self, f"bedlam_hair_{name}", number)
        segments = tuple(
            segment if isinstance(segment, MotionSegment) else MotionSegment(**segment)
            for segment in self.segments
        )
        if not segments:
            raise ValueError("segments must not be empty")
        transition_frames = _positive_int(
            self.num_transition_frames, "num_transition_frames"
        )
        # A single segment has no predecessor overlap, so its duration need not exceed
        # the configured transition width.
        if len(segments) > 1 and transition_frames >= min(
            segment.frames for segment in segments
        ):
            raise ValueError("num_transition_frames must be shorter than every segment")
        boundary_keyframes = _positive_int(
            self.boundary_keyframes, "boundary_keyframes"
        )
        if boundary_keyframes >= MAX_SEGMENT_FRAMES:
            raise ValueError(
                f"boundary_keyframes must be under {MAX_SEGMENT_FRAMES}"
            )
        if self.fps != 30:
            raise ValueError("Kimodo SMPL-X assembly requires exactly 30 fps")
        if self.start_frame != 1:
            raise ValueError("the official SMPL-X importer requires start_frame=1")
        _positive_int(self.denoising_steps, "denoising_steps")
        if not 1 <= self.prompt_frames <= 300:
            raise ValueError("prompt_frames must be in 1..300")
        if self.kimodo_microbatch_size is not None and (
            isinstance(self.kimodo_microbatch_size, bool)
            or not isinstance(self.kimodo_microbatch_size, int)
            or self.kimodo_microbatch_size < 1
        ):
            raise ValueError("kimodo_microbatch_size must be a positive integer")
        _nonnegative_float(self.maximum_penetration_depth, "maximum_penetration_depth")
        for name in (
            "overwrite",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        object.__setattr__(self, "segments", segments)
        for name in (
            "bedlam_body_texture",
            "bedlam_clothing_overlay",
            "bedlam_wardrobe_catalog",
            "bedlam_shoe_texture",
            "bedlam_groom_path",
        ):
            value = getattr(self, name)
            object.__setattr__(
                self,
                name,
                None if value is None else str(Path(value).expanduser().resolve()),
            )
        object.__setattr__(self, "bedlam_clothing_overlays", None if self.bedlam_clothing_overlays is None else tuple(str(Path(path).expanduser().resolve()) for path in self.bedlam_clothing_overlays))
        object.__setattr__(self, "num_transition_frames", transition_frames)
        object.__setattr__(self, "boundary_keyframes", boundary_keyframes)
        object.__setattr__(
            self,
            "scene_filename",
            _plain_filename(self.scene_filename, "scene_filename", ".blend"),
        )
        object.__setattr__(
            self,
            "solve_state_filename",
            _plain_filename(
                self.solve_state_filename,
                "solve_state_filename",
                ".json",
            ),
        )
        object.__setattr__(
            self,
            "semantic_metadata_filename",
            _plain_filename(
                self.semantic_metadata_filename,
                "semantic_metadata_filename",
                ".json",
            ),
        )
        object.__setattr__(
            self,
            "scene_layout_filename",
            _plain_filename(
                self.scene_layout_filename,
                "scene_layout_filename",
                ".json",
            ),
        )

    @classmethod
    def from_prompt_schedule(
        cls, schedule: Any, **options: Any
    ) -> "ActorPipelineConfig":
        """Build the actor config from the deterministic Kimodo scheduler."""

        fps = int(schedule.fps)
        segments = tuple(
            MotionSegment(
                section="ordinary",
                frames=segment.frame_count,
                distance_metres=(
                    0.0
                    if getattr(segment.mode, "value", segment.mode) == "in_place"
                    else float(segment.audited_speed_mps) * segment.frame_count / fps
                ),
            )
            for segment in schedule.segments
        )
        return cls(segments=segments, fps=fps, seed=int(schedule.seed), **options)

    @property
    def segment_frames(self) -> tuple[int, ...]:
        return tuple(segment.frames for segment in self.segments)

    @property
    def model_name(self) -> str:
        return MODEL_ID

    @property
    def target_frames(self) -> int:
        return sum(self.segment_frames)

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.target_frames - 1

    @property
    def segment_boundaries(self) -> tuple[int, ...]:
        boundaries = [0]
        for frame_count in self.segment_frames:
            boundaries.append(boundaries[-1] + frame_count)
        return tuple(boundaries)

    @property
    def segment_boundary_samples(self) -> tuple[int, ...]:
        samples = {0, self.target_frames - 1}
        for boundary in self.segment_boundaries[1:-1]:
            samples.update((boundary - 1, boundary))
        return tuple(sorted(samples))
