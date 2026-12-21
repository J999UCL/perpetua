# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Deterministic prompt schedules for long-form Kimodo generation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Sequence

__all__ = [
    "DEFAULT_DURATION_SECONDS",
    "DEFAULT_FPS",
    "DEFAULT_SEGMENT_FRAMES",
    "DEFAULT_SEGMENT_COUNT",
    "DEFAULT_TOTAL_FRAMES",
    "PromptCatalog",
    "PromptCatalogEntry",
    "PromptMode",
    "PromptSchedule",
    "PromptScheduleError",
    "PromptSegment",
    "build_prompt_schedule",
    "prompt_catalog_from_json",
    "prompt_catalog_to_json",
    "prompt_schedule_from_json",
    "prompt_schedule_to_json",
]

DEFAULT_DURATION_SECONDS = 600
DEFAULT_FPS = 30
DEFAULT_SEGMENT_FRAMES = 300
DEFAULT_SEGMENT_COUNT = 60
DEFAULT_TOTAL_FRAMES = DEFAULT_DURATION_SECONDS * DEFAULT_FPS
SCHEMA_VERSION = 1

_ID_SEPARATOR_PATTERN = re.compile(r"[^a-z0-9]+")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class PromptScheduleError(ValueError):
    """Raised when prompt catalog or schedule data violates its contract."""


class PromptMode(str, Enum):
    """Whether a prompt consumes a route or remains near one route anchor."""

    LOCOMOTION = "locomotion"
    IN_PLACE = "in_place"


_CONTEXTS_BY_MODE = {
    PromptMode.LOCOMOTION: frozenset(
        {
            "start",
            "locomotion_to_locomotion",
            "in_place_to_locomotion",
        }
    ),
    PromptMode.IN_PLACE: frozenset(
        {
            "start",
            "locomotion_to_in_place",
            "in_place_to_in_place",
        }
    ),
}

Seed = int | str


def _canonicalize_id(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("action_id must be a string")
    canonical = _ID_SEPARATOR_PATTERN.sub("-", value.casefold()).strip("-")
    if not canonical:
        raise PromptScheduleError("action_id must contain a letter or digit")
    return canonical


def _nonempty_text(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    normalized = value.strip()
    if not normalized:
        raise PromptScheduleError(f"{name} must be nonempty")
    return normalized


def _finite_nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise PromptScheduleError(f"{name} must be finite and non-negative")
    return result


def _finite_positive(value: float, name: str) -> float:
    result = _finite_nonnegative(value, name)
    if result == 0.0:
        raise PromptScheduleError(f"{name} must be positive")
    return result


def _validate_seed(seed: Seed) -> Seed:
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        raise TypeError("seed must be an integer or string")
    if isinstance(seed, str) and not seed:
        raise PromptScheduleError("string seeds must be nonempty")
    return seed


def _seed_bytes(seed: Seed) -> bytes:
    seed = _validate_seed(seed)
    kind = "int" if isinstance(seed, int) else "str"
    return json.dumps(
        {"type": kind, "value": seed},
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _require_exact_keys(
    value: Mapping[str, Any], expected: frozenset[str], name: str
) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    actual = frozenset(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise PromptScheduleError(
            f"{name} has invalid keys; missing={missing}, extra={extra}"
        )


@dataclass(frozen=True)
class PromptCatalogEntry:
    """One immutable, audited semantic action available to the scheduler."""

    action_id: str
    mode: PromptMode
    base_prompt: str
    context_variants: Mapping[str, str]
    audited_speed_mps: float
    audited_root_drift_m: float
    audited_envelope_radius_m: float
    audited_envelope_height_m: float

    def __post_init__(self) -> None:
        action_id = _canonicalize_id(self.action_id)
        try:
            mode = PromptMode(self.mode)
        except ValueError as exc:
            raise PromptScheduleError(f"unknown prompt mode: {self.mode!r}") from exc
        base_prompt = _nonempty_text(self.base_prompt, "base_prompt")
        if not isinstance(self.context_variants, Mapping):
            raise TypeError("context_variants must be a mapping")
        expected_contexts = _CONTEXTS_BY_MODE[mode]
        actual_contexts = frozenset(self.context_variants)
        if actual_contexts != expected_contexts:
            missing = sorted(expected_contexts - actual_contexts)
            extra = sorted(actual_contexts - expected_contexts)
            raise PromptScheduleError(
                f"context_variants for {action_id!r} are incomplete; "
                f"missing={missing}, extra={extra}"
            )
        variants = MappingProxyType(
            {
                context: _nonempty_text(
                    self.context_variants[context],
                    f"context_variants[{context!r}]",
                )
                for context in sorted(expected_contexts)
            }
        )
        speed = _finite_nonnegative(self.audited_speed_mps, "audited_speed_mps")
        if mode is PromptMode.LOCOMOTION and speed == 0.0:
            raise PromptScheduleError(
                "locomotion entries must have a positive audited_speed_mps"
            )

        object.__setattr__(self, "action_id", action_id)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "base_prompt", base_prompt)
        object.__setattr__(self, "context_variants", variants)
        object.__setattr__(self, "audited_speed_mps", speed)
        object.__setattr__(
            self,
            "audited_root_drift_m",
            _finite_nonnegative(
                self.audited_root_drift_m, "audited_root_drift_m"
            ),
        )
        object.__setattr__(
            self,
            "audited_envelope_radius_m",
            _finite_positive(
                self.audited_envelope_radius_m, "audited_envelope_radius_m"
            ),
        )
        object.__setattr__(
            self,
            "audited_envelope_height_m",
            _finite_positive(
                self.audited_envelope_height_m, "audited_envelope_height_m"
            ),
        )

    def prompt_for(self, context: str) -> str:
        """Return the explicitly audited prompt for one transition context."""

        try:
            return self.context_variants[context]
        except KeyError as exc:
            raise PromptScheduleError(
                f"action {self.action_id!r} has no prompt for context {context!r}"
            ) from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "mode": self.mode.value,
            "base_prompt": self.base_prompt,
            "context_variants": dict(self.context_variants),
            "audited_speed_mps": self.audited_speed_mps,
            "audited_root_drift_m": self.audited_root_drift_m,
            "audited_envelope_radius_m": self.audited_envelope_radius_m,
            "audited_envelope_height_m": self.audited_envelope_height_m,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PromptCatalogEntry":
        _require_exact_keys(
            value,
            frozenset(
                {
                    "action_id",
                    "mode",
                    "base_prompt",
                    "context_variants",
                    "audited_speed_mps",
                    "audited_root_drift_m",
                    "audited_envelope_radius_m",
                    "audited_envelope_height_m",
                }
            ),
            "prompt catalog entry",
        )
        return cls(**value)


@dataclass(frozen=True)
class PromptCatalog:
    """A canonical prompt catalog whose input ordering has no meaning."""

    entries: tuple[PromptCatalogEntry, ...]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise PromptScheduleError(
                f"unsupported prompt catalog schema_version: {self.schema_version}"
            )
        entries = tuple(self.entries)
        if not all(isinstance(entry, PromptCatalogEntry) for entry in entries):
            raise TypeError("entries must contain PromptCatalogEntry values")
        canonical_entries = tuple(sorted(entries, key=lambda entry: entry.action_id))
        ids = [entry.action_id for entry in canonical_entries]
        if len(ids) != len(set(ids)):
            raise PromptScheduleError("prompt catalog action_id values must be unique")
        for mode in PromptMode:
            count = sum(entry.mode is mode for entry in canonical_entries)
            if count < 2:
                raise PromptScheduleError(
                    f"prompt catalog requires at least two {mode.value} entries"
                )
        object.__setattr__(self, "entries", canonical_entries)

    @property
    def digest(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), allow_nan=False, indent=indent, sort_keys=True
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PromptCatalog":
        _require_exact_keys(
            value,
            frozenset({"schema_version", "entries"}),
            "prompt catalog",
        )
        entries = value["entries"]
        if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
            raise TypeError("prompt catalog entries must be a sequence")
        return cls(
            tuple(PromptCatalogEntry.from_dict(entry) for entry in entries),
            schema_version=value["schema_version"],
        )

    @classmethod
    def from_json(cls, value: str) -> "PromptCatalog":
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as exc:
            raise PromptScheduleError("invalid prompt catalog JSON") from exc
        return cls.from_dict(decoded)


@dataclass(frozen=True)
class PromptSegment:
    """One 10-second Kimodo generation request on a zero-based timeline."""

    index: int
    start_frame: int
    end_frame_exclusive: int
    action_id: str
    mode: PromptMode
    context: str
    prompt: str
    audited_speed_mps: float
    audited_root_drift_m: float
    audited_envelope_radius_m: float
    audited_envelope_height_m: float

    def __post_init__(self) -> None:
        for name in ("index", "start_frame", "end_frame_exclusive"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if self.index < 0 or self.start_frame < 0:
            raise PromptScheduleError("segment index and start_frame cannot be negative")
        if self.end_frame_exclusive - self.start_frame != DEFAULT_SEGMENT_FRAMES:
            raise PromptScheduleError(
                f"each prompt segment must contain {DEFAULT_SEGMENT_FRAMES} frames"
            )
        object.__setattr__(self, "action_id", _canonicalize_id(self.action_id))
        try:
            mode = PromptMode(self.mode)
        except ValueError as exc:
            raise PromptScheduleError(f"unknown prompt mode: {self.mode!r}") from exc
        if self.context not in _CONTEXTS_BY_MODE[mode]:
            raise PromptScheduleError(
                f"context {self.context!r} is invalid for mode {mode.value!r}"
            )
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "prompt", _nonempty_text(self.prompt, "prompt"))
        object.__setattr__(
            self,
            "audited_speed_mps",
            _finite_nonnegative(self.audited_speed_mps, "audited_speed_mps"),
        )
        if mode is PromptMode.LOCOMOTION and self.audited_speed_mps == 0.0:
            raise PromptScheduleError(
                "locomotion segments must have a positive audited_speed_mps"
            )
        object.__setattr__(
            self,
            "audited_root_drift_m",
            _finite_nonnegative(
                self.audited_root_drift_m, "audited_root_drift_m"
            ),
        )
        object.__setattr__(
            self,
            "audited_envelope_radius_m",
            _finite_positive(
                self.audited_envelope_radius_m, "audited_envelope_radius_m"
            ),
        )
        object.__setattr__(
            self,
            "audited_envelope_height_m",
            _finite_positive(
                self.audited_envelope_height_m, "audited_envelope_height_m"
            ),
        )

    @property
    def frame_count(self) -> int:
        return self.end_frame_exclusive - self.start_frame

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_frame": self.start_frame,
            "end_frame_exclusive": self.end_frame_exclusive,
            "action_id": self.action_id,
            "mode": self.mode.value,
            "context": self.context,
            "prompt": self.prompt,
            "audited_speed_mps": self.audited_speed_mps,
            "audited_root_drift_m": self.audited_root_drift_m,
            "audited_envelope_radius_m": self.audited_envelope_radius_m,
            "audited_envelope_height_m": self.audited_envelope_height_m,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PromptSegment":
        _require_exact_keys(
            value,
            frozenset(
                {
                    "index",
                    "start_frame",
                    "end_frame_exclusive",
                    "action_id",
                    "mode",
                    "context",
                    "prompt",
                    "audited_speed_mps",
                    "audited_root_drift_m",
                    "audited_envelope_radius_m",
                    "audited_envelope_height_m",
                }
            ),
            "prompt segment",
        )
        return cls(**value)


@dataclass(frozen=True)
class PromptSchedule:
    """An immutable, exact 600-second prompt schedule."""

    seed: Seed
    catalog_digest: str
    segments: tuple[PromptSegment, ...]
    fps: int = DEFAULT_FPS
    total_frames: int = DEFAULT_TOTAL_FRAMES
    segment_frames: int = DEFAULT_SEGMENT_FRAMES
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        seed = _validate_seed(self.seed)
        if self.schema_version != SCHEMA_VERSION:
            raise PromptScheduleError(
                f"unsupported prompt schedule schema_version: {self.schema_version}"
            )
        if self.fps != DEFAULT_FPS:
            raise PromptScheduleError(f"prompt schedules must run at {DEFAULT_FPS} fps")
        if self.total_frames != DEFAULT_TOTAL_FRAMES:
            raise PromptScheduleError(
                f"prompt schedules must contain {DEFAULT_TOTAL_FRAMES} frames"
            )
        if self.segment_frames != DEFAULT_SEGMENT_FRAMES:
            raise PromptScheduleError(
                f"prompt schedules must use {DEFAULT_SEGMENT_FRAMES}-frame segments"
            )
        if not isinstance(self.catalog_digest, str) or _SHA256_PATTERN.fullmatch(
            self.catalog_digest
        ) is None:
            raise PromptScheduleError("catalog_digest must be a SHA-256 hex digest")
        segments = tuple(self.segments)
        if len(segments) != DEFAULT_SEGMENT_COUNT:
            raise PromptScheduleError(
                f"prompt schedules must contain {DEFAULT_SEGMENT_COUNT} segments"
            )

        mode_counts = {mode: 0 for mode in PromptMode}
        previous: PromptSegment | None = None
        run_length = 0
        for index, segment in enumerate(segments):
            if not isinstance(segment, PromptSegment):
                raise TypeError("segments must contain PromptSegment values")
            expected_start = index * DEFAULT_SEGMENT_FRAMES
            if segment.index != index or segment.start_frame != expected_start:
                raise PromptScheduleError(
                    "segment indices and frame ranges must be contiguous and canonical"
                )
            if segment.end_frame_exclusive != expected_start + DEFAULT_SEGMENT_FRAMES:
                raise PromptScheduleError("segment end frame is inconsistent")
            expected_context = (
                "start"
                if previous is None
                else f"{previous.mode.value}_to_{segment.mode.value}"
            )
            if segment.context != expected_context:
                raise PromptScheduleError(
                    f"segment {index} has context {segment.context!r}; "
                    f"expected {expected_context!r}"
                )
            if previous is not None and segment.action_id == previous.action_id:
                raise PromptScheduleError("adjacent segments cannot repeat an action")
            run_length = (
                run_length + 1
                if previous is not None and previous.mode is segment.mode
                else 1
            )
            if run_length > 2:
                raise PromptScheduleError(
                    "a prompt schedule cannot contain more than two adjacent "
                    "segments of the same mode"
                )
            mode_counts[segment.mode] += 1
            previous = segment

        if any(count != DEFAULT_SEGMENT_COUNT // 2 for count in mode_counts.values()):
            raise PromptScheduleError(
                "prompt schedules must contain exactly 30 locomotion and 30 "
                "in_place segments"
            )
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "segments", segments)

    @property
    def duration_seconds(self) -> int:
        return self.total_frames // self.fps

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "catalog_digest": self.catalog_digest,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "segment_frames": self.segment_frames,
            "segments": [segment.to_dict() for segment in self.segments],
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), allow_nan=False, indent=indent, sort_keys=True
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PromptSchedule":
        _require_exact_keys(
            value,
            frozenset(
                {
                    "schema_version",
                    "seed",
                    "catalog_digest",
                    "fps",
                    "total_frames",
                    "segment_frames",
                    "segments",
                }
            ),
            "prompt schedule",
        )
        segments = value["segments"]
        if isinstance(segments, (str, bytes)) or not isinstance(segments, Sequence):
            raise TypeError("prompt schedule segments must be a sequence")
        return cls(
            seed=value["seed"],
            catalog_digest=value["catalog_digest"],
            segments=tuple(PromptSegment.from_dict(segment) for segment in segments),
            fps=value["fps"],
            total_frames=value["total_frames"],
            segment_frames=value["segment_frames"],
            schema_version=value["schema_version"],
        )

    @classmethod
    def from_json(cls, value: str) -> "PromptSchedule":
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as exc:
            raise PromptScheduleError("invalid prompt schedule JSON") from exc
        return cls.from_dict(decoded)


def _rank(seed: Seed, namespace: str, value: str) -> bytes:
    digest = hashlib.sha256()
    digest.update(_seed_bytes(seed))
    for component in (namespace, value):
        encoded = component.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    return digest.digest()


def _mode_sequence(seed: Seed) -> tuple[PromptMode, ...]:
    modes: list[PromptMode] = []
    for pair_index in range(DEFAULT_SEGMENT_COUNT // 2):
        pair = (
            (PromptMode.LOCOMOTION, PromptMode.IN_PLACE)
            if _rank(seed, "mode-pair", str(pair_index))[0] & 1 == 0
            else (PromptMode.IN_PLACE, PromptMode.LOCOMOTION)
        )
        modes.extend(pair)
    return tuple(modes)


def build_prompt_schedule(
    catalog: PromptCatalog | Sequence[PromptCatalogEntry], *, seed: Seed
) -> PromptSchedule:
    """Build the canonical 600-second schedule for ``seed``.

    Candidate ranking depends only on the seed, segment index, and canonical
    action ID. The incoming catalog order therefore cannot affect the result.
    """

    if not isinstance(catalog, PromptCatalog):
        catalog = PromptCatalog(tuple(catalog))
    seed = _validate_seed(seed)
    entries_by_mode = {
        mode: tuple(entry for entry in catalog.entries if entry.mode is mode)
        for mode in PromptMode
    }

    segments: list[PromptSegment] = []
    previous_entry: PromptCatalogEntry | None = None
    for index, mode in enumerate(_mode_sequence(seed)):
        ranked = sorted(
            entries_by_mode[mode],
            key=lambda entry: (
                _rank(seed, f"segment-{index}", entry.action_id),
                entry.action_id,
            ),
        )
        entry = next(
            (
                candidate
                for candidate in ranked
                if previous_entry is None
                or candidate.action_id != previous_entry.action_id
            ),
            None,
        )
        if entry is None:
            raise PromptScheduleError(
                f"no non-repeating {mode.value} action exists for segment {index}"
            )
        context = (
            "start"
            if previous_entry is None
            else f"{previous_entry.mode.value}_to_{mode.value}"
        )
        start_frame = index * DEFAULT_SEGMENT_FRAMES
        segments.append(
            PromptSegment(
                index=index,
                start_frame=start_frame,
                end_frame_exclusive=start_frame + DEFAULT_SEGMENT_FRAMES,
                action_id=entry.action_id,
                mode=entry.mode,
                context=context,
                prompt=entry.prompt_for(context),
                audited_speed_mps=entry.audited_speed_mps,
                audited_root_drift_m=entry.audited_root_drift_m,
                audited_envelope_radius_m=entry.audited_envelope_radius_m,
                audited_envelope_height_m=entry.audited_envelope_height_m,
            )
        )
        previous_entry = entry

    return PromptSchedule(
        seed=seed,
        catalog_digest=catalog.digest,
        segments=tuple(segments),
    )


def prompt_catalog_to_json(
    catalog: PromptCatalog, *, indent: int | None = None
) -> str:
    return catalog.to_json(indent=indent)


def prompt_catalog_from_json(value: str) -> PromptCatalog:
    return PromptCatalog.from_json(value)


def prompt_schedule_to_json(
    schedule: PromptSchedule, *, indent: int | None = None
) -> str:
    return schedule.to_json(indent=indent)


def prompt_schedule_from_json(value: str) -> PromptSchedule:
    return PromptSchedule.from_json(value)
