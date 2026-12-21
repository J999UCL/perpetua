# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Pure NumPy validation for animated actor motion and navigation routes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ExactCollisionReason",
    "SelectedCollisionFrame",
    "SelectiveCollisionPlan",
    "FailureCode",
    "MeasurementAggregate",
    "ValidationMeasurement",
    "ValidationMetric",
    "ValidationFailure",
    "ValidationResult",
    "check_floor_support",
    "check_headroom",
    "check_penetration_thresholds",
    "check_route_bounds",
    "check_transition_discontinuities",
    "check_locomotion_consistency",
    "check_unsupported_drops",
    "blender_frame_to_sample_index",
    "sample_index_to_blender_frame",
    "select_compact_collision_frames",
    "select_exact_collision_frames",
]


class ExactCollisionReason(str, Enum):
    """Deterministic reasons for running an exact collision check."""

    ROUTE_ENDPOINT = "route_endpoint"
    ROUTE_WAYPOINT = "route_waypoint"
    SECTION_MINIMUM_CLEARANCE = "section_minimum_clearance"
    MAXIMUM_HORIZONTAL_REACH = "maximum_horizontal_reach"
    MAXIMUM_SUPPORT_RELATIVE_TOP = "maximum_support_relative_top"
    BROAD_PHASE_OVERLAP = "broad_phase_overlap"


_EXACT_COLLISION_REASON_ORDER = tuple(ExactCollisionReason)


class FailureCode(str, Enum):
    """Stable machine-readable reasons for route validation failure."""

    ROUTE_OUT_OF_BOUNDS = "route_out_of_bounds"
    FLOOR_NOT_SUPPORTED = "floor_not_supported"
    INSUFFICIENT_HEADROOM = "insufficient_headroom"
    PENETRATION_EXCEEDS_THRESHOLD = "penetration_exceeds_threshold"
    UNSUPPORTED_DROP = "unsupported_drop"
    TRANSITION_POSITION_DISCONTINUITY = "transition_position_discontinuity"
    TRANSITION_HEADING_DISCONTINUITY = "transition_heading_discontinuity"
    TRANSITION_VELOCITY_DISCONTINUITY = "transition_velocity_discontinuity"
    LOCOMOTION_DISTANCE_MISMATCH = "locomotion_distance_mismatch"
    LOCOMOTION_SPEED_MISMATCH = "locomotion_speed_mismatch"


class ValidationMetric(str, Enum):
    """Stable names for values emitted into actor validation reports."""

    SUPPORT_CLEARANCE = "support_clearance"
    PENETRATION_DEPTH = "penetration_depth"
    HEADROOM_CLEARANCE = "headroom_clearance"
    ROUTE_BOUNDS_VIOLATION = "route_bounds_violation"
    UNSUPPORTED_DROP = "unsupported_drop"
    TRANSITION_POSITION_DISCONTINUITY = "transition_position_discontinuity"
    TRANSITION_HEADING_DISCONTINUITY = "transition_heading_discontinuity"
    TRANSITION_VELOCITY_DISCONTINUITY = "transition_velocity_discontinuity"
    LOCOMOTION_SOURCE_STEP_DISTANCE = "locomotion_source_step_distance"
    LOCOMOTION_OUTPUT_STEP_DISTANCE = "locomotion_output_step_distance"
    LOCOMOTION_SOURCE_SPEED = "locomotion_source_speed"
    LOCOMOTION_OUTPUT_SPEED = "locomotion_output_speed"
    LOCOMOTION_SPEED_RELATIVE_ERROR = "locomotion_speed_relative_error"
    LOCOMOTION_SOURCE_DISTANCE = "locomotion_source_distance"
    LOCOMOTION_OUTPUT_DISTANCE = "locomotion_output_distance"
    LOCOMOTION_DISTANCE_RELATIVE_ERROR = "locomotion_distance_relative_error"


@dataclass(frozen=True)
class SelectedCollisionFrame:
    """One selected sample, its Blender frame, and all selection reasons."""

    sample_index: int
    blender_frame: int
    reasons: tuple[ExactCollisionReason, ...]


@dataclass(frozen=True)
class SelectiveCollisionPlan:
    """Exact-collision frames selected from aligned cheap diagnostics."""

    start_frame: int
    sample_count: int
    frames: tuple[SelectedCollisionFrame, ...]

    @property
    def sample_indices(self) -> tuple[int, ...]:
        return tuple(frame.sample_index for frame in self.frames)

    @property
    def blender_frames(self) -> tuple[int, ...]:
        return tuple(frame.blender_frame for frame in self.frames)


def _integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def sample_index_to_blender_frame(sample_index: int, *, start_frame: int) -> int:
    """Convert a zero-based aligned sample index to its Blender frame."""

    sample_index = _integer(sample_index, "sample_index")
    start_frame = _integer(start_frame, "start_frame")
    if sample_index < 0:
        raise ValueError("sample_index must be nonnegative")
    return start_frame + sample_index


def blender_frame_to_sample_index(blender_frame: int, *, start_frame: int) -> int:
    """Convert a Blender frame to its zero-based aligned sample index."""

    blender_frame = _integer(blender_frame, "blender_frame")
    start_frame = _integer(start_frame, "start_frame")
    sample_index = blender_frame - start_frame
    if sample_index < 0:
        raise ValueError("blender_frame precedes start_frame")
    return sample_index


def _aligned_float_samples(
    values: Sequence[float] | NDArray[np.float64],
    name: str,
    *,
    sample_count: int | None = None,
) -> NDArray[np.float64]:
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if sample_count is not None and len(samples) != sample_count:
        raise ValueError(
            f"{name} has {len(samples)} samples; expected {sample_count}"
        )
    if np.any(np.isnan(samples)):
        raise ValueError(f"{name} must not contain NaN")
    return samples


def _route_sections(
    sample_count: int,
    *,
    route_section_ids: Sequence[Any] | None,
    route_section_boundaries: Sequence[int] | None,
) -> tuple[tuple[int, int], ...]:
    if route_section_ids is not None and route_section_boundaries is not None:
        raise ValueError(
            "provide route_section_ids or route_section_boundaries, not both"
        )

    if route_section_ids is not None:
        section_ids = tuple(route_section_ids)
        if len(section_ids) != sample_count:
            raise ValueError(
                "route_section_ids has "
                f"{len(section_ids)} samples; expected {sample_count}"
            )
        sections = []
        start = 0
        for index in range(1, sample_count):
            if section_ids[index] != section_ids[index - 1]:
                sections.append((start, index))
                start = index
        sections.append((start, sample_count))
        return tuple(sections)

    if route_section_boundaries is not None:
        boundaries = tuple(
            _integer(value, "route_section_boundaries entry")
            for value in route_section_boundaries
        )
        if len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != sample_count:
            raise ValueError(
                "route_section_boundaries must be half-open boundaries beginning "
                "at 0 and ending at sample_count"
            )
        if any(right <= left for left, right in zip(boundaries, boundaries[1:])):
            raise ValueError("route_section_boundaries must be strictly increasing")
        return tuple(zip(boundaries, boundaries[1:]))

    return ((0, sample_count),)


def select_exact_collision_frames(
    *,
    start_frame: int,
    clearance: Sequence[float] | NDArray[np.float64],
    horizontal_reach: Sequence[float] | NDArray[np.float64],
    support_relative_top: Sequence[float] | NDArray[np.float64],
    broad_phase_risk: Sequence[bool] | NDArray[np.bool_],
    route_waypoint_sample_indices: Sequence[int] = (),
    route_section_ids: Sequence[Any] | None = None,
    route_section_boundaries: Sequence[int] | None = None,
) -> SelectiveCollisionPlan:
    """Select deterministic exact-collision frames from aligned diagnostics.

    ``route_section_boundaries`` uses half-open zero-based sample offsets and
    must include both ``0`` and ``sample_count``. Repeated section IDs create
    a new section whenever the ID changes. Ties select the earliest sample.
    """

    start_frame = _integer(start_frame, "start_frame")
    clearance_values = _aligned_float_samples(clearance, "clearance")
    sample_count = len(clearance_values)
    if sample_count == 0:
        raise ValueError("diagnostics must contain at least one sample")
    reach_values = _aligned_float_samples(
        horizontal_reach,
        "horizontal_reach",
        sample_count=sample_count,
    )
    top_values = _aligned_float_samples(
        support_relative_top,
        "support_relative_top",
        sample_count=sample_count,
    )
    risk_values = np.asarray(broad_phase_risk, dtype=np.bool_)
    if risk_values.ndim != 1 or len(risk_values) != sample_count:
        raise ValueError(
            "broad_phase_risk must be one-dimensional with "
            f"{sample_count} aligned samples"
        )

    reasons_by_sample: dict[int, set[ExactCollisionReason]] = {}

    def add(sample_index: int, reason: ExactCollisionReason) -> None:
        reasons_by_sample.setdefault(sample_index, set()).add(reason)

    add(0, ExactCollisionReason.ROUTE_ENDPOINT)
    add(sample_count - 1, ExactCollisionReason.ROUTE_ENDPOINT)

    for raw_index in route_waypoint_sample_indices:
        sample_index = _integer(raw_index, "route_waypoint_sample_indices entry")
        if not 0 <= sample_index < sample_count:
            raise ValueError(
                f"route waypoint sample index {sample_index} is outside "
                f"[0, {sample_count})"
            )
        add(sample_index, ExactCollisionReason.ROUTE_WAYPOINT)

    for section_start, section_end in _route_sections(
        sample_count,
        route_section_ids=route_section_ids,
        route_section_boundaries=route_section_boundaries,
    ):
        local_index = int(np.argmin(clearance_values[section_start:section_end]))
        add(
            section_start + local_index,
            ExactCollisionReason.SECTION_MINIMUM_CLEARANCE,
        )

    add(
        int(np.argmax(reach_values)),
        ExactCollisionReason.MAXIMUM_HORIZONTAL_REACH,
    )
    add(
        int(np.argmax(top_values)),
        ExactCollisionReason.MAXIMUM_SUPPORT_RELATIVE_TOP,
    )
    for sample_index in np.flatnonzero(risk_values):
        add(int(sample_index), ExactCollisionReason.BROAD_PHASE_OVERLAP)

    frames = tuple(
        SelectedCollisionFrame(
            sample_index=sample_index,
            blender_frame=sample_index_to_blender_frame(
                sample_index,
                start_frame=start_frame,
            ),
            reasons=tuple(
                reason
                for reason in _EXACT_COLLISION_REASON_ORDER
                if reason in reasons_by_sample[sample_index]
            ),
        )
        for sample_index in sorted(reasons_by_sample)
    )
    return SelectiveCollisionPlan(
        start_frame=start_frame,
        sample_count=sample_count,
        frames=frames,
    )


def select_compact_collision_frames(
    *,
    start_frame: int,
    clearance: Sequence[float] | NDArray[np.float64],
    inside_navigation: Sequence[bool] | NDArray[np.bool_],
    compact_clearance_threshold: float,
) -> SelectiveCollisionPlan:
    """Select frames whose generated root lies in compact or unknown space."""

    start_frame = _integer(start_frame, "start_frame")
    clearance_values = _aligned_float_samples(clearance, "clearance")
    inside = np.asarray(inside_navigation, dtype=np.bool_)
    if inside.shape != clearance_values.shape:
        raise ValueError("inside_navigation must align with clearance")
    threshold = float(compact_clearance_threshold)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("compact_clearance_threshold must be finite and nonnegative")
    selected = np.flatnonzero(
        ~inside | ~np.isfinite(clearance_values) | (clearance_values < threshold)
    )
    return SelectiveCollisionPlan(
        start_frame=start_frame,
        sample_count=len(clearance_values),
        frames=tuple(
            SelectedCollisionFrame(
                sample_index=int(sample_index),
                blender_frame=sample_index_to_blender_frame(
                    int(sample_index),
                    start_frame=start_frame,
                ),
                reasons=(ExactCollisionReason.BROAD_PHASE_OVERLAP,),
            )
            for sample_index in selected
        ),
    )


@dataclass(frozen=True)
class ValidationMeasurement:
    """One measured scalar, usually associated with an evaluated frame."""

    metric: ValidationMetric
    value: float | None
    sample_index: int | None = None
    frame: int | None = None
    units: str | None = None


@dataclass(frozen=True)
class MeasurementAggregate:
    """Finite range and coverage statistics for one validation metric."""

    metric: ValidationMetric
    minimum: float | None
    maximum: float | None
    sample_count: int
    finite_count: int
    missing_count: int
    infinite_count: int


@dataclass(frozen=True)
class ValidationFailure:
    """One explicit failure produced by a validation check."""

    code: FailureCode
    message: str
    sample_index: int | None = None
    frame: int | None = None
    observed: float | None = None
    threshold: float | None = None
    axis: int | None = None
    objects: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValidationResult:
    """Immutable failures plus measurements suitable for a JSON report."""

    failures: tuple[ValidationFailure, ...] = ()
    measurements: tuple[ValidationMeasurement, ...] = ()
    aggregates: tuple[MeasurementAggregate, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "failures", tuple(self.failures))
        object.__setattr__(self, "measurements", tuple(self.measurements))
        object.__setattr__(self, "aggregates", tuple(self.aggregates))
        if self.measurements and not self.aggregates:
            object.__setattr__(
                self,
                "aggregates",
                _aggregate_measurements(self.measurements),
            )

    @property
    def valid(self) -> bool:
        return not self.failures

    def __bool__(self) -> bool:
        return self.valid

    @classmethod
    def combine(cls, *results: ValidationResult) -> ValidationResult:
        return cls(
            tuple(failure for result in results for failure in result.failures),
            tuple(
                measurement for result in results for measurement in result.measurements
            ),
        )

    def aggregate(self, metric: ValidationMetric) -> MeasurementAggregate | None:
        """Return the aggregate for ``metric`` if that metric was measured."""

        return next(
            (aggregate for aggregate in self.aggregates if aggregate.metric is metric),
            None,
        )

    def to_report(self) -> dict[str, Any]:
        """Return a JSON-safe report without non-standard NaN/Infinity values."""

        return {
            "valid": self.valid,
            "failures": [
                {
                    **asdict(failure),
                    "code": failure.code.value,
                }
                for failure in self.failures
            ],
            "measurements": [
                {
                    "metric": measurement.metric.value,
                    "value": _json_number(measurement.value),
                    "value_state": _number_state(measurement.value),
                    "sample_index": measurement.sample_index,
                    "frame": measurement.frame,
                    "units": measurement.units,
                }
                for measurement in self.measurements
            ],
            "aggregates": [
                {
                    **asdict(aggregate),
                    "metric": aggregate.metric.value,
                }
                for aggregate in self.aggregates
            ],
        }


def _number_state(value: float | None) -> str:
    if value is None or np.isnan(value):
        return "missing"
    if np.isposinf(value):
        return "positive_infinity"
    if np.isneginf(value):
        return "negative_infinity"
    return "finite"


def _json_number(value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def _aggregate_measurements(
    measurements: Sequence[ValidationMeasurement],
) -> tuple[MeasurementAggregate, ...]:
    by_metric: dict[ValidationMetric, list[float | None]] = {}
    for measurement in measurements:
        by_metric.setdefault(measurement.metric, []).append(measurement.value)

    aggregates = []
    for metric in sorted(by_metric, key=lambda item: item.value):
        values = by_metric[metric]
        finite = np.asarray(
            [value for value in values if value is not None and np.isfinite(value)],
            dtype=np.float64,
        )
        aggregates.append(
            MeasurementAggregate(
                metric=metric,
                minimum=float(np.min(finite)) if len(finite) else None,
                maximum=float(np.max(finite)) if len(finite) else None,
                sample_count=len(values),
                finite_count=len(finite),
                missing_count=int(
                    sum(value is None or np.isnan(value) for value in values)
                ),
                infinite_count=int(
                    sum(value is not None and np.isinf(value) for value in values)
                ),
            )
        )
    return tuple(aggregates)


def _measurements(
    metric: ValidationMetric,
    values: Sequence[float | None] | NDArray[np.float64],
    frames: Sequence[int | None],
    *,
    units: str,
    start_index: int = 0,
) -> tuple[ValidationMeasurement, ...]:
    return tuple(
        ValidationMeasurement(
            metric=metric,
            value=None if value is None or np.isnan(value) else float(value),
            sample_index=index,
            frame=frame,
            units=units,
        )
        for index, (value, frame) in enumerate(
            zip(values, frames, strict=True),
            start=start_index,
        )
    )


def _nonnegative_threshold(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def _sample_values(values: ArrayLike, name: str) -> NDArray[np.float64]:
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional sequence")
    return samples


def _support_required_mask(
    support_required: Iterable[bool] | None,
    sample_count: int,
) -> NDArray[np.bool_]:
    if support_required is None:
        return np.ones(sample_count, dtype=np.bool_)

    try:
        raw_values = tuple(support_required)
    except TypeError as error:
        raise ValueError(
            "support_required must be a one-dimensional boolean mask"
        ) from error
    mask = np.asarray(raw_values)
    if mask.shape != (sample_count,):
        raise ValueError(
            f"support_required has shape {mask.shape}; expected ({sample_count},)"
        )
    if not np.issubdtype(mask.dtype, np.bool_):
        raise ValueError("support_required must contain only boolean values")
    return mask.astype(np.bool_, copy=False)


def _frame_labels(
    frames: Iterable[int] | None, sample_count: int
) -> tuple[int | None, ...]:
    if frames is None:
        return (None,) * sample_count

    raw_frames = tuple(frames)
    if len(raw_frames) != sample_count:
        raise ValueError(
            f"frames has {len(raw_frames)} entries; expected {sample_count}"
        )

    result = []
    for frame in raw_frames:
        if isinstance(frame, (bool, np.bool_)):
            raise ValueError("frames must contain integer frame numbers")
        integer = int(frame)
        if integer != frame:
            raise ValueError("frames must contain integer frame numbers")
        result.append(integer)
    return tuple(result)


def _where(index: int, frame: int | None) -> str:
    if frame is None:
        return f"sample {index}"
    return f"sample {index} (frame {frame})"


def check_route_bounds(
    route_points: ArrayLike,
    bounds: ArrayLike,
    *,
    tolerance: float = 0.0,
    frames: Iterable[int] | None = None,
) -> ValidationResult:
    """Check that every 3D route point lies inside an inclusive AABB.

    ``bounds`` must contain the lower and upper corners with shape ``(2, 3)``.
    One failure is returned per out-of-bounds sample, reporting the axis with
    the largest violation.
    """

    tolerance = _nonnegative_threshold(tolerance, "tolerance")
    points = np.asarray(route_points, dtype=np.float64)
    limits = np.asarray(bounds, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("route_points must have shape (n, 3)")
    if limits.shape != (2, 3):
        raise ValueError("bounds must have shape (2, 3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("route_points must contain only finite values")
    if not np.all(np.isfinite(limits)):
        raise ValueError("bounds must contain only finite values")
    if np.any(limits[0] > limits[1]):
        raise ValueError(
            "each lower bound must be less than or equal to its upper bound"
        )

    frame_labels = _frame_labels(frames, len(points))
    failures = []
    measured_violations = []
    for index, (point, frame) in enumerate(zip(points, frame_labels)):
        violations = np.maximum(limits[0] - point, point - limits[1])
        axis = int(np.argmax(violations))
        distance = float(violations[axis])
        measured_violations.append(max(0.0, distance))
        if distance <= tolerance:
            continue
        failures.append(
            ValidationFailure(
                code=FailureCode.ROUTE_OUT_OF_BOUNDS,
                message=(
                    f"{_where(index, frame)} is {distance:.6g} outside the route "
                    f"bounds on axis {axis}"
                ),
                sample_index=index,
                frame=frame,
                observed=distance,
                threshold=tolerance,
                axis=axis,
            )
        )
    return ValidationResult(
        tuple(failures),
        _measurements(
            ValidationMetric.ROUTE_BOUNDS_VIOLATION,
            measured_violations,
            frame_labels,
            units="meters",
        ),
    )


def check_floor_support(
    floor_clearances: ArrayLike,
    max_clearance: float,
    *,
    max_penetration: float = 0.0,
    frames: Iterable[int] | None = None,
    support_required: Iterable[bool] | None = None,
) -> ValidationResult:
    """Check actor-bottom clearance above the supporting surface.

    ``NaN`` and infinite clearances represent a missing floor hit and are
    returned as explicit support failures when support is required. Set
    ``support_required`` false for audited airborne frames; those frames may
    have no floor hit or exceed ``max_clearance``. Negative finite values still
    measure penetration below the sampled support surface and are checked on
    every frame, including airborne frames.
    """

    max_clearance = _nonnegative_threshold(max_clearance, "max_clearance")
    max_penetration = _nonnegative_threshold(max_penetration, "max_penetration")
    clearances = _sample_values(floor_clearances, "floor_clearances")
    frame_labels = _frame_labels(frames, len(clearances))
    required_mask = _support_required_mask(support_required, len(clearances))
    failures = []
    for index, (clearance, frame, required) in enumerate(
        zip(clearances, frame_labels, required_mask)
    ):
        penetrates = np.isneginf(clearance) or (
            np.isfinite(clearance) and clearance < -max_penetration
        )
        if not penetrates and (
            not required or (np.isfinite(clearance) and clearance <= max_clearance)
        ):
            continue
        observed = float(clearance) if np.isfinite(clearance) else None
        detail = (
            "has no supporting floor hit"
            if observed is None
            else f"has signed floor clearance {observed:.6g}"
        )
        failures.append(
            ValidationFailure(
                code=FailureCode.FLOOR_NOT_SUPPORTED,
                message=(
                    f"{_where(index, frame)} {detail}; valid interval is "
                    f"[-{max_penetration:.6g}, {max_clearance:.6g}]"
                ),
                sample_index=index,
                frame=frame,
                observed=observed,
                threshold=max_clearance,
            )
        )
    return ValidationResult(
        tuple(failures),
        _measurements(
            ValidationMetric.SUPPORT_CLEARANCE,
            clearances,
            frame_labels,
            units="meters",
        ),
    )


def check_headroom(
    headroom_clearances: ArrayLike,
    min_clearance: float,
    *,
    frames: Iterable[int] | None = None,
) -> ValidationResult:
    """Check free vertical clearance above the actor.

    Positive infinity denotes open space and passes. ``NaN`` or negative
    infinity denotes an unknown clearance and fails explicitly.
    """

    min_clearance = _nonnegative_threshold(min_clearance, "min_clearance")
    clearances = _sample_values(headroom_clearances, "headroom_clearances")
    frame_labels = _frame_labels(frames, len(clearances))
    failures = []
    for index, (clearance, frame) in enumerate(zip(clearances, frame_labels)):
        known = not np.isnan(clearance) and not np.isneginf(clearance)
        if known and clearance >= min_clearance:
            continue
        observed = float(clearance) if np.isfinite(clearance) else None
        detail = (
            "has unknown headroom"
            if observed is None
            else f"has headroom {observed:.6g}"
        )
        failures.append(
            ValidationFailure(
                code=FailureCode.INSUFFICIENT_HEADROOM,
                message=(
                    f"{_where(index, frame)} {detail}; minimum is {min_clearance:.6g}"
                ),
                sample_index=index,
                frame=frame,
                observed=observed,
                threshold=min_clearance,
            )
        )
    return ValidationResult(
        tuple(failures),
        _measurements(
            ValidationMetric.HEADROOM_CLEARANCE,
            clearances,
            frame_labels,
            units="meters",
        ),
    )


def check_penetration_thresholds(
    penetration_depths: ArrayLike,
    max_depth: float,
    *,
    frames: Iterable[int] | None = None,
) -> ValidationResult:
    """Check nonnegative collision penetration depths against a threshold."""

    max_depth = _nonnegative_threshold(max_depth, "max_depth")
    depths = _sample_values(penetration_depths, "penetration_depths")
    if np.any(depths < 0.0):
        raise ValueError("penetration_depths must be nonnegative")
    frame_labels = _frame_labels(frames, len(depths))
    failures = []
    for index, (depth, frame) in enumerate(zip(depths, frame_labels)):
        if np.isfinite(depth) and depth <= max_depth:
            continue
        observed = float(depth) if not np.isnan(depth) else None
        detail = (
            "has unknown penetration depth"
            if observed is None
            else f"has penetration depth {observed:.6g}"
        )
        failures.append(
            ValidationFailure(
                code=FailureCode.PENETRATION_EXCEEDS_THRESHOLD,
                message=(
                    f"{_where(index, frame)} {detail}; maximum is {max_depth:.6g}"
                ),
                sample_index=index,
                frame=frame,
                observed=observed,
                threshold=max_depth,
            )
        )
    return ValidationResult(
        tuple(failures),
        _measurements(
            ValidationMetric.PENETRATION_DEPTH,
            depths,
            frame_labels,
            units="meters",
        ),
    )


def check_unsupported_drops(
    surface_heights: ArrayLike,
    max_drop: float,
    *,
    frames: Iterable[int] | None = None,
) -> ValidationResult:
    """Check downward height changes between consecutive route samples.

    ``surface_heights`` may be a one-dimensional sequence or ``(n, 3)`` route
    points, in which case their Z coordinates are used. Missing heights make
    the destination sample an explicit unsupported-drop failure.
    """

    max_drop = _nonnegative_threshold(max_drop, "max_drop")
    heights = np.asarray(surface_heights, dtype=np.float64)
    if heights.ndim == 2 and heights.shape[1] == 3:
        heights = heights[:, 2]
    if heights.ndim != 1:
        raise ValueError("surface_heights must have shape (n,) or (n, 3)")
    frame_labels = _frame_labels(frames, len(heights))
    failures = []
    measured_drops = np.zeros(len(heights), dtype=np.float64)
    for index in range(1, len(heights)):
        previous = heights[index - 1]
        current = heights[index]
        frame = frame_labels[index]
        if not np.isfinite(previous) or not np.isfinite(current):
            measured_drops[index] = np.nan
            failures.append(
                ValidationFailure(
                    code=FailureCode.UNSUPPORTED_DROP,
                    message=f"{_where(index, frame)} has no finite support height",
                    sample_index=index,
                    frame=frame,
                    observed=None,
                    threshold=max_drop,
                )
            )
            continue
        drop = float(previous - current)
        measured_drops[index] = max(0.0, drop)
        if drop <= max_drop:
            continue
        failures.append(
            ValidationFailure(
                code=FailureCode.UNSUPPORTED_DROP,
                message=(
                    f"{_where(index, frame)} drops {drop:.6g}; maximum is "
                    f"{max_drop:.6g}"
                ),
                sample_index=index,
                frame=frame,
                observed=drop,
                threshold=max_drop,
            )
        )
    return ValidationResult(
        tuple(failures),
        _measurements(
            ValidationMetric.UNSUPPORTED_DROP,
            measured_drops,
            frame_labels,
            units="meters",
        ),
    )


def check_transition_discontinuities(
    position_discontinuities: ArrayLike,
    heading_discontinuities: ArrayLike,
    velocity_discontinuities: ArrayLike,
    *,
    max_position: float,
    max_heading_radians: float,
    max_velocity: float,
    frames: Iterable[int] | None = None,
) -> ValidationResult:
    """Validate measured root discontinuities at clip transition frames.

    Position and velocity values are nonnegative magnitudes in metres and
    metres per second. Heading values may be signed and are wrapped to the
    shortest angular distance in ``[0, pi]`` before validation.
    """

    max_position = _nonnegative_threshold(max_position, "max_position")
    max_heading_radians = _nonnegative_threshold(
        max_heading_radians,
        "max_heading_radians",
    )
    max_velocity = _nonnegative_threshold(max_velocity, "max_velocity")
    positions = _sample_values(
        position_discontinuities,
        "position_discontinuities",
    )
    headings = _sample_values(
        heading_discontinuities,
        "heading_discontinuities",
    )
    velocities = _sample_values(
        velocity_discontinuities,
        "velocity_discontinuities",
    )
    if len(headings) != len(positions) or len(velocities) != len(positions):
        raise ValueError("transition discontinuity arrays must have equal lengths")
    if np.any(~np.isfinite(positions)) or np.any(positions < 0.0):
        raise ValueError(
            "position_discontinuities must contain finite nonnegative values"
        )
    if np.any(~np.isfinite(headings)):
        raise ValueError("heading_discontinuities must contain finite values")
    if np.any(~np.isfinite(velocities)) or np.any(velocities < 0.0):
        raise ValueError(
            "velocity_discontinuities must contain finite nonnegative values"
        )

    heading_magnitudes = np.abs(np.arctan2(np.sin(headings), np.cos(headings)))
    frame_labels = _frame_labels(frames, len(positions))
    failures = []
    checks = (
        (
            positions,
            max_position,
            FailureCode.TRANSITION_POSITION_DISCONTINUITY,
            "position jump",
            "meters",
        ),
        (
            heading_magnitudes,
            max_heading_radians,
            FailureCode.TRANSITION_HEADING_DISCONTINUITY,
            "heading jump",
            "radians",
        ),
        (
            velocities,
            max_velocity,
            FailureCode.TRANSITION_VELOCITY_DISCONTINUITY,
            "velocity jump",
            "meters_per_second",
        ),
    )
    for values, threshold, code, label, units in checks:
        for index, (value, frame) in enumerate(zip(values, frame_labels)):
            if value <= threshold:
                continue
            failures.append(
                ValidationFailure(
                    code=code,
                    message=(
                        f"{_where(index, frame)} has transition {label} "
                        f"{value:.6g} {units}; maximum is {threshold:.6g}"
                    ),
                    sample_index=index,
                    frame=frame,
                    observed=float(value),
                    threshold=threshold,
                )
            )

    measurements = (
        *_measurements(
            ValidationMetric.TRANSITION_POSITION_DISCONTINUITY,
            positions,
            frame_labels,
            units="meters",
        ),
        *_measurements(
            ValidationMetric.TRANSITION_HEADING_DISCONTINUITY,
            heading_magnitudes,
            frame_labels,
            units="radians",
        ),
        *_measurements(
            ValidationMetric.TRANSITION_VELOCITY_DISCONTINUITY,
            velocities,
            frame_labels,
            units="meters_per_second",
        ),
    )
    return ValidationResult(tuple(failures), measurements)


def _trajectory_positions(values: ArrayLike, name: str) -> NDArray[np.float64]:
    positions = np.asarray(values, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] not in (2, 3):
        raise ValueError(f"{name} must have shape (n, 2) or (n, 3)")
    if len(positions) < 2:
        raise ValueError(f"{name} must contain at least two samples")
    if np.any(~np.isfinite(positions)):
        raise ValueError(f"{name} must contain only finite values")
    return positions


def check_locomotion_consistency(
    source_positions: ArrayLike,
    output_positions: ArrayLike,
    *,
    fps: float,
    max_distance_relative_error: float,
    max_speed_relative_error: float,
    speed_epsilon: float = 1e-6,
    frames: Iterable[int] | None = None,
    locomotion_steps: Iterable[bool] | None = None,
) -> ValidationResult:
    """Compare horizontal root travel and per-frame speed after route warping.

    The trajectories must be frame-aligned. Distances use XY motion only so
    grounding and preserved jump height do not distort locomotion speed.
    """

    source = _trajectory_positions(source_positions, "source_positions")
    output = _trajectory_positions(output_positions, "output_positions")
    if output.shape != source.shape:
        raise ValueError(
            f"output_positions has shape {output.shape}; expected {source.shape}"
        )
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be a finite positive number")
    max_distance_relative_error = _nonnegative_threshold(
        max_distance_relative_error,
        "max_distance_relative_error",
    )
    max_speed_relative_error = _nonnegative_threshold(
        max_speed_relative_error,
        "max_speed_relative_error",
    )
    speed_epsilon = float(speed_epsilon)
    if not np.isfinite(speed_epsilon) or speed_epsilon <= 0.0:
        raise ValueError("speed_epsilon must be a finite positive number")

    frame_labels = _frame_labels(frames, len(source))
    source_steps = np.linalg.norm(np.diff(source[:, :2], axis=0), axis=1)
    output_steps = np.linalg.norm(np.diff(output[:, :2], axis=0), axis=1)
    if locomotion_steps is None:
        step_mask = np.ones(len(source_steps), dtype=np.bool_)
    else:
        raw_step_mask = np.asarray(tuple(locomotion_steps))
        if raw_step_mask.shape != source_steps.shape:
            raise ValueError(
                "locomotion_steps must contain one boolean for every trajectory interval"
            )
        if not np.issubdtype(raw_step_mask.dtype, np.bool_):
            raise ValueError("locomotion_steps must contain only boolean values")
        step_mask = raw_step_mask.astype(np.bool_, copy=False)
    if not np.any(step_mask):
        raise ValueError(
            "locomotion_steps must select at least one trajectory interval"
        )
    source_speeds = source_steps * fps
    output_speeds = output_steps * fps
    speed_denominators = np.maximum(source_speeds, speed_epsilon)
    speed_errors = np.abs(output_speeds - source_speeds) / speed_denominators
    source_distance = float(np.sum(source_steps[step_mask]))
    output_distance = float(np.sum(output_steps[step_mask]))
    distance_error = abs(output_distance - source_distance) / max(
        source_distance,
        speed_epsilon / fps,
    )

    failures = []
    if distance_error > max_distance_relative_error:
        failures.append(
            ValidationFailure(
                code=FailureCode.LOCOMOTION_DISTANCE_MISMATCH,
                message=(
                    f"output horizontal distance {output_distance:.6g} m differs "
                    f"from source distance {source_distance:.6g} m by "
                    f"{distance_error:.6g}; maximum relative error is "
                    f"{max_distance_relative_error:.6g}"
                ),
                observed=distance_error,
                threshold=max_distance_relative_error,
            )
        )
    for step_index, (error, frame) in enumerate(
        zip(speed_errors, frame_labels[1:]),
        start=1,
    ):
        if not step_mask[step_index - 1]:
            continue
        if error <= max_speed_relative_error:
            continue
        failures.append(
            ValidationFailure(
                code=FailureCode.LOCOMOTION_SPEED_MISMATCH,
                message=(
                    f"{_where(step_index, frame)} has source/output speed "
                    f"{source_speeds[step_index - 1]:.6g}/"
                    f"{output_speeds[step_index - 1]:.6g} m/s; relative error "
                    f"{error:.6g} exceeds {max_speed_relative_error:.6g}"
                ),
                sample_index=step_index,
                frame=frame,
                observed=float(error),
                threshold=max_speed_relative_error,
            )
        )

    step_frames = frame_labels[1:]
    measurements = (
        *_measurements(
            ValidationMetric.LOCOMOTION_SOURCE_STEP_DISTANCE,
            source_steps,
            step_frames,
            units="meters",
            start_index=1,
        ),
        *_measurements(
            ValidationMetric.LOCOMOTION_OUTPUT_STEP_DISTANCE,
            output_steps,
            step_frames,
            units="meters",
            start_index=1,
        ),
        *_measurements(
            ValidationMetric.LOCOMOTION_SOURCE_SPEED,
            source_speeds,
            step_frames,
            units="meters_per_second",
            start_index=1,
        ),
        *_measurements(
            ValidationMetric.LOCOMOTION_OUTPUT_SPEED,
            output_speeds,
            step_frames,
            units="meters_per_second",
            start_index=1,
        ),
        *_measurements(
            ValidationMetric.LOCOMOTION_SPEED_RELATIVE_ERROR,
            speed_errors,
            step_frames,
            units="ratio",
            start_index=1,
        ),
        ValidationMeasurement(
            metric=ValidationMetric.LOCOMOTION_SOURCE_DISTANCE,
            value=source_distance,
            units="meters",
        ),
        ValidationMeasurement(
            metric=ValidationMetric.LOCOMOTION_OUTPUT_DISTANCE,
            value=output_distance,
            units="meters",
        ),
        ValidationMeasurement(
            metric=ValidationMetric.LOCOMOTION_DISTANCE_RELATIVE_ERROR,
            value=distance_error,
            units="ratio",
        ),
    )
    return ValidationResult(tuple(failures), measurements)
