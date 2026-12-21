"""Actor-aware position-control sampling for indoor camera seeds."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import product
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from .actor_focus import ActorFocusConfig, actor_choice_weights

__all__ = [
    "JointSeedDomain",
    "SparseReachability",
    "build_sparse_reachability",
    "grid_line_of_sight",
    "select_joint_actor_aware_spline_controls",
    "select_actor_aware_spline_controls",
]


@dataclass(frozen=True)
class SparseReachability:
    """CSR adjacency for one camera-control interval."""

    indptr: np.ndarray
    indices: np.ndarray

    def neighbours(self, candidate: int) -> np.ndarray:
        return self.indices[self.indptr[candidate] : self.indptr[candidate + 1]]

    @property
    def edge_count(self) -> int:
        return int(len(self.indices))


@dataclass(frozen=True)
class JointSeedDomain:
    """Geometry shared by every independently sampled camera seed."""

    candidate_positions: np.ndarray
    actor_targets: np.ndarray
    candidate_sdf_clearance_metres: np.ndarray
    actor_distance_metres: np.ndarray
    candidate_blocked: np.ndarray
    knot_frames: np.ndarray
    step_bands_metres: np.ndarray
    reachability: tuple[SparseReachability, ...]


def build_sparse_reachability(
    candidate_positions: np.ndarray,
    eligible_by_knot: np.ndarray,
    step_bands_metres: np.ndarray,
    *,
    transition_is_free: Callable[[np.ndarray, np.ndarray], bool],
) -> tuple[tuple[SparseReachability, ...], int]:
    """Build collision-free candidate adjacency once for every knot interval."""

    candidates = np.asarray(candidate_positions, dtype=np.float64)
    eligible = np.asarray(eligible_by_knot, dtype=bool)
    step_bands = np.asarray(step_bands_metres, dtype=np.float64)
    candidate_count = len(candidates)
    graphs = []
    visibility_cache: dict[tuple[int, int], bool] = {}
    visibility_check_count = 0

    for knot, (step_low, step_high) in enumerate(step_bands):
        source_indices = np.flatnonzero(eligible[knot])
        destination_indices = np.flatnonzero(eligible[knot + 1])
        rows: list[list[int]] = [[] for _ in range(candidate_count)]
        if len(source_indices) and len(destination_indices):
            destination_tree = cKDTree(candidates[destination_indices])
            local_neighbours = destination_tree.query_ball_point(
                candidates[source_indices],
                step_high,
            )
            for source, local in zip(
                source_indices,
                local_neighbours,
                strict=True,
            ):
                destinations = destination_indices[np.asarray(local, dtype=np.int64)]
                if len(destinations):
                    distance = np.linalg.norm(
                        candidates[destinations] - candidates[source],
                        axis=1,
                    )
                    destinations = destinations[distance >= step_low]
                for destination in destinations:
                    pair = tuple(sorted((int(source), int(destination))))
                    if pair not in visibility_cache:
                        visibility_cache[pair] = transition_is_free(
                            candidates[source],
                            candidates[destination],
                        )
                        visibility_check_count += 1
                    if visibility_cache[pair]:
                        rows[source].append(int(destination))

        indptr = np.zeros(candidate_count + 1, dtype=np.int64)
        indptr[1:] = np.cumsum([len(row) for row in rows])
        indices = (
            np.concatenate(
                [np.asarray(sorted(row), dtype=np.int32) for row in rows if row]
            )
            if indptr[-1]
            else np.empty(0, dtype=np.int32)
        )
        graphs.append(SparseReachability(indptr=indptr, indices=indices))

    return tuple(graphs), visibility_check_count


def grid_line_of_sight(
    free: np.ndarray,
    start_xy: Sequence[float],
    end_xy: Sequence[float],
    *,
    origin: Sequence[float],
    cell_size: float,
    samples_per_cell: float = 4.0,
) -> bool:
    """Return whether a densely sampled 2-D segment stays in free grid cells."""

    mask = np.asarray(free, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("free navigation mask must be two-dimensional")
    start = np.asarray(start_xy, dtype=np.float64)
    end = np.asarray(end_xy, dtype=np.float64)
    grid_origin = np.asarray(origin, dtype=np.float64)
    sample_count = max(
        2,
        int(
            np.ceil(
                np.linalg.norm(end - start)
                / cell_size
                * samples_per_cell
            )
        )
        + 1,
    )
    points = start + np.linspace(0.0, 1.0, sample_count)[:, None] * (end - start)
    cols = np.floor((points[:, 0] - grid_origin[0]) / cell_size).astype(int)
    rows = np.floor((points[:, 1] - grid_origin[1]) / cell_size).astype(int)
    inside = (
        (rows >= 0)
        & (rows < mask.shape[0])
        & (cols >= 0)
        & (cols < mask.shape[1])
    )
    return bool(np.all(inside) and np.all(mask[rows, cols]))


def _view_arrays(
    candidate_positions: np.ndarray,
    actor_targets: np.ndarray,
    clearance: np.ndarray,
    blocked: np.ndarray,
    view_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidates = np.asarray(candidate_positions, dtype=np.float64)
    targets = np.asarray(actor_targets, dtype=np.float64)
    clear = np.asarray(clearance, dtype=np.float64)
    occluded = np.asarray(blocked, dtype=bool)
    if candidates.ndim == 3:
        candidates = np.broadcast_to(candidates[None], (view_count, *candidates.shape))
        clear = np.broadcast_to(clear[None], (view_count, *clear.shape))
        occluded = np.broadcast_to(occluded[None], (view_count, *occluded.shape))
    if targets.ndim == 2:
        targets = np.broadcast_to(targets[None], (view_count, *targets.shape))
    if candidates.ndim != 4 or candidates.shape[0] != view_count:
        raise ValueError(
            "candidate_positions must have shape (knots, candidates, 3) "
            "or (views, knots, candidates, 3)"
        )
    if targets.shape != candidates.shape[:2] + (3,):
        raise ValueError(
            "actor_targets must match the candidate view and knot dimensions"
        )
    if clear.shape != candidates.shape[:3] or occluded.shape != candidates.shape[:3]:
        raise ValueError("candidate clearance and blocked masks must match candidates")
    return candidates, targets, clear, occluded


def _joint_choice(
    candidates: np.ndarray,
    targets: np.ndarray,
    shortlists: list[np.ndarray],
    unary_scores: list[dict[int, tuple[float, float, float]]],
    target_angle: float,
) -> tuple[tuple[int, ...], float]:
    choices = np.asarray(list(product(*(items.tolist() for items in shortlists))))
    combination_count, view_count = choices.shape
    minimum_angles = np.full(combination_count, np.pi, dtype=np.float64)
    directions = []
    for view in range(view_count):
        values = candidates[view, choices[:, view]] - targets[view]
        directions.append(values / np.linalg.norm(values, axis=1, keepdims=True))
    for left in range(view_count):
        for right in range(left + 1, view_count):
            dot = np.einsum("nc,nc->n", directions[left], directions[right])
            minimum_angles = np.minimum(
                minimum_angles,
                np.arccos(np.clip(dot, -1.0, 1.0)),
            )

    unary = np.zeros((combination_count, 3), dtype=np.float64)
    candidate_count = candidates.shape[1]
    for view in range(view_count):
        lookup = np.full((candidate_count, 3), np.inf, dtype=np.float64)
        for index, score in unary_scores[view].items():
            lookup[index] = score
        unary += lookup[choices[:, view]]

    reached = np.flatnonzero(minimum_angles >= target_angle)
    pool = reached if len(reached) else np.arange(combination_count)
    stable_keys = tuple(choices[pool, view] for view in reversed(range(view_count)))
    if len(reached):
        order = np.lexsort(
            (
                *stable_keys,
                -minimum_angles[pool],
                unary[pool, 2],
                unary[pool, 1],
                unary[pool, 0],
            )
        )
    else:
        order = np.lexsort((*stable_keys, -minimum_angles[pool]))
    selected = int(pool[order[0]])
    return tuple(int(value) for value in choices[selected]), float(
        minimum_angles[selected]
    )


def _future_viability(
    candidates: np.ndarray,
    eligible: np.ndarray,
    step_bands: np.ndarray,
    transition_is_free: Callable[[int, int, np.ndarray, np.ndarray], bool]
    | None,
) -> np.ndarray:
    """Mark candidates that can reach a valid control at every later knot."""

    viable = eligible.copy()
    view_count, knot_count = eligible.shape[:2]
    for view in range(view_count):
        for knot in reversed(range(knot_count - 1)):
            next_indices = np.flatnonzero(viable[view, knot + 1])
            current_indices = np.flatnonzero(eligible[view, knot])
            viable[view, knot] = False
            if not len(next_indices):
                continue
            next_points = candidates[view, knot + 1, next_indices]
            tree = cKDTree(next_points)
            step_low, step_high = step_bands[knot]
            neighbours = tree.query_ball_point(
                candidates[view, knot, current_indices],
                step_high,
            )
            for current_index, local_neighbours in zip(
                current_indices, neighbours, strict=True
            ):
                if not local_neighbours:
                    continue
                future_indices = next_indices[np.asarray(local_neighbours)]
                future_points = candidates[view, knot + 1, future_indices]
                distances = np.linalg.norm(
                    future_points - candidates[view, knot, current_index],
                    axis=1,
                )
                future_indices = future_indices[distances >= step_low]
                if transition_is_free is None:
                    viable[view, knot, current_index] = bool(len(future_indices))
                else:
                    viable[view, knot, current_index] = any(
                        transition_is_free(
                            view,
                            knot + 1,
                            candidates[view, knot, current_index],
                            candidates[view, knot + 1, future_index],
                        )
                        for future_index in future_indices
                    )
    return viable


def select_actor_aware_spline_controls(
    *,
    candidate_positions: np.ndarray,
    actor_targets: np.ndarray,
    candidate_sdf_clearance_metres: np.ndarray,
    candidate_blocked: np.ndarray,
    view_count: int,
    preferred_step_metres: tuple[float, float] | np.ndarray,
    minimum_sdf_clearance_metres: float,
    seed: int,
    target_pairwise_angle_degrees: float = 45.0,
    candidate_actor_distance_metres: tuple[float, float] | None = None,
    bearing_bin_count: int = 16,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    transition_is_free: Callable[[int, int, np.ndarray, np.ndarray], bool]
    | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Choose safe, connected and angularly diverse controls for all views."""

    candidates, targets, clearance, blocked = _view_arrays(
        candidate_positions,
        actor_targets,
        candidate_sdf_clearance_metres,
        candidate_blocked,
        view_count,
    )
    _, knot_count, candidate_count, _ = candidates.shape
    step_bands = np.asarray(preferred_step_metres, dtype=np.float64)
    if step_bands.shape == (2,):
        step_bands = np.broadcast_to(step_bands, (max(1, knot_count - 1), 2))
    if step_bands.shape != (max(1, knot_count - 1), 2):
        raise ValueError(
            "preferred_step_metres must provide one [low, high] band per knot interval"
        )
    target_angle = np.deg2rad(target_pairwise_angle_degrees)
    controls = np.empty((view_count, knot_count, 3), dtype=np.float64)
    selected = np.empty((view_count, knot_count), dtype=np.int32)
    selected_clearance = np.empty((view_count, knot_count), dtype=np.float64)
    selected_distance = np.empty((view_count, knot_count), dtype=np.float64)
    eligible_counts = np.empty((view_count, knot_count), dtype=np.int32)
    base_eligible_counts = np.empty((view_count, knot_count), dtype=np.int32)
    minimum_angles = np.empty(knot_count, dtype=np.float64)

    base_eligible = (clearance >= minimum_sdf_clearance_metres) & ~blocked
    if candidate_actor_distance_metres is not None:
        radius_low, radius_high = candidate_actor_distance_metres
        actor_distance = np.linalg.norm(candidates - targets[:, :, None], axis=-1)
        base_eligible &= (actor_distance >= radius_low) & (
            actor_distance <= radius_high
        )
    future_viable = _future_viability(
        candidates,
        base_eligible,
        step_bands,
        transition_is_free,
    )

    for knot in range(knot_count):
        shortlists: list[np.ndarray] = []
        unary_scores: list[dict[int, tuple[float, float, float]]] = []
        for view in range(view_count):
            step_low, step_high = step_bands[max(0, knot - 1)]
            points = candidates[view, knot]
            actor_distance = np.linalg.norm(points - targets[view, knot], axis=1)
            eligible = base_eligible[view, knot] & future_viable[view, knot]
            base_eligible_counts[view, knot] = int(
                np.count_nonzero(base_eligible[view, knot])
            )
            steps = np.zeros(candidate_count, dtype=np.float64)
            if knot:
                steps = np.linalg.norm(points - controls[view, knot - 1], axis=1)
                eligible &= (steps >= step_low) & (steps <= step_high)
                if transition_is_free is not None:
                    for index in np.flatnonzero(eligible):
                        eligible[index] = transition_is_free(
                            view,
                            knot,
                            controls[view, knot - 1],
                            points[index],
                        )
            eligible_indices = np.flatnonzero(eligible)
            eligible_counts[view, knot] = len(eligible_indices)
            if not len(eligible_indices):
                raise ValueError(
                    f"no eligible camera seed cells for view {view}, knot {knot}"
                )

            bearings = np.arctan2(
                points[:, 1] - targets[view, knot, 1],
                points[:, 0] - targets[view, knot, 0],
            )
            bins = (
                np.floor(
                    (bearings + np.pi)
                    / (2 * np.pi)
                    * bearing_bin_count
                ).astype(int)
                % bearing_bin_count
            )
            radius_mid = (
                sum(candidate_actor_distance_metres) * 0.5
                if candidate_actor_distance_metres is not None
                else float(np.median(actor_distance[eligible_indices]))
            )
            preferred_step = (step_low + step_high) * 0.5
            scores = {
                int(index): (
                    abs(float(actor_distance[index]) - radius_mid),
                    0.0 if not knot else abs(float(steps[index]) - preferred_step),
                    -float(clearance[view, knot, index]),
                )
                for index in eligible_indices
            }
            best_by_bin: dict[int, int] = {}
            for index in eligible_indices:
                key = int(bins[index])
                current = best_by_bin.get(key)
                if current is None or scores[int(index)] < scores[current]:
                    best_by_bin[key] = int(index)
            shortlists.append(np.asarray(list(best_by_bin.values()), dtype=np.int32))
            unary_scores.append(scores)

        best_choice, best_angle = _joint_choice(
            candidates[:, knot],
            targets[:, knot],
            shortlists,
            unary_scores,
            target_angle,
        )
        minimum_angles[knot] = np.rad2deg(best_angle)
        for view, index in enumerate(best_choice):
            controls[view, knot] = candidates[view, knot, index]
            selected[view, knot] = index
            selected_clearance[view, knot] = clearance[view, knot, index]
            selected_distance[view, knot] = np.linalg.norm(
                controls[view, knot] - targets[view, knot]
            )
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "camera",
                    "phase": "sampling camera seed",
                    "completed": knot + 1,
                    "total": knot_count,
                    "minimum_pairwise_angle_degrees": float(minimum_angles[knot]),
                }
            )

    diagnostics = {
        "strategy": "actor_aware_navigation_grid_spline_controls",
        "seed": int(seed),
        "candidate_count_per_control": [candidate_count] * knot_count,
        "eligible_candidate_count_per_control": np.min(
            base_eligible_counts, axis=0
        ).tolist(),
        "eligible_candidate_count_per_view_control": eligible_counts.tolist(),
        "future_viable_candidate_count_per_view_control": np.count_nonzero(
            future_viable, axis=2
        ).tolist(),
        "selected_candidate_indices": selected.tolist(),
        "selected_sdf_clearance_metres": selected_clearance.tolist(),
        "selected_actor_distance_metres": selected_distance.tolist(),
        "step_metres": np.linalg.norm(np.diff(controls, axis=1), axis=-1).tolist(),
        "minimum_pairwise_angle_degrees": minimum_angles.tolist(),
        "spline_controls": controls.tolist(),
        "actor_targets": (
            targets[0].tolist()
            if np.all(targets == targets[:1])
            else targets.tolist()
        ),
    }
    return controls.astype(np.float32), diagnostics


def _ordered_camera_choices(
    candidates: np.ndarray,
    target: np.ndarray,
    indices: np.ndarray,
    scores: dict[int, tuple[float, float, float]],
    bearing_ranks: dict[int, int],
    prior_directions: list[np.ndarray],
    target_angle: float,
) -> np.ndarray:
    """Rank one view lazily, retaining every eligible candidate."""

    values = candidates[indices] - target
    directions = values / np.linalg.norm(values, axis=1, keepdims=True)
    minimum_angles = np.full(len(indices), np.pi, dtype=np.float64)
    for prior in prior_directions:
        dot = directions @ prior
        minimum_angles = np.minimum(
            minimum_angles,
            np.arccos(np.clip(dot, -1.0, 1.0)),
        )
    unary = np.asarray([scores[int(index)] for index in indices])
    ranks = np.asarray([bearing_ranks[int(index)] for index in indices])
    reached = minimum_angles >= target_angle
    order = np.lexsort(
        (
            indices,
            -minimum_angles,
            unary[:, 2],
            unary[:, 1],
            unary[:, 0],
            ranks,
            ~reached,
        )
    )
    return indices[order]


def select_joint_actor_aware_spline_controls(
    *,
    domain: JointSeedDomain,
    view_count: int,
    minimum_sdf_clearance_metres: float,
    fps: float,
    actor_focus: ActorFocusConfig,
    seed: int,
    target_pairwise_angle_degrees: float = 45.0,
    candidate_actor_distance_metres: tuple[float, float] | None = None,
    bearing_bin_count: int = 16,
    initial_actor_per_view: Sequence[int] | None = None,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Select camera controls and their focused actors in one finite search."""

    candidates = np.asarray(domain.candidate_positions, dtype=np.float64)
    targets = np.asarray(domain.actor_targets, dtype=np.float64)
    clearance = np.asarray(
        domain.candidate_sdf_clearance_metres,
        dtype=np.float64,
    )
    blocked = np.asarray(domain.candidate_blocked, dtype=bool)
    actor_distance = np.asarray(domain.actor_distance_metres, dtype=np.float64)
    actor_count, knot_count = targets.shape[:2]
    candidate_count = len(candidates)
    frames = np.asarray(domain.knot_frames, dtype=np.int32)
    if frames.shape != (knot_count,) or np.any(np.diff(frames) <= 0):
        raise ValueError("knot_frames must be strictly increasing and match knot count")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    if initial_actor_per_view is not None:
        if len(initial_actor_per_view) != view_count:
            raise ValueError("initial_actor_per_view must match view_count")
        if any(not 0 <= actor < actor_count for actor in initial_actor_per_view):
            raise ValueError("initial actor index is out of range")
    step_bands = np.asarray(domain.step_bands_metres, dtype=np.float64)
    if step_bands.shape != (knot_count - 1, 2):
        raise ValueError("preferred_step_metres must provide one band per interval")
    if len(domain.reachability) != knot_count - 1:
        raise ValueError("reachability must provide one graph per interval")

    base_eligible = (
        clearance[None, None] >= minimum_sdf_clearance_metres
    ) & ~blocked
    if candidate_actor_distance_metres is not None:
        radius_low, radius_high = candidate_actor_distance_metres
        base_eligible &= (actor_distance >= radius_low) & (
            actor_distance <= radius_high
        )

    rng = np.random.default_rng(seed)
    target_angle = np.deg2rad(target_pairwise_angle_degrees)
    dwell_frames = max(1, int(round(actor_focus.minimum_dwell_seconds * fps)))
    controls = np.empty((view_count, knot_count, 3), dtype=np.float64)
    selected_indices = np.full((view_count, knot_count), -1, dtype=np.int32)
    focus = np.full((view_count, knot_count), -1, dtype=np.int32)
    selected_clearance = np.empty((view_count, knot_count), dtype=np.float64)
    selected_distance = np.empty((view_count, knot_count), dtype=np.float64)
    eligible_counts = np.zeros(
        (view_count, actor_count, knot_count), dtype=np.int32
    )
    backtrack_count = 0

    def previous_actor(view: int, knot: int) -> int | None:
        current = int(focus[view, knot - 1])
        for earlier in reversed(range(knot - 1)):
            value = int(focus[view, earlier])
            if value != current:
                return value
        return None

    def last_switch_frame(view: int, knot: int) -> int:
        for earlier in reversed(range(1, knot)):
            if focus[view, earlier] != focus[view, earlier - 1]:
                return int(frames[earlier])
        return int(frames[0])

    def search(knot: int) -> bool:
        nonlocal backtrack_count
        if knot == knot_count:
            return True

        per_view_actor_indices: list[list[np.ndarray]] = []
        actor_options: list[np.ndarray] = []
        for view in range(view_count):
            reachable = np.ones(candidate_count, dtype=bool)
            if knot:
                reachable[:] = False
                reachable[
                    domain.reachability[knot - 1].neighbours(
                        int(selected_indices[view, knot - 1])
                    )
                ] = True
            by_actor: list[np.ndarray] = []
            for actor in range(actor_count):
                eligible = base_eligible[actor, knot] & reachable
                if knot:
                    current = int(focus[view, knot - 1])
                    can_switch = (
                        int(frames[knot]) - last_switch_frame(view, knot)
                        >= dwell_frames
                    )
                    if actor != current and not can_switch:
                        eligible[:] = False
                elif initial_actor_per_view is not None:
                    if actor != int(initial_actor_per_view[view]):
                        eligible[:] = False
                indices = np.flatnonzero(eligible)
                eligible_counts[view, actor, knot] = len(indices)
                by_actor.append(indices)
            options = np.asarray(
                [actor for actor, indices in enumerate(by_actor) if len(indices)],
                dtype=np.int32,
            )
            if not len(options):
                return False
            per_view_actor_indices.append(by_actor)
            actor_options.append(options)

        actor_combinations = np.asarray(
            list(product(*(options.tolist() for options in actor_options))),
            dtype=np.int32,
        )
        combination_weights = np.ones(len(actor_combinations), dtype=np.float64)
        for row, combination in enumerate(actor_combinations):
            for view, actor in enumerate(combination):
                others = [
                    int(combination[other])
                    for other in range(view_count)
                    if other != view
                ]
                if not knot:
                    weights = actor_choice_weights(
                        actor_count,
                        current=None,
                        previous=None,
                        held_by_others=others,
                        config=actor_focus,
                    )
                    combination_weights[row] *= weights[actor]
                    continue
                current = int(focus[view, knot - 1])
                can_switch = (
                    int(frames[knot]) - last_switch_frame(view, knot)
                    >= dwell_frames
                )
                alternatives = actor_options[view][actor_options[view] != current]
                eligible_start = max(
                    int(frames[knot - 1]),
                    last_switch_frame(view, knot) + dwell_frames,
                )
                eligible_seconds = max(
                    0.0,
                    (int(frames[knot]) - eligible_start) / fps,
                )
                effective_switch_probability = 1.0 - math.exp(
                    -actor_focus.switch_rate_per_second * eligible_seconds
                )
                if not can_switch or not len(alternatives):
                    effective_switch_probability = 0.0
                elif current not in actor_options[view]:
                    effective_switch_probability = 1.0
                if actor == current:
                    sharing = actor_focus.shared_actor_weight ** others.count(actor)
                    combination_weights[row] *= (
                        1.0 - effective_switch_probability
                    ) * sharing
                else:
                    weights = actor_choice_weights(
                        actor_count,
                        current=current,
                        previous=previous_actor(view, knot),
                        held_by_others=others,
                        config=actor_focus,
                    )
                    alternative_total = float(weights[alternatives].sum())
                    if alternative_total <= 0:
                        combination_weights[row] = 0.0
                    else:
                        combination_weights[row] *= (
                            effective_switch_probability
                            * weights[actor]
                            / alternative_total
                        )
        positive = combination_weights > 0
        actor_combinations = actor_combinations[positive]
        combination_weights = combination_weights[positive]
        if not len(actor_combinations):
            return False
        weighted_order = np.argsort(
            -np.log(rng.random(len(actor_combinations))) / combination_weights
        )

        for combination in actor_combinations[weighted_order]:
            candidate_indices: list[np.ndarray] = []
            unary_scores: list[dict[int, tuple[float, float, float]]] = []
            bearing_ranks: list[dict[int, int]] = []
            for view, actor in enumerate(combination):
                indices = per_view_actor_indices[view][int(actor)]
                points = candidates
                bearings = np.arctan2(
                    points[:, 1] - targets[actor, knot, 1],
                    points[:, 0] - targets[actor, knot, 0],
                )
                bins = (
                    np.floor((bearings + np.pi) / (2 * np.pi) * bearing_bin_count)
                    .astype(int)
                    % bearing_bin_count
                )
                radius_mid = (
                    sum(candidate_actor_distance_metres) * 0.5
                    if candidate_actor_distance_metres is not None
                    else float(np.median(actor_distance[actor, knot, indices]))
                )
                preferred_step = (
                    0.0 if not knot else float(step_bands[knot - 1].mean())
                )
                step_distance = (
                    np.zeros(len(indices), dtype=np.float64)
                    if not knot
                    else np.linalg.norm(
                        points[indices] - controls[view, knot - 1],
                        axis=1,
                    )
                )
                scores = {
                    int(index): (
                        abs(float(actor_distance[actor, knot, index]) - radius_mid),
                        0.0
                        if not knot
                        else abs(float(step_distance[offset]) - preferred_step),
                        -float(clearance[index]),
                    )
                    for offset, index in enumerate(indices)
                }
                # Retain every candidate. Bearing bins only provide a stable
                # exploration order; pruning here can discard the only control
                # that connects to a later knot.
                ordered_by_bin: dict[int, list[int]] = {}
                for index in indices:
                    ordered_by_bin.setdefault(int(bins[index]), []).append(int(index))
                ranks: dict[int, int] = {}
                for members in ordered_by_bin.values():
                    members.sort(key=scores.__getitem__)
                    ranks.update({index: rank for rank, index in enumerate(members)})
                candidate_indices.append(indices.astype(np.int32, copy=False))
                unary_scores.append(scores)
                bearing_ranks.append(ranks)

            choice = np.empty(view_count, dtype=np.int32)

            def search_views(
                view: int,
                prior_directions: list[np.ndarray],
            ) -> bool:
                nonlocal backtrack_count
                if view == view_count:
                    for selected_view, (actor, index) in enumerate(
                        zip(combination, choice, strict=True)
                    ):
                        focus[selected_view, knot] = actor
                        selected_indices[selected_view, knot] = index
                        controls[selected_view, knot] = candidates[index]
                        selected_clearance[selected_view, knot] = clearance[index]
                        selected_distance[selected_view, knot] = actor_distance[
                            actor, knot, index
                        ]
                    if search(knot + 1):
                        return True
                    backtrack_count += 1
                    return False

                actor = int(combination[view])
                ordered = _ordered_camera_choices(
                    candidates,
                    targets[actor, knot],
                    candidate_indices[view],
                    unary_scores[view],
                    bearing_ranks[view],
                    prior_directions,
                    target_angle,
                )
                for index in ordered:
                    choice[view] = index
                    direction = candidates[index] - targets[actor, knot]
                    direction /= np.linalg.norm(direction)
                    if search_views(view + 1, [*prior_directions, direction]):
                        return True
                return False

            if search_views(0, []):
                return True
        focus[:, knot:] = -1
        selected_indices[:, knot:] = -1
        return False

    if not search(0):
        raise ValueError("no complete joint camera focus/control seed exists")

    switch_events = []
    for view in range(view_count):
        for knot in range(1, knot_count):
            if focus[view, knot] != focus[view, knot - 1]:
                switch_events.append(
                    {
                        "view": view,
                        "knot": knot,
                        "frame": int(frames[knot]),
                        "from_actor": int(focus[view, knot - 1]),
                        "to_actor": int(focus[view, knot]),
                    }
                )
    if progress_callback is not None:
        for knot in range(knot_count):
            progress_callback(
                {
                    "kind": "camera",
                    "phase": "sampling camera seed",
                    "completed": knot + 1,
                    "total": knot_count,
                }
            )
    diagnostics = {
        "strategy": "joint_actor_focus_navigation_grid_spline_controls",
        "seed": int(seed),
        "knot_frame_indices": frames.tolist(),
        "focus_actor_indices_at_knots": focus.tolist(),
        "switch_events": switch_events,
        "selected_candidate_indices": selected_indices.tolist(),
        "selected_sdf_clearance_metres": selected_clearance.tolist(),
        "selected_actor_distance_metres": selected_distance.tolist(),
        "step_metres": np.linalg.norm(np.diff(controls, axis=1), axis=-1).tolist(),
        "eligible_candidate_count_per_view_actor_control": eligible_counts.tolist(),
        "backtrack_count": backtrack_count,
        "spline_controls": controls.tolist(),
    }
    return controls.astype(np.float32), focus.copy(), diagnostics
