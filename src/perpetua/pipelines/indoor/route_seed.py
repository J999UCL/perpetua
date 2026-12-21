"""Independent geometry-aware seeds for indoor actor routes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from perpetua.pipelines.indoor.seeds import derive_seed

__all__ = ["RouteSeedSelectionError", "sample_connected_route_seed"]

_MAX_ACTOR_SEARCH_NODES = 10_000
_HEADING_COSINE_LIMIT = float(np.cos(np.deg2rad(135.0)))
_BEZIER_CORNER_FRACTION = 1.0 / 3.0
_BEZIER_OFFSET_TOLERANCE_M = 0.001
_BEZIER_VALIDATION_TOLERANCE_M = 1e-8
_OPENNESS_RADIUS_M = 2.0
_OPENNESS_EXPONENT = 2.0


class RouteSeedSelectionError(ValueError):
    """Route seed rejection with JSON-serializable partial-state diagnostics."""

    def __init__(self, message: str, diagnostics: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.diagnostics = dict(diagnostics)


def _safe_region(
    safe_mask: np.ndarray,
    origin: np.ndarray,
    cell_size: float,
):
    cells = np.argwhere(safe_mask)
    x_edges = origin[0] + (np.arange(safe_mask.shape[1] + 1) - 0.5) * cell_size
    y_edges = origin[1] + (np.arange(safe_mask.shape[0] + 1) - 0.5) * cell_size
    footprints = [
        box(
            x_edges[column],
            y_edges[row],
            x_edges[column + 1],
            y_edges[row + 1],
        )
        for row, column in cells
    ]
    return unary_union(footprints)


def _chord_is_safe(region, start: np.ndarray, end: np.ndarray) -> bool:
    return bool(region.covers(LineString((start, end))))


def _candidate_openness(
    safe_mask: np.ndarray,
    cells: np.ndarray,
    cell_size: float,
) -> np.ndarray:
    radius_cells = max(1, round(_OPENNESS_RADIUS_M / cell_size))
    window = 2 * radius_cells + 1
    local_fraction = uniform_filter(
        safe_mask.astype(np.float64),
        size=window,
        mode="constant",
        cval=0.0,
    )
    return local_fraction[cells[:, 0], cells[:, 1]]


def _exploration_order(
    indices: np.ndarray,
    candidates: np.ndarray,
    openness: np.ndarray,
    history: np.ndarray,
    exploration_bonus: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(indices) < 2:
        return indices
    weights = openness[indices] ** _OPENNESS_EXPONENT
    if not len(history) or exploration_bonus == 0.0:
        if np.ptp(weights) <= 1e-12:
            return rng.permutation(indices)
        return rng.choice(
            indices, size=len(indices), replace=False, p=weights / weights.sum()
        )
    novelty = np.linalg.norm(candidates[indices, None] - history[None], axis=-1).min(
        axis=1
    )
    span = float(np.ptp(novelty))
    if span <= 1e-12:
        if np.ptp(weights) <= 1e-12:
            return rng.permutation(indices)
        return rng.choice(
            indices, size=len(indices), replace=False, p=weights / weights.sum()
        )
    normalized = (novelty - novelty.min()) / span
    weights *= 1.0 + exploration_bonus * normalized
    if np.ptp(weights) <= 1e-12:
        return rng.permutation(indices)
    return rng.choice(
        indices, size=len(indices), replace=False, p=weights / weights.sum()
    )


def _actor_walk(
    *,
    actor: int,
    candidates: np.ndarray,
    openness: np.ndarray,
    step_bands: np.ndarray,
    region,
    child_seed: int,
    exploration_bonus: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(child_seed)
    knot_count = len(step_bands) + 1
    controls = np.empty((knot_count, 2), dtype=np.float64)
    selected = np.empty(knot_count, dtype=np.int32)
    statistics = {
        "search_nodes": 0,
        "backtracks": 0,
        "dead_ends": 0,
    }
    node_limit_reached = False

    def search(knot: int) -> bool:
        nonlocal node_limit_reached
        if knot == knot_count:
            return True

        current = controls[knot - 1]
        low, high = step_bands[knot - 1]
        delta = candidates - current
        distances = np.linalg.norm(delta, axis=1)
        base = np.flatnonzero((distances >= low) & (distances <= high))
        base = np.asarray(
            [
                int(index)
                for index in base
                if _chord_is_safe(region, current, candidates[index])
            ],
            dtype=np.int32,
        )
        if not len(base):
            statistics["dead_ends"] += 1
            return False

        if knot == 1:
            ordered = _exploration_order(
                base, candidates, openness, controls[:0], exploration_bonus, rng
            )
            forward_count = len(ordered)
        else:
            previous = controls[knot - 1] - controls[knot - 2]
            cosine = (delta[base] @ previous) / (
                np.linalg.norm(delta[base], axis=1) * np.linalg.norm(previous)
            )
            forward = base[cosine >= _HEADING_COSINE_LIMIT]
            rear = base[cosine < _HEADING_COSINE_LIMIT]
            history = controls[: knot - 1]
            ordered = np.concatenate(
                (
                    _exploration_order(
                        forward,
                        candidates,
                        openness,
                        history,
                        exploration_bonus,
                        rng,
                    ),
                    _exploration_order(
                        rear,
                        candidates,
                        openness,
                        history,
                        exploration_bonus,
                        rng,
                    ),
                )
            )
            forward_count = len(forward)
            if not forward_count and len(rear):
                statistics.setdefault("heading_fallbacks", 0)
                statistics["heading_fallbacks"] += 1

        for option, index in enumerate(ordered):
            statistics["search_nodes"] += 1
            if statistics["search_nodes"] > _MAX_ACTOR_SEARCH_NODES:
                node_limit_reached = True
                return False
            controls[knot] = candidates[index]
            selected[knot] = index
            if search(knot + 1):
                return True
            statistics["backtracks"] += 1
            if node_limit_reached:
                return False
            if option + 1 == forward_count and forward_count < len(ordered):
                statistics.setdefault("heading_fallbacks", 0)
                statistics["heading_fallbacks"] += 1
        return False

    start_indices = np.arange(len(candidates), dtype=np.int32)
    for start_index in _exploration_order(
        start_indices,
        candidates,
        openness,
        controls[:0],
        exploration_bonus,
        rng,
    ):
        statistics["search_nodes"] += 1
        if statistics["search_nodes"] > _MAX_ACTOR_SEARCH_NODES:
            node_limit_reached = True
            break
        controls[0] = candidates[start_index]
        selected[0] = start_index
        if search(1):
            headings = np.diff(controls, axis=0)
            if len(headings) > 1:
                cosine = np.einsum("ij,ij->i", headings[:-1], headings[1:]) / (
                    np.linalg.norm(headings[:-1], axis=1)
                    * np.linalg.norm(headings[1:], axis=1)
                )
                relaxed = np.flatnonzero(cosine < _HEADING_COSINE_LIMIT) + 2
            else:
                relaxed = np.empty(0, dtype=np.int32)
            return (
                controls,
                selected,
                {
                    "actor": actor,
                    **statistics,
                    "heading_relaxed_controls": relaxed.tolist(),
                },
            )
        statistics["backtracks"] += 1
        if node_limit_reached:
            break

    raise RouteSeedSelectionError(
        f"actor {actor} cannot complete a safe random walk",
        {
            "stage": "actor_walk",
            "actor": actor,
            **statistics,
            "node_limit_reached": node_limit_reached,
        },
    )


def _corner_offset(
    previous: np.ndarray,
    corner: np.ndarray,
    following: np.ndarray,
    region,
) -> tuple[float, np.ndarray, np.ndarray]:
    incoming = corner - previous
    outgoing = following - corner
    incoming_length = float(np.linalg.norm(incoming))
    outgoing_length = float(np.linalg.norm(outgoing))
    cap = _BEZIER_CORNER_FRACTION * min(incoming_length, outgoing_length)
    incoming /= incoming_length
    outgoing /= outgoing_length

    def points(offset: float) -> tuple[np.ndarray, np.ndarray]:
        return corner - offset * incoming, corner + offset * outgoing

    def covered(offset: float) -> bool:
        entry, exit_ = points(offset)
        triangle = Polygon((entry, corner, exit_))
        if triangle.area <= 1e-12:
            return _chord_is_safe(region, entry, corner) and _chord_is_safe(
                region, corner, exit_
            )
        return bool(region.covers(triangle))

    if covered(cap):
        offset = cap
    else:
        lower, upper = 0.0, cap
        while upper - lower > _BEZIER_OFFSET_TOLERANCE_M:
            middle = 0.5 * (lower + upper)
            if covered(middle):
                lower = middle
            else:
                upper = middle
        offset = lower
    entry, exit_ = points(offset)
    return offset, entry, exit_


def _bezier(control: np.ndarray, parameter: np.ndarray) -> np.ndarray:
    inverse = 1.0 - parameter
    return (
        inverse[:, None] ** 3 * control[0]
        + 3.0 * inverse[:, None] ** 2 * parameter[:, None] * control[1]
        + 3.0 * inverse[:, None] * parameter[:, None] ** 2 * control[2]
        + parameter[:, None] ** 3 * control[3]
    )


def _bezier_trajectory(
    controls: np.ndarray,
    knot_frames: np.ndarray,
    region,
) -> tuple[np.ndarray, np.ndarray]:
    corner_count = max(0, len(controls) - 2)
    entries = np.empty((corner_count, 2), dtype=np.float64)
    exits = np.empty((corner_count, 2), dtype=np.float64)
    offsets = np.empty(corner_count, dtype=np.float64)
    entry_frames = np.empty(corner_count, dtype=np.int32)
    exit_frames = np.empty(corner_count, dtype=np.int32)
    for index in range(corner_count):
        offsets[index], entries[index], exits[index] = _corner_offset(
            controls[index], controls[index + 1], controls[index + 2], region
        )

        knot = index + 1
        if offsets[index] <= 1e-12:
            entry_frames[index] = knot_frames[knot]
            exit_frames[index] = knot_frames[knot]
            continue
        incoming_fraction = offsets[index] / np.linalg.norm(
            controls[knot] - controls[knot - 1]
        )
        outgoing_fraction = offsets[index] / np.linalg.norm(
            controls[knot + 1] - controls[knot]
        )
        incoming_frames = max(
            1,
            round(incoming_fraction * (knot_frames[knot] - knot_frames[knot - 1])),
        )
        outgoing_frames = max(
            1,
            round(outgoing_fraction * (knot_frames[knot + 1] - knot_frames[knot])),
        )
        entry_frames[index] = knot_frames[knot] - incoming_frames
        exit_frames[index] = knot_frames[knot] + outgoing_frames

    trajectory = np.empty((int(knot_frames[-1]) + 1, 2), dtype=np.float64)

    def line(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        delta = end - start
        return np.stack((start, start + delta / 3.0, start + 2.0 * delta / 3.0, end))

    def sample(piece: np.ndarray, start_frame: int, end_frame: int) -> None:
        parameters = np.linspace(0.0, 1.0, end_frame - start_frame + 1)
        trajectory[start_frame : end_frame + 1] = _bezier(piece, parameters)

    if not corner_count:
        sample(line(controls[0], controls[-1]), knot_frames[0], knot_frames[-1])
    else:
        sample(line(controls[0], entries[0]), knot_frames[0], entry_frames[0])
        for index in range(corner_count):
            corner = controls[index + 1]
            sample(
                np.stack((entries[index], corner, corner, exits[index])),
                entry_frames[index],
                exit_frames[index],
            )
            if index + 1 < corner_count:
                sample(
                    line(exits[index], entries[index + 1]),
                    exit_frames[index],
                    entry_frames[index + 1],
                )
        sample(line(exits[-1], controls[-1]), exit_frames[-1], knot_frames[-1])

    if not region.buffer(_BEZIER_VALIDATION_TOLERANCE_M).covers(LineString(trajectory)):
        raise RuntimeError("geometry-bounded Bézier trajectory left its safe region")
    return trajectory.astype(np.float32), offsets.astype(np.float32)


def sample_connected_route_seed(
    *,
    safe_mask: np.ndarray,
    origin: np.ndarray,
    cell_size: float,
    actor_count: int,
    total_frames: int,
    spline_knots: int,
    frames_per_second: float,
    seed_speed_metres_per_second: float,
    minimum_step_scale: float,
    maximum_step_scale: float,
    exploration_bonus: float,
    seed: int,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return independent safe random-walk Bézier seeds for every actor."""

    mask = np.asarray(safe_mask, dtype=bool)
    cells = np.argwhere(mask)
    if not len(cells):
        raise RouteSeedSelectionError(
            "route seed has no cells clearing the audit margin",
            {"stage": "safe_cells", "safe_cell_count": 0},
        )
    grid_origin = np.asarray(origin, dtype=np.float64)
    candidates = grid_origin + cells[:, ::-1].astype(np.float64) * cell_size
    openness = _candidate_openness(mask, cells, cell_size)
    knot_frames = np.rint(np.linspace(0, total_frames - 1, spline_knots)).astype(
        np.int32
    )
    preferred = seed_speed_metres_per_second * np.diff(knot_frames) / frames_per_second
    step_bands = np.column_stack(
        (minimum_step_scale * preferred, maximum_step_scale * preferred)
    )
    region = _safe_region(mask, grid_origin, cell_size)
    child_seeds = tuple(
        derive_seed(seed, "route", "actor", actor) for actor in range(actor_count)
    )

    def generate(actor: int):
        return _actor_walk(
            actor=actor,
            candidates=candidates,
            openness=openness,
            step_bands=step_bands,
            region=region,
            child_seed=child_seeds[actor],
            exploration_bonus=exploration_bonus,
        )

    with ThreadPoolExecutor(max_workers=actor_count) as executor:
        walks = tuple(executor.map(generate, range(actor_count)))

    controls = np.stack([walk[0] for walk in walks])
    selected_indices = np.stack([walk[1] for walk in walks])
    trajectories = np.empty((actor_count, total_frames, 2), dtype=np.float32)
    corner_offsets: list[list[float]] = []
    for actor in range(actor_count):
        trajectories[actor], offsets = _bezier_trajectory(
            controls[actor], knot_frames, region
        )
        corner_offsets.append(offsets.tolist())
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "route",
                    "phase": "sampling independent route seed",
                    "completed": actor + 1,
                    "total": actor_count,
                    "actor": actor,
                }
            )

    starts = cells[selected_indices[:, 0]].astype(np.int32)
    diagnostics = {
        "strategy": "independent_safe_random_walk_piecewise_cubic_bezier",
        "seed": int(seed),
        "safe_candidate_count": int(len(candidates)),
        "openness_radius_metres": _OPENNESS_RADIUS_M,
        "openness_exponent": _OPENNESS_EXPONENT,
        "knot_frame_indices": knot_frames.tolist(),
        "step_bands_metres": step_bands.tolist(),
        "exploration_bonus": exploration_bonus,
        "actors": [walk[2] for walk in walks],
        "selected_candidate_indices": selected_indices.tolist(),
        "selected_openness": openness[selected_indices].tolist(),
        "step_metres": np.linalg.norm(np.diff(controls, axis=1), axis=-1).tolist(),
        "spline_controls": controls.tolist(),
        "bezier_corner_fraction_cap": _BEZIER_CORNER_FRACTION,
        "bezier_corner_offsets_metres": corner_offsets,
    }
    return starts, trajectories, diagnostics
