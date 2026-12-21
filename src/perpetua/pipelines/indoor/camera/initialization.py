"""Actor-aware SDF camera initialization."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

from perpetua.pipelines.indoor.adam_contract import AdamActorRoutes
from perpetua.pipelines.shared.splines import natural_cubic_basis

from .actor_focus import ActorFocusConfig
from .config import CameraPlannerConfig, SingleRoomSDFAdamConfig
from .scene_inputs import ExtractedCameraScene
from .sdf import SingleRoomSDF
from .seed_selection import (
    JointSeedDomain,
    build_sparse_reachability,
    grid_line_of_sight,
    select_joint_actor_aware_spline_controls,
)
from .types import CameraPlanningError, MultiActorMotion


def _project_initial_poses(
    poses: np.ndarray,
    sdf: SingleRoomSDF,
    clearance: float,
) -> np.ndarray:
    safe = sdf.values >= clearance
    if not np.any(safe):
        raise ValueError("single-room camera SDF has no safe camera cells")
    nearest = distance_transform_edt(
        ~safe,
        return_distances=False,
        return_indices=True,
    )
    positions = poses[..., :3]
    local = np.rint((positions - sdf.origin) / sdf.voxel_size).astype(int)
    local[..., 0] = np.clip(local[..., 0], 0, safe.shape[2] - 1)
    local[..., 1] = np.clip(local[..., 1], 0, safe.shape[1] - 1)
    local[..., 2] = np.clip(local[..., 2], 0, safe.shape[0] - 1)
    z, y, x = local[..., 2], local[..., 1], local[..., 0]
    projected = np.stack(
        (nearest[2, z, y, x], nearest[1, z, y, x], nearest[0, z, y, x]),
        axis=-1,
    )
    result = poses.copy()
    result[..., :3] = sdf.origin + sdf.voxel_size * projected
    return result.astype(np.float32)


def _prepare_actor_aware_seed_domain(
    sdf: SingleRoomSDF,
    planner: CameraPlannerConfig,
    config: SingleRoomSDFAdamConfig,
    *,
    navigation_cache_path: Path,
    route_plan_path: Path,
    actor_population: MultiActorMotion,
) -> tuple[JointSeedDomain, dict[str, Any]]:
    """Prepare geometry shared by every actor-aware camera seed."""

    from perpetua.pipelines.indoor.navigation_cache import (
        load_navigation_cache,
    )

    started = perf_counter()
    seed_clearance = config.clearance_metres + config.sdf_clearance_calibration_metres
    knot_frames = np.rint(
        np.linspace(0, actor_population.frame_count - 1, planner.spline_knots)
    ).astype(np.int32)
    actor_centres = (
        actor_population.bounds_min + actor_population.bounds_max
    ) * 0.5
    targets = np.asarray(actor_centres[:, knot_frames], dtype=np.float64)
    radius_range = (
        float(planner.seed_radius_range[0]),
        min(float(planner.seed_radius_range[1]), planner.preferred_max_actor_distance),
    )
    indices = np.argwhere(sdf.values >= seed_clearance)
    if not len(indices):
        raise ValueError("single-room camera SDF has too few safe seed cells")
    candidates = sdf.origin + sdf.voxel_size * indices[:, (2, 1, 0)]
    target_candidate_indices = []
    for target in targets.reshape(-1, 3):
        distance = np.linalg.norm(candidates - target, axis=1)
        target_candidate_indices.append(
            np.flatnonzero(
                (distance >= radius_range[0]) & (distance <= radius_range[1])
            )
        )
    relevant = np.unique(np.concatenate(target_candidate_indices))
    if not len(relevant):
        raise ValueError("single-room camera SDF has no cells in the actor seed radius")
    rng = np.random.default_rng(planner.seed)
    candidate_limit = config.seed_candidate_count
    if len(relevant) > candidate_limit:
        quota = max(1, candidate_limit // len(target_candidate_indices))
        chosen = np.unique(
            np.concatenate(
                [
                    values
                    if len(values) <= quota
                    else rng.choice(values, size=quota, replace=False)
                    for values in target_candidate_indices
                ]
            )
        )
        if len(chosen) > candidate_limit:
            chosen = rng.choice(chosen, size=candidate_limit, replace=False)
        remaining = np.setdiff1d(relevant, chosen, assume_unique=True)
        fill_count = min(candidate_limit - len(chosen), len(remaining))
        if fill_count:
            chosen = np.concatenate(
                (chosen, rng.choice(remaining, size=fill_count, replace=False))
            )
    else:
        chosen = relevant
    indices = indices[chosen]
    candidates = candidates[chosen]
    clearance = sdf.values[indices[:, 0], indices[:, 1], indices[:, 2]]

    navigation = load_navigation_cache(navigation_cache_path)
    routes = AdamActorRoutes.load(route_plan_path)
    if routes.trajectories_world.shape[:2] != (
        actor_population.actor_count,
        actor_population.frame_count,
    ):
        raise ValueError(
            "camera seed route actor/frame dimensions do not match extracted actors"
        )
    layer = routes.layer
    if not 0 <= layer < navigation.grid.num_layers:
        raise ValueError(f"camera seed navigation layer {layer} is out of range")
    free = np.asarray(navigation.grid.clearance[layer] > 0, dtype=bool)
    cell_size = float(navigation.grid.config.cell_size)
    grid_origin = np.asarray(navigation.grid.config.origin, dtype=np.float64)
    grid_edge_origin = grid_origin - 0.5 * cell_size

    actor_distance = np.linalg.norm(
        candidates[None, None] - targets[:, :, None],
        axis=-1,
    )
    blocked = np.ones(
        (actor_population.actor_count, planner.spline_knots, len(candidates)),
        dtype=bool,
    )
    distance_filter_counts = np.zeros(
        (actor_population.actor_count, planner.spline_knots), dtype=np.int32
    )
    line_of_sight_counts = np.zeros_like(distance_filter_counts)
    for actor in range(actor_population.actor_count):
        for knot in range(planner.spline_knots):
            nearby = np.flatnonzero(
                (actor_distance[actor, knot] >= radius_range[0])
                & (actor_distance[actor, knot] <= radius_range[1])
            )
            distance_filter_counts[actor, knot] = len(nearby)
            for candidate in nearby:
                blocked[actor, knot, candidate] = not grid_line_of_sight(
                    free,
                    candidates[candidate, :2],
                    targets[actor, knot, :2],
                    origin=grid_edge_origin,
                    cell_size=cell_size,
                    samples_per_cell=config.seed_navigation_samples_per_cell,
                )
            line_of_sight_counts[actor, knot] = int(
                np.count_nonzero(~blocked[actor, knot])
            )

    interval_seconds = np.diff(knot_frames) / planner.fps
    preferred_steps = config.seed_speed_metres_per_second * interval_seconds
    step_bands = np.column_stack(
        (
            config.seed_minimum_step_scale * preferred_steps,
            config.seed_maximum_step_scale * preferred_steps,
        )
    )
    reachability, transition_los_checks = build_sparse_reachability(
        candidates,
        np.any(~blocked, axis=0),
        step_bands,
        transition_is_free=lambda start, end: grid_line_of_sight(
            free,
            start[:2],
            end[:2],
            origin=grid_edge_origin,
            cell_size=cell_size,
            samples_per_cell=config.seed_navigation_samples_per_cell,
        ),
    )
    domain = JointSeedDomain(
        candidate_positions=candidates,
        actor_targets=targets,
        candidate_sdf_clearance_metres=clearance,
        actor_distance_metres=actor_distance,
        candidate_blocked=blocked,
        knot_frames=knot_frames,
        step_bands_metres=step_bands,
        reachability=reachability,
    )
    diagnostics = {
        "strategy": "joint_actor_focus_navigation_grid_spline_controls",
        "post_selection_validation": "disabled",
        "navigation_layer": layer,
        "navigation_cache": str(navigation_cache_path),
        "route_plan": str(route_plan_path),
        "knot_frame_indices": knot_frames.tolist(),
        "step_bands_metres": step_bands.tolist(),
        "candidate_count_after_sdf": int(len(candidates)),
        "candidate_limit": candidate_limit,
        "bearing_bin_count": config.seed_bearing_bin_count,
        "seed_speed_metres_per_second": config.seed_speed_metres_per_second,
        "navigation_samples_per_cell": config.seed_navigation_samples_per_cell,
        "candidate_count_after_actor_distance": distance_filter_counts.tolist(),
        "candidate_count_after_navigation_los": line_of_sight_counts.tolist(),
        "actor_navigation_los_check_count": int(distance_filter_counts.sum()),
        "reachability_edge_count_per_interval": [
            graph.edge_count for graph in reachability
        ],
        "reachability_mean_degree_per_interval": [
            graph.edge_count / len(candidates) for graph in reachability
        ],
        "transition_navigation_los_check_count": transition_los_checks,
        "shared_preparation_ms": (perf_counter() - started) * 1000.0,
    }
    return domain, diagnostics


def _actor_aware_seed_controls(
    domain: JointSeedDomain,
    planner: CameraPlannerConfig,
    config: SingleRoomSDFAdamConfig,
    *,
    actor_focus: ActorFocusConfig,
    initial_actor_per_view: Sequence[int] | None,
    progress_callback: Callable[[Mapping[str, Any]], None] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Select one seed's controls and focus from shared geometry."""

    radius_range = (
        float(planner.seed_radius_range[0]),
        min(float(planner.seed_radius_range[1]), planner.preferred_max_actor_distance),
    )
    seed_clearance = config.clearance_metres + config.sdf_clearance_calibration_metres
    try:
        controls, focus_at_knots, selection_diagnostics = (
            select_joint_actor_aware_spline_controls(
                domain=domain,
                view_count=planner.view_count,
                minimum_sdf_clearance_metres=seed_clearance,
                fps=planner.fps,
                actor_focus=actor_focus,
                seed=planner.seed,
                target_pairwise_angle_degrees=(
                    planner.target_pairwise_angle_degrees
                ),
                candidate_actor_distance_metres=radius_range,
                bearing_bin_count=config.seed_bearing_bin_count,
                initial_actor_per_view=initial_actor_per_view,
                progress_callback=progress_callback,
            )
        )
    except ValueError as exc:
        error = CameraPlanningError(f"camera seed sampling failed: {exc}")
        raise error from exc
    return controls, domain.knot_frames, focus_at_knots, selection_diagnostics


def _stochastic_initial_poses(
    extracted: ExtractedCameraScene,
    planners: Sequence[CameraPlannerConfig],
    config: SingleRoomSDFAdamConfig,
    sdf: SingleRoomSDF,
    *,
    view_targets: np.ndarray | None = None,
    position_controls: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seed a population of camera poses and project it in one operation.

    ``view_targets`` is ``(seeds, views, frames, 3)`` and carries each seed's own
    spline-level focus assignment.
    """

    planner = planners[0]
    seed_clearance = config.clearance_metres + config.sdf_clearance_calibration_metres
    frame_count = len(extracted.frames)
    basis = natural_cubic_basis(frame_count, planner.spline_knots)
    poses = np.zeros(
        (len(planners), planner.view_count, frame_count, 6),
        dtype=np.float64,
    )
    poses[..., :3] = np.einsum(
        "fk,pvkc->pvfc",
        basis,
        position_controls,
        optimize=True,
    )
    spline_positions = poses[..., :3].copy()
    poses = _project_initial_poses(
        poses,
        sdf,
        seed_clearance,
    ).astype(np.float64)
    projected_positions = poses[..., :3].copy()

    actor_centers = (
        (
            extracted.actor_population.bounds_min[0]
            + extracted.actor_population.bounds_max[0]
        )
        * 0.5
        if view_targets is None
        else np.asarray(view_targets, dtype=np.float64)
    )
    direction = actor_centers - poses[..., :3]
    horizontal = np.linalg.norm(direction[..., :2], axis=-1)
    poses[..., 3] = np.unwrap(
        np.arctan2(direction[..., 1], direction[..., 0]),
        axis=2,
    )
    poses[..., 4] = np.arctan2(direction[..., 2], horizontal)
    rotation_scale = np.deg2rad(config.seed_rotation_scale_degrees)
    rotation_controls = np.stack(
        [
            np.random.default_rng(item.seed).normal(
                size=(planner.view_count, planner.spline_knots, 3)
            )
            for item in planners
        ]
    )
    poses[..., 3:] += rotation_scale * np.einsum(
        "fk,pvkc->pvfc",
        basis,
        rotation_controls,
        optimize=True,
    )
    return (
        poses.astype(np.float32),
        spline_positions.astype(np.float32),
        projected_positions.astype(np.float32),
    )


def _expand_focus_assignments(
    focus_at_knots: np.ndarray,
    knot_frames: Sequence[int],
    frame_count: int,
) -> np.ndarray:
    focus = np.asarray(focus_at_knots, dtype=np.int64)
    frames = np.asarray(knot_frames, dtype=np.int32)
    if focus.ndim != 3 or frames.shape != (focus.shape[2],):
        raise ValueError("focus-at-knots and knot frames have incompatible shapes")
    assignment = np.empty((*focus.shape[:2], frame_count), dtype=np.int64)
    for knot, start in enumerate(frames):
        end = frame_count if knot + 1 == len(frames) else int(frames[knot + 1])
        assignment[:, :, int(start):end] = focus[:, :, knot, None]
    return assignment


def _population_view_bounds(
    torch: Any,
    device: Any,
    *,
    actor_population: MultiActorMotion,
    assignment: np.ndarray,
) -> tuple[Any, Any]:
    """Gather candidate-specific focused actor bounds."""

    focus = np.asarray(assignment, dtype=np.int64)
    if focus.ndim != 3 or focus.shape[2] != actor_population.frame_count:
        raise ValueError("focus assignment must have shape (seeds, views, frames)")
    if np.any((focus < 0) | (focus >= actor_population.actor_count)):
        raise ValueError("focus assignment contains an invalid actor index")
    frame_indices = np.arange(actor_population.frame_count)[None, None, :]
    view_bounds_min = actor_population.bounds_min[focus, frame_indices]
    view_bounds_max = actor_population.bounds_max[focus, frame_indices]
    bounds_min = torch.as_tensor(view_bounds_min, dtype=torch.float32, device=device)
    bounds_max = torch.as_tensor(view_bounds_max, dtype=torch.float32, device=device)
    return bounds_min, bounds_max
