"""SDF-Adam camera optimization orchestration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from perpetua.pipelines.indoor.seeds import derive_seed

from .actor_focus import ActorFocusConfig
from .config import CameraPlannerConfig, SingleRoomSDFAdamConfig
from .initialization import (
    _actor_aware_seed_controls,
    _expand_focus_assignments,
    _population_view_bounds,
    _prepare_actor_aware_seed_domain,
    _stochastic_initial_poses,
)
from .objective import _population_objective
from .scene_inputs import ExtractedCameraScene
from .sdf import build_single_room_sdf
from .types import (
    CameraPathBatch,
    CameraPlan,
    CameraPlanningError,
    CameraTrajectory,
)
from .warp_geometry import WarpCudaError, WarpGeometryBackend


def _torch() -> tuple[Any, Any]:
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError(
            "single-room SDF camera optimization requires the Kimodo PyTorch runtime"
        ) from exc
    return torch, functional


def _candidate_seeds(seed: int, count: int) -> tuple[int, ...]:
    return tuple(
        derive_seed(seed, "camera", "candidate", index) for index in range(count)
    )


def _candidate_audit(audit: Mapping[str, Any], candidate: int) -> dict[str, Any]:
    violations = [
        item
        for item in audit["violations"]
        if item["candidate_index"] == candidate
    ]
    kinds = (
        "inside_position",
        "swept_edge_intersection",
        "endpoint_low_clearance",
        "edge_low_clearance",
        "non_finite_trajectory",
    )
    return {
        "valid": bool(audit["candidate_valid"][candidate]),
        "collision_count": int(audit["candidate_collision_count"][candidate]),
        "minimum_clearance_metres": float(
            audit["candidate_minimum_clearance_metres"][candidate]
        ),
        "violating_samples": int(
            audit["candidate_violating_samples"][candidate]
        ),
        "violation_counts": {
            kind: sum(item["kind"] == kind for item in violations)
            for kind in kinds
        },
        "violations": violations,
    }


def _candidate_finite_mask(torch: Any, *values: Any) -> Any:
    if not values:
        raise ValueError("candidate finite check requires at least one tensor")
    candidate_count = values[0].shape[0]
    result = torch.ones(candidate_count, dtype=torch.bool, device=values[0].device)
    for value in values:
        if value.shape[0] != candidate_count:
            raise ValueError("candidate tensors must share their first dimension")
        result &= torch.isfinite(value).reshape(candidate_count, -1).all(dim=1)
    return result


def _zero_inactive_adam_state(optimizer: Any, poses: Any, active: Any) -> None:
    mask = (~active).reshape(active.shape[0], *([1] * (poses.ndim - 1)))
    if poses.grad is not None:
        poses.grad.masked_fill_(mask, 0.0)
    state = optimizer.state.get(poses, {})
    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        value = state.get(name)
        if value is not None:
            value.masked_fill_(mask, 0.0)


def _numerical_diagnostics(
    candidate_seeds: Sequence[int],
    active: np.ndarray,
    failure_kind: np.ndarray,
    failure_step: np.ndarray,
) -> list[dict[str, Any]]:
    names = {0: None, 1: "forward_non_finite", 2: "gradient_non_finite", 3: "parameter_non_finite"}
    return [
        {
            "candidate_index": candidate,
            "seed": int(candidate_seeds[candidate]),
            "status": "active" if active[candidate] else "failed",
            "failure_kind": names[int(failure_kind[candidate])],
            "failure_step": (
                None if not failure_step[candidate] else int(failure_step[candidate])
            ),
        }
        for candidate in range(len(candidate_seeds))
    ]


def optimize_camera_plan(
    extracted: ExtractedCameraScene,
    planner: CameraPlannerConfig,
    config: SingleRoomSDFAdamConfig,
    *,
    geometry_backend: WarpGeometryBackend,
    sdf_path: Path,
    navigation_cache_path: Path,
    route_plan_path: Path,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    actor_focus: ActorFocusConfig | None = None,
    initial_actor_per_view: Sequence[int] | None = None,
) -> CameraPlan:
    """Optimize and exactly audit dense camera trajectories."""

    torch, functional = _torch()
    if not torch.cuda.is_available():
        raise WarpCudaError("single-room SDF camera optimization requires CUDA")
    device = torch.device(planner.device)
    sdf = build_single_room_sdf(extracted, config, geometry=geometry_backend)
    sdf.save(sdf_path)
    focus_config = ActorFocusConfig() if actor_focus is None else actor_focus
    all_bounds_min = torch.as_tensor(
        extracted.actor_population.bounds_min,
        dtype=torch.float32,
        device=device,
    )
    all_bounds_max = torch.as_tensor(
        extracted.actor_population.bounds_max,
        dtype=torch.float32,
        device=device,
    )
    candidate_seeds = _candidate_seeds(planner.seed, config.seed_batch_size)
    candidate_planners = tuple(replace(planner, seed=seed) for seed in candidate_seeds)
    position_controls_population = []
    focus_at_knots_population = []
    candidate_diagnostics = []
    try:
        seed_domain, shared_seed_diagnostics = _prepare_actor_aware_seed_domain(
            sdf,
            planner,
            config,
            navigation_cache_path=navigation_cache_path,
            route_plan_path=route_plan_path,
            actor_population=extracted.actor_population,
        )
        seed_selection_started = perf_counter()
        for candidate_planner in candidate_planners:
            position_controls, knot_frames, focus_at_knots, seed_diagnostics = (
                _actor_aware_seed_controls(
                    seed_domain,
                    candidate_planner,
                    config,
                    actor_focus=focus_config,
                    initial_actor_per_view=initial_actor_per_view,
                    progress_callback=None,
                )
            )
            position_controls_population.append(position_controls)
            focus_at_knots_population.append(focus_at_knots)
            candidate_diagnostics.append(seed_diagnostics)
        seed_selection_ms = (perf_counter() - seed_selection_started) * 1000.0
        focus_assignments = _expand_focus_assignments(
            np.stack(focus_at_knots_population),
            knot_frames,
            planner.frame_count,
        )
        bounds_min, bounds_max = _population_view_bounds(
            torch,
            device,
            actor_population=extracted.actor_population,
            assignment=focus_assignments,
        )
        view_targets = (bounds_min + bounds_max).mul(0.5).detach().cpu().numpy()
        poses_np, spline_positions, projected_positions = _stochastic_initial_poses(
            extracted,
            candidate_planners,
            config,
            sdf,
            view_targets=view_targets,
            position_controls=np.stack(position_controls_population),
        )
        for candidate, seed_diagnostics in enumerate(candidate_diagnostics):
            projection_delta = np.linalg.norm(
                projected_positions[candidate] - spline_positions[candidate],
                axis=-1,
            )
            seed_diagnostics.update(
                {
                    "spline_positions_before_projection": (
                        spline_positions[candidate].tolist()
                    ),
                    "projected_seed_positions": (
                        projected_positions[candidate].tolist()
                    ),
                    "projection_count_per_view": np.count_nonzero(
                        projection_delta > 1e-6, axis=1
                    ).tolist(),
                    "projection_count": int(
                        np.count_nonzero(projection_delta > 1e-6)
                    ),
                }
            )
    except CameraPlanningError:
        raise
    except Exception as exc:
        error = CameraPlanningError(f"camera seed sampling failed: {exc}")
        error.diagnostics = {
            "seed_sampling": {
                "navigation_cache": str(navigation_cache_path),
                "route_plan": str(route_plan_path),
            }
        }
        raise error from exc
    if progress_callback is not None:
        progress_callback(
            {
                "kind": "camera",
                "phase": "sampling camera seeds",
                "completed": config.seed_batch_size,
                "total": config.seed_batch_size,
            }
        )
    seed_diagnostics = {
        "candidate_count": config.seed_batch_size,
        "candidate_seeds": list(candidate_seeds),
        "shared_domain": shared_seed_diagnostics,
        "seed_selection_ms": seed_selection_ms,
        "candidates": candidate_diagnostics,
    }
    poses = torch.nn.Parameter(torch.as_tensor(poses_np, device=device))
    optimizer = torch.optim.Adam((poses,), lr=config.learning_rate)
    field = torch.as_tensor(sdf.values, dtype=torch.float32, device=device)[None, None]
    active = torch.ones(config.seed_batch_size, dtype=torch.bool, device=device)
    failure_kind = torch.zeros(config.seed_batch_size, dtype=torch.int8, device=device)
    failure_step = torch.zeros(config.seed_batch_size, dtype=torch.int32, device=device)
    final_components: dict[str, float] = {}
    optimization_started = torch.cuda.Event(enable_timing=True)
    optimization_finished = torch.cuda.Event(enable_timing=True)
    optimization_started.record()
    for step in range(1, config.iterations + 1):
        poses_before_step = poses.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        totals, components, geometry = _population_objective(
            torch,
            functional,
            poses,
            bounds_min,
            bounds_max,
            field,
            sdf,
            planner,
            config,
            all_bounds_min=all_bounds_min,
            all_bounds_max=all_bounds_max,
        )
        forward_finite = _candidate_finite_mask(
            torch,
            totals,
            *components.values(),
            *geometry.values(),
        )
        failed_forward = active & ~forward_finite
        failure_kind = torch.where(
            failed_forward,
            torch.ones_like(failure_kind),
            failure_kind,
        )
        failure_step = torch.where(
            failed_forward,
            torch.full_like(failure_step, step),
            failure_step,
        )
        active &= forward_finite
        torch.where(active, totals, torch.zeros_like(totals)).sum().backward()
        gradient_finite = _candidate_finite_mask(torch, poses.grad)
        failed_gradient = active & ~gradient_finite
        failure_kind = torch.where(
            failed_gradient,
            torch.full_like(failure_kind, 2),
            failure_kind,
        )
        failure_step = torch.where(
            failed_gradient,
            torch.full_like(failure_step, step),
            failure_step,
        )
        active &= gradient_finite
        _zero_inactive_adam_state(optimizer, poses, active)
        optimizer.step()
        parameter_finite = _candidate_finite_mask(torch, poses)
        failed_parameter = active & ~parameter_finite
        failure_kind = torch.where(
            failed_parameter,
            torch.full_like(failure_kind, 3),
            failure_kind,
        )
        failure_step = torch.where(
            failed_parameter,
            torch.full_like(failure_step, step),
            failure_step,
        )
        active &= parameter_finite
        with torch.no_grad():
            poses.copy_(
                torch.where(
                    active.reshape(active.shape[0], 1, 1, 1),
                    poses,
                    poses_before_step,
                )
            )
        _zero_inactive_adam_state(optimizer, poses, active)
        if progress_callback is not None and (
            step == 1 or step % 20 == 0 or step == config.iterations
        ):
            active_count = active.count_nonzero().clamp_min(1)
            final_components = {
                name: float(
                    torch.where(active, value, torch.zeros_like(value))
                    .sum()
                    .div(active_count)
                    .detach()
                    .cpu()
                )
                for name, value in components.items()
            }
            progress_totals = torch.where(active, totals, torch.zeros_like(totals))
            progress_best = torch.where(
                active,
                totals,
                torch.full_like(totals, torch.inf),
            )
            progress_callback(
                {
                    "kind": "camera",
                    "phase": "single-room SDF Adam",
                    "completed": step,
                    "total": config.iterations,
                    "loss": float(
                        progress_totals.sum().div(active_count).detach().cpu()
                    ),
                    "best_loss": float(progress_best.min().detach().cpu()),
                    "candidate_count": config.seed_batch_size,
                    "active_candidate_count": int(active.count_nonzero().cpu()),
                    **final_components,
                }
            )
    optimization_finished.record()
    optimization_finished.synchronize()
    optimization_gpu_ms = float(
        optimization_started.elapsed_time(optimization_finished)
    )
    with torch.no_grad():
        totals, components, geometry = _population_objective(
            torch,
            functional,
            poses,
            bounds_min,
            bounds_max,
            field,
            sdf,
            planner,
            config,
            all_bounds_min=all_bounds_min,
            all_bounds_max=all_bounds_max,
        )
    candidate_totals = totals.detach().cpu().numpy()
    positions = geometry["positions"].detach().cpu().numpy().astype(np.float64)
    forwards = geometry["forward"].detach().cpu().numpy().astype(np.float64)
    rolls = geometry["rolls"].detach().cpu().numpy().astype(np.float64)
    final_finite = _candidate_finite_mask(
        torch,
        totals,
        *components.values(),
        *geometry.values(),
    )
    failed_final = active & ~final_finite
    failure_kind = torch.where(
        failed_final,
        torch.ones_like(failure_kind),
        failure_kind,
    )
    failure_step = torch.where(
        failed_final,
        torch.full_like(failure_step, config.iterations + 1),
        failure_step,
    )
    active &= final_finite
    active_array = active.detach().cpu().numpy()
    numerical_diagnostics = _numerical_diagnostics(
        candidate_seeds,
        active_array,
        failure_kind.detach().cpu().numpy(),
        failure_step.detach().cpu().numpy(),
    )
    active_candidates = np.flatnonzero(active_array)
    if not len(active_candidates):
        error = CameraPlanningError(
            "all camera candidates failed numerical validation"
        )
        error.diagnostics = {
            "candidate_numerical_status": numerical_diagnostics,
            "seed_sampling": seed_diagnostics,
        }
        raise error
    population_audit = geometry_backend.audit_paths(
        CameraPathBatch(extracted.frames, positions[active_candidates])
    )
    valid_active_indices = np.flatnonzero(population_audit["candidate_valid"])
    candidate_valid = np.zeros(config.seed_batch_size, dtype=bool)
    candidate_valid[active_candidates] = population_audit["candidate_valid"]
    serialized_objectives = [
        float(candidate_totals[candidate]) if active_array[candidate] else None
        for candidate in range(config.seed_batch_size)
    ]
    if not len(valid_active_indices):
        error = CameraPlanningError("single-room SDF plan failed final geometry audit")
        error.diagnostics = {
            "geometry_audit": population_audit,
            "audited_candidate_indices": active_candidates.tolist(),
            "candidate_objective": serialized_objectives,
            "candidate_numerical_status": numerical_diagnostics,
            "seed_sampling": seed_diagnostics,
        }
        raise error
    selected_active_index = int(
        valid_active_indices[
            np.argmin(candidate_totals[active_candidates[valid_active_indices]])
        ]
    )
    selected = int(active_candidates[selected_active_index])
    audit = _candidate_audit(population_audit, selected_active_index)
    for violation in audit["violations"]:
        violation["candidate_index"] = selected
    final_components = {
        name: float(value[selected].detach().cpu())
        for name, value in components.items()
    }
    positions = positions[selected]
    forwards = forwards[selected]
    rolls = rolls[selected]
    trajectories = tuple(
        CameraTrajectory(
            view,
            extracted.frames,
            positions[view],
            positions[view] + forwards[view],
            rolls[view],
            planner.lens_mm,
        )
        for view in range(planner.view_count)
    )
    selected_focus = focus_assignments[selected]
    selected_focus_diagnostics = {
        "assignment": selected_focus.tolist(),
        "initial_actor": selected_focus[:, 0].tolist(),
        "knot_frame_indices": candidate_diagnostics[selected][
            "knot_frame_indices"
        ],
        "focus_actor_indices_at_knots": candidate_diagnostics[selected][
            "focus_actor_indices_at_knots"
        ],
        "switch_events": candidate_diagnostics[selected]["switch_events"],
    }
    return CameraPlan(
        trajectories,
        {
            "optimizer": "single_room_sdf_adam",
            "representation": "absolute_world_xyz_yaw_pitch_roll",
            "orientation_interpolation": "dense_world_yaw_pitch_roll",
            "hard_valid": True,
            "room_id": sdf.room_id,
            "sdf_path": str(sdf_path),
            "actor_focus": selected_focus_diagnostics,
            "seed_sampling": seed_diagnostics,
            "seed_batch_size": config.seed_batch_size,
            "selected_candidate_index": selected,
            "candidate_objective": serialized_objectives,
            "candidate_valid": candidate_valid.tolist(),
            "candidate_numerical_status": numerical_diagnostics,
            "minimum_sdf_clearance_metres": float(
                geometry["sdf_values"][selected].amin().detach().cpu()
            ),
            "mean_sdf_clearance_metres": float(
                geometry["sdf_values"][selected].mean().detach().cpu()
            ),
            "spatial_footprint_metres": {
                "per_view": geometry["spatial_footprint_metres"][selected]
                .detach()
                .cpu()
                .tolist(),
                "mean": float(
                    geometry["spatial_footprint_metres"][selected]
                    .mean()
                    .detach()
                    .cpu()
                ),
            },
            "iterations": config.iterations,
            "adam_gpu_optimization_ms": optimization_gpu_ms,
            "objective": final_components,
            "geometry_audit": audit,
        },
    )
