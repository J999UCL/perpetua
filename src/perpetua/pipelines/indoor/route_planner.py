"""Seed, optimize, audit, and select indoor actor routes."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping

import numpy as np
from shapely.geometry import Point

from perpetua.pipelines.indoor.actor.navigation_sampling import (
    NavigationBuild,
)
from perpetua.pipelines.indoor.layout_contract import SceneLayout
from perpetua.pipelines.indoor.route_audit import _audit, _audit_motion
from perpetua.pipelines.indoor.route_domain import (
    prepare_route_seed_domain,
)
from perpetua.pipelines.indoor.route_optimizer import (
    _blur_trials,
    _torch,
    optimize_route_seed_batch,
)
from perpetua.pipelines.indoor.route_seed import (
    sample_connected_route_seed,
)
from perpetua.pipelines.indoor.route_types import (
    AdamRouteConfig,
    AdamRoutePlan,
    AdamRouteSweep,
)
from perpetua.pipelines.indoor.seeds import derive_seed


@dataclass(frozen=True)
class _SamplingZone:
    id: str
    room_ids: tuple[str, ...]
    cells: np.ndarray


def _attempt_seed(seed: int, attempt: int) -> int:
    if attempt < 1:
        raise ValueError("Adam attempt numbers start at one")
    return derive_seed(seed, "route", "candidate", attempt - 1)


def _open_plan_zones(layout: SceneLayout) -> tuple[tuple[str, ...], ...]:
    neighbours = {room.id: set() for room in layout.rooms}
    for portal in layout.portals:
        if portal.connection_kind == "open_plan" and len(portal.rooms) == 2:
            first, second = portal.rooms
            neighbours[first].add(second)
            neighbours[second].add(first)
    zones: list[tuple[str, ...]] = []
    pending = set(neighbours)
    while pending:
        room_id = min(pending)
        pending.remove(room_id)
        zone = {room_id}
        frontier = [room_id]
        while frontier:
            current = frontier.pop()
            additions = neighbours[current] & pending
            pending -= additions
            zone.update(additions)
            frontier.extend(additions)
        zones.append(tuple(sorted(zone)))
    return tuple(sorted(zones))


def _sampling_zones(
    layout: SceneLayout,
    *,
    region: np.ndarray,
    clearance: np.ndarray,
    origin: np.ndarray,
    cell_size: float,
    controlled_motion_clearance: float,
    room_ids: tuple[str, ...] | None = None,
) -> tuple[_SamplingZone, ...]:
    eligible = np.argwhere(region & (clearance >= controlled_motion_clearance))
    if not len(eligible):
        raise ValueError("selected navigation region has no non-compact cells")
    if room_ids is None:
        scope = _open_plan_zones(layout)
    else:
        unknown = sorted(set(room_ids) - {room.id for room in layout.rooms})
        if unknown:
            raise ValueError(f"planning rooms are absent from layout: {unknown}")
        scope = (tuple(sorted(room_ids)),)
    zone_cells: dict[tuple[str, ...], list[np.ndarray]] = {zone: [] for zone in scope}
    polygons = {room.id: room.polygon.geometry for room in layout.rooms}
    for cell in eligible:
        row, col = cell
        point = Point(
            float(origin[0] + col * cell_size),
            float(origin[1] + row * cell_size),
        )
        matches = [
            zone
            for zone in zone_cells
            if any(polygons[room_id].covers(point) for room_id in zone)
        ]
        if len(matches) == 1:
            zone_cells[matches[0]].append(cell)
    zones = tuple(
        _SamplingZone(
            id="+".join(zone),
            room_ids=zone,
            cells=np.asarray(cells, dtype=np.int32),
        )
        for zone, cells in sorted(zone_cells.items())
        if cells
    )
    if not zones:
        raise ValueError(
            "selected navigation component does not overlap any layout room"
        )
    return zones


def plan_adam_routes(
    navigation: NavigationBuild,
    layout: SceneLayout,
    config: AdamRouteConfig,
    *,
    controlled_motion_clearance: float,
    frames_per_second: float,
    planning_room_ids: tuple[str, ...] | None = None,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    allow_invalid: bool = False,
) -> AdamRoutePlan | AdamRouteSweep:
    """Optimise one route per actor over the largest walkable region of the grid.

    Returns a sweep when more than one blur width is configured, and a single plan
    otherwise. Either way every trial is audited exactly, and a plan is only returned if
    it passes - or if ``allow_invalid``, which exists so a failed sweep can be looked at.
    """
    torch, functional = _torch(config.device)
    grid = navigation.grid
    domain = prepare_route_seed_domain(
        navigation,
        layout,
        controlled_motion_clearance=controlled_motion_clearance,
        room_ids=planning_room_ids,
    )
    layer = domain.layer
    cell_size = domain.cell_size
    clearance = domain.clearance
    height = domain.height
    finite_height = np.where(np.isfinite(height), height, 0.0)
    resolved_room_ids = domain.room_ids
    region = domain.region
    signed_region = domain.signed_region
    domain_margin_m = domain.domain_margin_m
    origin = domain.origin
    blur_seconds = config.trial_grid()
    trials = len(blur_seconds)
    extent = cell_size * np.asarray(
        (region.shape[1] - 1, region.shape[0] - 1), dtype=np.float32
    )
    separation_target_m = (
        config.actor_separation_m + config.max_route_speed_mps / frames_per_second
    )
    final_plan: AdamRoutePlan | None = None
    attempt_history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for attempt in range(1, config.max_attempts + 1):
        seeds = []
        starts_by_seed = []
        sampling_by_seed = []
        attempt_seeds = []
        for seed_index in range(config.seed_batch_size):
            attempt_seed = _attempt_seed(
                config.seed,
                (attempt - 1) * config.seed_batch_size + seed_index + 1,
            )
            starts, seed, sampling = sample_connected_route_seed(
                safe_mask=domain.safe_mask,
                origin=origin,
                cell_size=cell_size,
                actor_count=config.actor_count,
                total_frames=config.total_frames,
                spline_knots=config.spline_knots,
                frames_per_second=frames_per_second,
                seed_speed_metres_per_second=config.seed_speed_metres_per_second,
                minimum_step_scale=config.seed_minimum_step_scale,
                maximum_step_scale=config.seed_maximum_step_scale,
                exploration_bonus=config.seed_exploration_bonus,
                seed=attempt_seed,
                progress_callback=progress_callback,
            )
            seeds.append(seed)
            starts_by_seed.append(starts)
            sampling_by_seed.append(sampling)
            attempt_seeds.append(attempt_seed)

        seed_array = np.stack(seeds)
        batched_blur_seconds = tuple(
            width for _seed in seeds for width in blur_seconds
        )
        with torch.no_grad():
            blurred_seeds = (
                _blur_trials(
                    torch,
                    functional,
                    torch.as_tensor(seed_array, device=config.device).repeat_interleave(
                        trials, dim=0
                    ),
                    batched_blur_seconds,
                    frames_per_second,
                )
                .cpu()
                .numpy()
                .reshape(
                    config.seed_batch_size,
                    trials,
                    config.actor_count,
                    config.total_frames,
                    2,
                )
            )
        for sampling, blurred_seed in zip(
            sampling_by_seed, blurred_seeds, strict=True
        ):
            sampling["blur_seed_audits"] = [
                _audit(
                    np.dstack(
                        (
                            trial_seed,
                            np.zeros(
                                trial_seed.shape[:2], dtype=trial_seed.dtype
                            ),
                        )
                    ),
                    clearance=clearance,
                    planning_mask=region,
                    origin=tuple(origin),
                    cell_size=cell_size,
                    separation=config.actor_separation_m,
                )
                for trial_seed in blurred_seed
            ]

        optimized, batch_components, batch_history = optimize_route_seed_batch(
            seed_array,
            np.repeat(signed_region[None], config.seed_batch_size, axis=0),
            np.repeat(origin[None], config.seed_batch_size, axis=0),
            np.repeat(extent[None], config.seed_batch_size, axis=0),
            config,
            frames_per_second=frames_per_second,
            domain_margin_m=domain_margin_m,
            progress_callback=progress_callback,
        )
        digest = hashlib.sha256(
            json.dumps(
                {
                    **asdict(config),
                    "controlled_motion_clearance": controlled_motion_clearance,
                    "frames_per_second": frames_per_second,
                    "layout_sha256": layout.sha256,
                    "planning_room_ids": resolved_room_ids,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        elapsed = time.perf_counter() - started
        plans: list[AdamRoutePlan] = []
        for seed_index, trial, xy in (
            (seed_index, trial, xy)
            for seed_index, seed_trials in enumerate(optimized)
            for trial, xy in enumerate(seed_trials)
        ):
            step = np.diff(xy, axis=1)
            speed = np.linalg.norm(step, axis=-1) * frames_per_second
            # Reported the same way the objective bounds it. A single magnitude conflates
            # leg power with balance and is dominated by the second, so it condemned
            # routes that were perfectly walkable: 6.70 m/s^2, of which 6.69 was sideways.
            acceleration = np.diff(step, axis=1) * frames_per_second**2
            heading = step[:, :-1] / np.linalg.norm(
                step[:, :-1], axis=-1, keepdims=True
            ).clip(1e-9)
            along = np.abs((acceleration * heading).sum(axis=-1))
            lateral = np.sqrt(
                (np.linalg.norm(acceleration, axis=-1) ** 2 - along**2).clip(0.0)
            )
            rows = np.rint((xy[..., 1] - origin[1]) / cell_size).astype(int)
            cols = np.rint((xy[..., 0] - origin[0]) / cell_size).astype(int)
            outside = (
                (rows < 0)
                | (rows >= region.shape[0])
                | (cols < 0)
                | (cols >= region.shape[1])
            )
            if outside.any():
                # Clamping here used to hand escaped samples a boundary height and
                # clearance while the audit scored them as -inf. A route off the grid
                # means the domain term failed, which a fresh seed will not repair.
                raise RuntimeError(
                    f"Adam route left the navigation grid on {int(outside.sum())} of "
                    f"{outside.size} samples; the domain term is not holding"
                )
            trajectories = np.dstack((xy, finite_height[rows, cols])).astype(np.float64)
            audit = _audit(
                trajectories,
                clearance=clearance,
                planning_mask=region,
                origin=tuple(origin),
                cell_size=cell_size,
                separation=config.actor_separation_m,
            )
            motion_audit = _audit_motion(
                speed,
                along,
                lateral,
                max_speed=config.hard_max_route_speed_mps,
                max_along_acceleration=config.hard_max_acceleration_mps2,
                max_lateral_acceleration=config.hard_max_lateral_acceleration_mps2,
            )
            audit["valid"] = bool(audit["valid"] and motion_audit["motion_valid"])
            diagnostics = {
                "config_digest": digest,
                "attempt": attempt,
                "attempt_seed": attempt_seeds[seed_index],
                "seed_index": seed_index,
                "trial": seed_index * trials + trial,
                "blur_seconds": blur_seconds[trial],
                "acceleration_weight": config.acceleration_weight,
                "learning_rate": config.learning_rate,
                "iterations": config.iterations,
                "actor_separation_m": config.actor_separation_m,
                "separation_target_m": separation_target_m,
                "domain_margin_m": domain_margin_m,
                "spline_knots": config.spline_knots,
                "spline_controls_per_second": config.spline_controls_per_second,
                "max_route_speed_mps": config.max_route_speed_mps,
                "hard_max_route_speed_mps": config.hard_max_route_speed_mps,
                "max_acceleration_mps2": config.max_acceleration_mps2,
                "hard_max_acceleration_mps2": config.hard_max_acceleration_mps2,
                "max_lateral_acceleration_mps2": config.max_lateral_acceleration_mps2,
                "hard_max_lateral_acceleration_mps2": (
                    config.hard_max_lateral_acceleration_mps2
                ),
                "adam_seconds": elapsed,
                "mean_speed_mps": float(speed.mean()),
                "speed_std_mps": float(speed.std()),
                "mean_along_acceleration_mps2": float(along.mean()),
                "along_acceleration_over_limit_fraction": float(
                    (along > config.max_acceleration_mps2).mean()
                ),
                "mean_lateral_acceleration_mps2": float(lateral.mean()),
                "lateral_acceleration_over_limit_fraction": float(
                    (lateral > config.max_lateral_acceleration_mps2).mean()
                ),
                "sampling": sampling_by_seed[seed_index],
                "objective": {
                    name: float(value[seed_index, trial])
                    for name, value in batch_components.items()
                },
                "planning_room_ids": list(resolved_room_ids),
                "planning_scope": (
                    "furnished_room" if planning_room_ids is not None else "layout"
                ),
                "planning_valid_cells": int(region.sum()),
                "planning_valid_area_m2": float(region.sum() * cell_size**2),
                **motion_audit,
                **audit,
            }
            plans.append(
                AdamRoutePlan(
                    trajectories,
                    clearance[rows, cols].astype(np.float64),
                    layer,
                    float(region.sum() * cell_size**2),
                    starts_by_seed[seed_index],
                    np.array(region, copy=True),
                    diagnostics,
                )
            )
        attempt_history.append(
            {
                "attempt": attempt,
                "seeds": attempt_seeds,
                "seed_batch_size": config.seed_batch_size,
                "candidate_count": len(plans),
                "valid_trials": sum(bool(plan.diagnostics["valid"]) for plan in plans),
                "adam_seconds": elapsed,
            }
        )
        for plan in plans:
            plan.diagnostics["attempts"] = attempt_history
        sweep = AdamRouteSweep(
            trials=tuple(plans),
            blur_seconds=blur_seconds,
            loss_history=tuple(batch_history),
        )
        final_plan = sweep.best_plan or plans[0]
        if sweep.best_plan is not None or allow_invalid:
            return sweep if len(plans) > 1 else final_plan
    if allow_invalid and final_plan is not None:
        return final_plan
    failure = (
        final_plan.diagnostics
        if final_plan is not None
        else {"attempts": attempt_history}
    )
    raise RuntimeError(
        "Adam route planning failed exact audit: " + json.dumps(failure, sort_keys=True)
    )
