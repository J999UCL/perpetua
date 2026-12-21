"""Configuration and persisted contracts for indoor Adam routes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class AdamRouteConfig:
    actor_count: int = 12
    total_frames: int = 3600
    spline_controls_per_second: float = 1.2
    iterations: int = 500
    learning_rate: float = 0.010
    actor_separation_m: float = 1.20
    max_route_speed_mps: float = 1.5
    # Export gates only. They reject pathological motion without changing Adam's soft
    # walking targets above and below.
    hard_max_route_speed_mps: float = 3.5
    # Along the path only: how hard a walking body speeds up or brakes. It used to bound
    # the acceleration magnitude, which is dominated by turning and so punished perfectly
    # walkable corners.
    max_acceleration_mps2: float = 2.0
    hard_max_acceleration_mps2: float = 5.0
    # Sideways, and it is a force limit rather than a rotation one. Kimodo takes only the
    # root path - global_root_heading is optional and never set - so which way the body
    # faces is the model's choice, and a tight corner does not oblige anyone to pivot.
    # What the feet must actually produce is the lateral acceleration that pulls the root
    # through the arc, whatever the shoulders do. Four is a sharp sidestep; athletic
    # cutting reaches four to six, ordinary walking two to three.
    max_lateral_acceleration_mps2: float = 4.0
    hard_max_lateral_acceleration_mps2: float = 10.0
    # Priority, and nothing else. Every term is a dimensionless shortfall now, so a
    # weight cannot be cancelled by the size of the bound it belongs to and these ratios
    # mean what they say. The two audited collision rules take the largest, then speed,
    # then the preferences - matching the camera, which weights its one hard clearance
    # term twelve against a motion term of one.
    collision_weight: float = 12.0
    speed_weight: float = 4.0
    acceleration_weight: float = 1.0
    # Shape of the barrier, shared by both hard rules. The scale is how much of a bound
    # may be overshot per e-fold, so 0.2 means a fifth of the way past costs one. The cap
    # stops any single sample's gradient dominating Adam's second moment, which at
    # beta2 = 0.999 froze the one frame that most needed to move for a thousand steps.
    barrier_scale: float = 1.0
    barrier_cap_efolds: float = 8.0
    # Independent geometry-aware random walks provide Adam with safe initial routes.
    seed_speed_metres_per_second: float = 0.60
    seed_minimum_step_scale: float = 0.50
    seed_maximum_step_scale: float = 1.50
    # Additive probability bonus for the most spatially novel safe candidate.
    seed_exploration_bonus: float = 3.0
    seed_batch_size: int = 16
    # How smooth the route is allowed to be, as the full width of the blur applied to the
    # parameters before anything reads them. This, not the acceleration weight, is what
    # sets curvature: a route can only turn on the scale of ``speed * seconds``.
    blur_seconds: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    max_attempts: int = 3
    seed: int = 42
    # Where the descent runs. Nothing in the objective needs a GPU; a cached navigation
    # grid plus "cpu" plans routes on a laptop.
    device: str = "cuda"

    def __post_init__(self) -> None:
        for name in (
            "actor_count",
            "total_frames",
            "iterations",
            "max_attempts",
            "seed_batch_size",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"adam_route.{name} must be a positive integer")
        for name in (
            "spline_controls_per_second",
            "learning_rate",
            "barrier_scale",
            "barrier_cap_efolds",
            "seed_speed_metres_per_second",
            "seed_minimum_step_scale",
            "seed_maximum_step_scale",
            "actor_separation_m",
            "max_route_speed_mps",
            "hard_max_route_speed_mps",
            "max_acceleration_mps2",
            "hard_max_acceleration_mps2",
            "max_lateral_acceleration_mps2",
            "hard_max_lateral_acceleration_mps2",
            "collision_weight",
            "speed_weight",
            "acceleration_weight",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"adam_route.{name} must be positive")
            object.__setattr__(self, name, value)
        for soft, hard in (
            ("max_route_speed_mps", "hard_max_route_speed_mps"),
            ("max_acceleration_mps2", "hard_max_acceleration_mps2"),
            ("max_lateral_acceleration_mps2", "hard_max_lateral_acceleration_mps2"),
        ):
            if getattr(self, hard) < getattr(self, soft):
                raise ValueError(f"adam_route.{hard} must be at least adam_route.{soft}")
        if self.seed_maximum_step_scale <= self.seed_minimum_step_scale:
            raise ValueError(
                "adam_route.seed_maximum_step_scale must exceed seed_minimum_step_scale"
            )
        value = float(self.seed_exploration_bonus)
        if not np.isfinite(value) or value < 0:
            raise ValueError("adam_route.seed_exploration_bonus must be non-negative")
        object.__setattr__(self, "seed_exploration_bonus", value)
        for name in ("blur_seconds",):
            values = tuple(float(value) for value in getattr(self, name))
            if not values or any(
                not np.isfinite(value) or value <= 0 for value in values
            ):
                raise ValueError(f"adam_route.{name} must be positive and non-empty")
            object.__setattr__(self, name, values)

    def trial_grid(self) -> tuple[float, ...]:
        """One entry per batched trial. Blur width is the only axis the sweep varies.

        Coverage used to be the other one and read exactly zero at every step of every
        trial across four consecutive runs: a gyration floor the seed already clears
        cannot ask an actor to go anywhere, so all four of its values gave bit-identical
        routes and half the contact sheet was a copy.
        """

        return tuple(self.blur_seconds)

    @property
    def spline_knots(self) -> int:
        """Control points for the seeding spline only; routes optimise every frame."""

        return max(4, round(self.total_frames / 30.0 * self.spline_controls_per_second))


@dataclass(frozen=True)
class AdamRoutePlan:
    trajectories_world: np.ndarray
    clearance_metres: np.ndarray
    layer: int
    component_area_m2: float
    start_cells: np.ndarray
    planning_mask: np.ndarray
    diagnostics: Mapping[str, Any]

    def to_document(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "planner": "adam",
            "trajectories_world": self.trajectories_world.tolist(),
            "clearance_metres": self.clearance_metres.tolist(),
            "layer": self.layer,
            "component_area_m2": self.component_area_m2,
            "start_cells": self.start_cells.tolist(),
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True)
class AdamRouteSweep:
    """One batched search across independent seeds and blur widths."""

    trials: tuple[AdamRoutePlan, ...]
    blur_seconds: tuple[float, ...]
    # Every sampled step, every term, every trial. The progress log keeps only the batch
    # mean and overwrites its own line, so a descent could only ever be read as a shape
    # after the fact rather than measured.
    loss_history: tuple[Mapping[str, Any], ...] = ()

    @property
    def best_plan(self) -> AdamRoutePlan | None:
        valid = [trial for trial in self.trials if trial.diagnostics["valid"]]
        if not valid:
            return None
        return min(
            valid, key=lambda trial: float(trial.diagnostics["objective"]["loss"])
        )

    def to_document(self) -> dict[str, Any]:
        best = self.best_plan
        return {
            "schema_version": 2,
            "planner": "adam_blur_sweep",
            "loss_history": [dict(entry) for entry in self.loss_history],
            "blur_seconds": sorted(set(self.blur_seconds)),
            "best_trial": None if best is None else best.diagnostics["trial"],
            "trials": [
                {
                    "artifact_dir": trial_directory(trial.diagnostics),
                    "trial": trial.diagnostics["trial"],
                    "seed_index": trial.diagnostics["seed_index"],
                    "attempt_seed": trial.diagnostics["attempt_seed"],
                    "blur_seconds": trial.diagnostics["blur_seconds"],
                    "valid": trial.diagnostics["valid"],
                    "objective": trial.diagnostics["objective"],
                    "audit": {
                        "minimum_static_clearance_m": trial.diagnostics[
                            "minimum_static_clearance_m"
                        ],
                        "minimum_actor_separation_m": trial.diagnostics[
                            "minimum_actor_separation_m"
                        ],
                        "maximum_speed_mps": trial.diagnostics["maximum_speed_mps"],
                        "maximum_along_acceleration_mps2": trial.diagnostics[
                            "maximum_along_acceleration_mps2"
                        ],
                        "maximum_lateral_acceleration_mps2": trial.diagnostics[
                            "maximum_lateral_acceleration_mps2"
                        ],
                        "motion_valid": trial.diagnostics["motion_valid"],
                        "hard_max_route_speed_mps": trial.diagnostics[
                            "hard_max_route_speed_mps"
                        ],
                        "hard_max_acceleration_mps2": trial.diagnostics[
                            "hard_max_acceleration_mps2"
                        ],
                        "hard_max_lateral_acceleration_mps2": trial.diagnostics[
                            "hard_max_lateral_acceleration_mps2"
                        ],
                    },
                }
                for trial in self.trials
            ],
        }


def trial_directory(diagnostics: Mapping[str, Any]) -> str:
    """Stable per-trial artifact directory, named for what the trial actually varies."""

    return (
        f"optimizer_sweep/seed-{int(diagnostics['seed_index']):02d}/"
        f"blur-{diagnostics['blur_seconds']:g}"
    )
