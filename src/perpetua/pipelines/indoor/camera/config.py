"""Configuration for the indoor SDF-Adam camera stage."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CameraPlannerConfig:
    start_frame: int = 1
    end_frame: int = 60
    view_count: int = 4
    fps: float = 30.0
    seed: int = 0
    lens_mm: float = 50.0
    sensor_width_mm: float = 36.0
    image_width: int = 1920
    image_height: int = 1080
    min_clearance: float = 0.20
    edge_sample_spacing: float = 0.25
    clearance_query_distance: float = 10.0
    preferred_max_actor_distance: float = 6.0
    target_pairwise_angle_degrees: float = 45.0
    spline_knots: int = 6
    seed_radius_range: tuple[float, float] = (1.25, 9.0)
    pitch_limit_degrees: float = 70.0
    roll_limit_degrees: float = 25.0
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        for name in (
            "start_frame",
            "end_frame",
            "view_count",
            "seed",
            "image_width",
            "image_height",
            "spline_knots",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value:
                raise TypeError(f"{name} must be an integer")
            object.__setattr__(self, name, int(value))
        if self.end_frame < self.start_frame:
            raise ValueError("end_frame must not precede start_frame")
        if self.view_count < 1:
            raise ValueError("view_count must be positive")
        if self.spline_knots < 4:
            raise ValueError("spline_knots must be at least 4")
        for name in (
            "fps",
            "lens_mm",
            "sensor_width_mm",
            "min_clearance",
            "edge_sample_spacing",
            "clearance_query_distance",
            "preferred_max_actor_distance",
            "target_pairwise_angle_degrees",
            "pitch_limit_degrees",
            "roll_limit_degrees",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if self.target_pairwise_angle_degrees > 180:
            raise ValueError("target_pairwise_angle_degrees exceeds 180 degrees")
        if self.pitch_limit_degrees >= 90:
            raise ValueError("pitch_limit_degrees must be below 90 degrees")
        low, high = (float(value) for value in self.seed_radius_range)
        if not low < high:
            raise ValueError("seed_radius_range must be increasing")
        object.__setattr__(self, "seed_radius_range", (low, high))
        if not self.device.startswith("cuda:"):
            raise ValueError("camera optimization requires a CUDA device")

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame + 1

    @property
    def resolution(self) -> tuple[int, int]:
        return self.image_width, self.image_height


@dataclass(frozen=True)
class SingleRoomSDFAdamConfig:
    voxel_size_metres: float = 0.08
    iterations: int = 320
    seed_batch_size: int = 16
    learning_rate: float = 0.035
    clearance_metres: float = 0.20
    clearance_norm_order: float = 4.0
    sdf_clearance_calibration_metres: float = 0.30
    shot_weight: float = 1.0
    motion_weight: float = 1.0
    diversity_weight: float = 0.35
    clearance_weight: float = 12.0
    # Keep the assigned actor within the safe frame without pulling it to the centre.
    aim_weight: float = 2.0
    aim_safe_frame_margin: float = 0.05
    motion_translation_weight: float = 4.0
    motion_rotation_weight: float = 0.5
    motion_direction_change_weight: float = 3.0
    motion_footprint_weight: float = 4.0
    motion_revisit_weight: float = 20.0
    motion_density_weight: float = 20.0
    roll_level_weight: float = 4.0
    roll_smoothness_weight: float = 2.0
    actor_clearance_metres: float = 0.50
    actor_clearance_scale_metres: float = 0.10
    actor_clearance_weight: float = 12.0
    target_coverage: float = 0.85
    focused_actor_min_distance_metres: float = 1.25
    focused_actor_max_distance_metres: float = 6.0
    focused_actor_distance_scale_metres: float = 1.0
    minimum_translation_energy: float = 0.35
    minimum_rotation_energy: float = 0.02
    minimum_direction_change: float = 0.15
    target_spatial_footprint_metres: float = 1.25
    minimum_revisit_separation_metres: float = 0.80
    density_radius_metres: float = 1.50
    roll_soft_limit_degrees: float = 2.0
    roll_rate_scale_degrees_per_second: float = 8.0
    revisit_sample_seconds: float = 0.5
    revisit_exclusion_seconds: float = 2.0
    temporal_blur_seconds: float = 1.0
    direction_lag_seconds: float = 1.0
    translation_scale: float = 1.0
    rotation_scale: float = 1.0
    hinge_temperature: float = 0.03
    crop_temperature: float = 0.02
    front_temperature_metres: float = 0.05
    seed_candidate_count: int = 4096
    seed_bearing_bin_count: int = 16
    seed_speed_metres_per_second: float = 0.60
    seed_minimum_step_scale: float = 0.50
    seed_maximum_step_scale: float = 1.50
    seed_navigation_samples_per_cell: float = 4.0
    seed_rotation_scale_degrees: float = 8.0

    def __post_init__(self) -> None:
        for name in (
            "voxel_size_metres",
            "learning_rate",
            "clearance_metres",
            "clearance_norm_order",
            "shot_weight",
            "motion_weight",
            "diversity_weight",
            "clearance_weight",
            "aim_weight",
            "motion_translation_weight",
            "motion_rotation_weight",
            "motion_direction_change_weight",
            "motion_footprint_weight",
            "motion_revisit_weight",
            "motion_density_weight",
            "roll_level_weight",
            "roll_smoothness_weight",
            "actor_clearance_metres",
            "actor_clearance_scale_metres",
            "actor_clearance_weight",
            "target_coverage",
            "focused_actor_min_distance_metres",
            "focused_actor_max_distance_metres",
            "focused_actor_distance_scale_metres",
            "minimum_translation_energy",
            "minimum_rotation_energy",
            "minimum_direction_change",
            "target_spatial_footprint_metres",
            "minimum_revisit_separation_metres",
            "density_radius_metres",
            "roll_soft_limit_degrees",
            "roll_rate_scale_degrees_per_second",
            "revisit_sample_seconds",
            "revisit_exclusion_seconds",
            "temporal_blur_seconds",
            "direction_lag_seconds",
            "translation_scale",
            "rotation_scale",
            "hinge_temperature",
            "crop_temperature",
            "front_temperature_metres",
            "seed_speed_metres_per_second",
            "seed_minimum_step_scale",
            "seed_maximum_step_scale",
            "seed_navigation_samples_per_cell",
            "seed_rotation_scale_degrees",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        calibration = float(self.sdf_clearance_calibration_metres)
        if not math.isfinite(calibration) or calibration < 0:
            raise ValueError(
                "sdf_clearance_calibration_metres must be nonnegative"
            )
        object.__setattr__(
            self,
            "sdf_clearance_calibration_metres",
            calibration,
        )
        aim_margin = float(self.aim_safe_frame_margin)
        if not math.isfinite(aim_margin) or not 0.0 <= aim_margin < 0.5:
            raise ValueError("aim_safe_frame_margin must be in [0, 0.5)")
        object.__setattr__(self, "aim_safe_frame_margin", aim_margin)
        if int(self.iterations) != self.iterations or self.iterations <= 0:
            raise ValueError("iterations must be a positive integer")
        object.__setattr__(self, "iterations", int(self.iterations))
        for name in (
            "seed_batch_size",
            "seed_candidate_count",
            "seed_bearing_bin_count",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if self.seed_maximum_step_scale <= self.seed_minimum_step_scale:
            raise ValueError(
                "seed_maximum_step_scale must exceed seed_minimum_step_scale"
            )
        if not (
            self.focused_actor_min_distance_metres
            < self.focused_actor_max_distance_metres
        ):
            raise ValueError(
                "focused_actor_min_distance_metres must be below "
                "focused_actor_max_distance_metres"
            )


_DERIVED_FIELDS = {"start_frame", "end_frame", "fps", "view_count"}
_FIELDS = {field.name for field in fields(CameraPlannerConfig)}


def _strict(table: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ValueError(f"unknown {label} setting(s): {', '.join(unknown)}")


def load_camera_planner_config(
    table: dict[str, Any],
    base: Path,
    *,
    start_frame: int,
    end_frame: int,
    fps: float,
    view_count: int,
    seed: int,
) -> CameraPlannerConfig:
    """Merge required shared defaults with run overrides and pipeline values."""

    _strict(table, _FIELDS | {"defaults_file"}, "camera")
    defaults_value = table.pop("defaults_file", None)
    if not isinstance(defaults_value, str) or not defaults_value:
        raise ValueError("camera.defaults_file must be a path string")
    defaults_path = Path(defaults_value).expanduser()
    if not defaults_path.is_absolute():
        defaults_path = base / defaults_path
    defaults_path = defaults_path.resolve(strict=True)
    defaults = tomllib.loads(defaults_path.read_text(encoding="utf-8"))
    if not isinstance(defaults, dict):
        raise ValueError("camera defaults must be a TOML document")
    _strict(defaults, _FIELDS, "camera defaults")

    values = dict(defaults)
    values.update(table)
    for name in _DERIVED_FIELDS | {"seed"}:
        values.pop(name, None)
    return CameraPlannerConfig(
        **values,
        start_frame=start_frame,
        end_frame=end_frame,
        fps=fps,
        view_count=view_count,
        seed=int(table.get("seed", seed)),
    )


__all__ = [
    "CameraPlannerConfig",
    "SingleRoomSDFAdamConfig",
    "load_camera_planner_config",
]
