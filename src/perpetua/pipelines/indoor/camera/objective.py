"""Differentiable SDF-Adam camera objective."""

from __future__ import annotations

from typing import Any

import numpy as np

from perpetua.pipelines.shared.trajectory_filter import temporal_blur

from .config import CameraPlannerConfig, SingleRoomSDFAdamConfig
from .sdf import SingleRoomSDF


def _hinge(torch: Any, values: Any, temperature: float) -> Any:
    return temperature * torch.nn.functional.softplus(values / temperature)


def _smooth_max(torch: Any, values: Any, temperature: float, dim: int) -> Any:
    return temperature * (
        torch.logsumexp(values / temperature, dim=dim)
        - np.log(values.shape[dim])
    )


def _smooth_min(torch: Any, values: Any, temperature: float, dim: int) -> Any:
    return -_smooth_max(torch, -values, temperature, dim)


def _stable_power_norm(
    torch: Any,
    values: Any,
    *,
    order: float,
    dim: int,
) -> Any:
    scale = values.amax(dim=dim, keepdim=True).detach()
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    result = safe_scale.squeeze(dim) * torch.linalg.vector_norm(
        values / safe_scale,
        ord=order,
        dim=dim,
    )
    return torch.where(scale.squeeze(dim) > 0.0, result, torch.zeros_like(result))


def _camera_geometry(
    torch: Any,
    poses: Any,
    bounds_min: Any,
    bounds_max: Any,
    planner: CameraPlannerConfig,
    config: SingleRoomSDFAdamConfig,
) -> dict[str, Any]:
    positions = poses[..., :3]
    yaw = poses[..., 3]
    pitch_limit = np.deg2rad(planner.pitch_limit_degrees)
    roll_limit = np.deg2rad(planner.roll_limit_degrees)
    pitch = torch.clamp(poses[..., 4], -pitch_limit, pitch_limit)
    rolls = torch.clamp(poses[..., 5], -roll_limit, roll_limit)

    horizontal = torch.cos(pitch)
    forward = torch.stack(
        (horizontal * torch.cos(yaw), horizontal * torch.sin(yaw), torch.sin(pitch)),
        dim=-1,
    )
    up = torch.zeros_like(forward)
    up[..., 2] = 1.0
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, up), dim=-1)
    down = torch.linalg.cross(forward, right)
    cosine = torch.cos(rolls)[..., None]
    sine = torch.sin(rolls)[..., None]
    rolled_right = cosine * right + sine * down
    rolled_down = -sine * right + cosine * down

    bits = torch.tensor(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
        ),
        device=positions.device,
        dtype=positions.dtype,
    )
    corners = bounds_min[..., None, :] + bits * (
        bounds_max - bounds_min
    )[..., None, :]
    offsets = corners - positions[..., None, :]
    depth = (offsets * forward[..., None, :]).sum(dim=-1)
    depth_floor = 1.0e-3
    safe_depth = depth_floor + _hinge(
        torch,
        depth - depth_floor,
        config.front_temperature_metres,
    )
    focal = planner.lens_mm * planner.image_width / planner.sensor_width_mm
    projected_u = (
        focal
        * (offsets * rolled_right[..., None, :]).sum(dim=-1)
        / safe_depth
        / planner.image_width
        + 0.5
    )
    projected_v = (
        focal
        * (offsets * rolled_down[..., None, :]).sum(dim=-1)
        / safe_depth
        / planner.image_height
        + 0.5
    )
    crop = (
        _hinge(torch, -projected_u, config.hinge_temperature)
        + _hinge(torch, projected_u - 1.0, config.hinge_temperature)
        + _hinge(torch, -projected_v, config.hinge_temperature)
        + _hinge(torch, projected_v - 1.0, config.hinge_temperature)
    ).mean(dim=-1)
    front_depth = _smooth_min(
        torch,
        depth,
        config.front_temperature_metres,
        dim=-1,
    )
    front = torch.sigmoid(front_depth / config.front_temperature_metres)
    in_frame = torch.exp(-crop / config.crop_temperature) * front
    return {
        "positions": positions,
        "forward": forward,
        "right": rolled_right,
        "down": rolled_down,
        "rolls": rolls,
        "crop": crop,
        "in_frame": in_frame,
        "actor_centers": (bounds_min + bounds_max) * 0.5,
    }


def _sample_sdf(functional: Any, field: Any, points: Any, sdf: SingleRoomSDF) -> Any:
    size = points.new_tensor(
        (field.shape[-1] - 1, field.shape[-2] - 1, field.shape[-3] - 1)
    )
    local = (points - points.new_tensor(sdf.origin)) / sdf.voxel_size
    grid = 2.0 * local / size - 1.0
    sampled = functional.grid_sample(
        field,
        grid.reshape(1, -1, 1, 1, 3),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.reshape(points.shape[:-1])


def _actor_clearance_component(
    torch: Any,
    positions: Any,
    all_bounds_min: Any,
    all_bounds_max: Any,
    config: SingleRoomSDFAdamConfig,
) -> Any:
    lower = all_bounds_min.permute(1, 0, 2)[None, None]
    upper = all_bounds_max.permute(1, 0, 2)[None, None]
    point = positions[..., None, :]
    distance = (
        torch.relu(lower - point).square().sum(dim=-1)
        + torch.relu(point - upper).square().sum(dim=-1)
        + 1.0e-12
    ).sqrt()
    deficit = config.actor_clearance_metres - distance
    violation = _hinge(
        torch,
        deficit / config.actor_clearance_scale_metres,
        config.hinge_temperature,
    ).flatten(start_dim=1)
    return _stable_power_norm(
        torch,
        violation,
        order=config.clearance_norm_order,
        dim=1,
    ).square()


def _population_objective(
    torch: Any,
    functional: Any,
    poses: Any,
    bounds_min: Any,
    bounds_max: Any,
    field: Any,
    sdf: SingleRoomSDF,
    planner: CameraPlannerConfig,
    config: SingleRoomSDFAdamConfig,
    *,
    all_bounds_min: Any,
    all_bounds_max: Any,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    if poses.ndim != 4:
        raise ValueError(
            "camera population poses must have shape (candidates, views, frames, 6)"
        )
    candidate_count, view_count, frame_count, channels = poses.shape
    expected_bounds_shape = (candidate_count, view_count, frame_count, 3)
    if (
        bounds_min.shape != expected_bounds_shape
        or bounds_max.shape != expected_bounds_shape
    ):
        raise ValueError(
            "focused actor bounds must have shape "
            "(candidates, views, frames, 3)"
        )
    trajectory_poses = temporal_blur(
        torch,
        functional,
        poses.reshape(candidate_count * view_count, frame_count, channels),
        fps=planner.fps,
        seconds=config.temporal_blur_seconds,
    ).reshape_as(poses)
    geometry = _camera_geometry(
        torch,
        trajectory_poses,
        bounds_min,
        bounds_max,
        planner,
        config,
    )
    positions = geometry["positions"]
    translation_velocity = (
        positions[:, :, 1:] - positions[:, :, :-1]
    ) * planner.fps
    rotation_velocity = (
        trajectory_poses[:, :, 1:, 3:5] - trajectory_poses[:, :, :-1, 3:5]
    ) * planner.fps
    translation_energy = translation_velocity.square().sum(dim=-1).mean(dim=2)
    rotation_energy = rotation_velocity.square().sum(dim=-1).mean(dim=2)
    rolls = geometry["rolls"]
    roll_soft_limit = np.deg2rad(config.roll_soft_limit_degrees)
    roll_level = (
        _hinge(
            torch,
            rolls.abs() - roll_soft_limit,
            config.hinge_temperature,
        )
        / roll_soft_limit
    ).square().mean(dim=(1, 2))
    roll_rate = (rolls[:, :, 1:] - rolls[:, :, :-1]) * planner.fps
    roll_smoothness = (
        roll_rate / np.deg2rad(config.roll_rate_scale_degrees_per_second)
    ).square().mean(dim=(1, 2))
    epsilon = 1.0e-6
    spatial_footprint = (
        (positions - positions.mean(dim=2, keepdim=True))
        .square()
        .sum(dim=-1)
        .mean(dim=2)
        .add(epsilon * epsilon)
        .sqrt()
    )
    combined_motion = torch.cat(
        (
            translation_velocity / config.translation_scale,
            rotation_velocity / config.rotation_scale,
        ),
        dim=-1,
    )
    motion_norm = (
        combined_motion.square().sum(dim=-1) + epsilon * epsilon
    ).sqrt()
    motion_direction = combined_motion / motion_norm[..., None]
    activity = (motion_norm - epsilon) / (motion_norm + epsilon)
    lag = min(
        max(1, int(round(config.direction_lag_seconds * planner.fps))),
        combined_motion.shape[2] - 1,
    )
    turn = (
        1.0
        - (
            motion_direction[:, :, lag:]
            * motion_direction[:, :, :-lag]
        ).sum(dim=-1)
    ).clamp_min(0.0)
    mean_turn = (
        turn
        * activity[:, :, lag:]
        * activity[:, :, :-lag]
    ).mean(dim=2)

    shot_coverage = _hinge(
        torch,
        1.0 - geometry["in_frame"].mean(dim=(1, 2)) / config.target_coverage,
        config.hinge_temperature,
    )
    to_actor = (bounds_min + bounds_max) * 0.5 - geometry["positions"]
    actor_distance = torch.linalg.vector_norm(to_actor, dim=-1).clamp_min(1e-6)
    actor_depth = (geometry["forward"] * to_actor).sum(dim=-1)
    focal = planner.lens_mm * planner.image_width / planner.sensor_width_mm
    actor_x = (
        focal
        * (geometry["right"] * to_actor).sum(dim=-1)
        / planner.image_width
    )
    actor_y = (
        focal
        * (geometry["down"] * to_actor).sum(dim=-1)
        / planner.image_height
    )
    safe_half_extent = 0.5 - config.aim_safe_frame_margin
    aim = (
        torch.relu(actor_x.abs() - safe_half_extent * actor_depth)
        + torch.relu(actor_y.abs() - safe_half_extent * actor_depth)
    ).div(actor_distance).mean(dim=(1, 2))
    focused_actor_distance = (
        _hinge(
            torch,
            (
                config.focused_actor_min_distance_metres - actor_distance
            )
            / config.focused_actor_distance_scale_metres,
            config.hinge_temperature,
        )
        + _hinge(
            torch,
            (
                actor_distance - config.focused_actor_max_distance_metres
            )
            / config.focused_actor_distance_scale_metres,
            config.hinge_temperature,
        )
    ).mean(dim=(1, 2))
    motion_translation = _hinge(
        torch,
        1.0 - translation_energy / config.minimum_translation_energy,
        config.hinge_temperature,
    ).mean(dim=1)
    motion_rotation = _hinge(
        torch,
        1.0 - rotation_energy / config.minimum_rotation_energy,
        config.hinge_temperature,
    ).mean(dim=1)
    motion_direction_change = _hinge(
        torch,
        1.0 - mean_turn / config.minimum_direction_change,
        config.hinge_temperature,
    ).mean(dim=1)
    motion_footprint = _hinge(
        torch,
        1.0 - spatial_footprint / config.target_spatial_footprint_metres,
        config.hinge_temperature,
    ).mean(dim=1)
    revisit_stride = max(1, int(round(config.revisit_sample_seconds * planner.fps)))
    revisit_positions = positions[:, :, ::revisit_stride]
    revisit_exclusion = max(
        1,
        int(
            round(
                config.revisit_exclusion_seconds
                * planner.fps
                / revisit_stride
            )
        ),
    )
    revisit_indices = torch.arange(
        revisit_positions.shape[2], device=positions.device
    )
    revisit_mask = (
        (revisit_indices[:, None] - revisit_indices[None]).abs()
        >= revisit_exclusion
    )
    if bool(revisit_mask.any()):
        revisit_distances = torch.cdist(revisit_positions, revisit_positions)
        revisit_penalties = _hinge(
            torch,
            1.0
            - revisit_distances / config.minimum_revisit_separation_metres,
            config.hinge_temperature,
        )
        expanded_mask = revisit_mask[None, None].expand_as(revisit_penalties)
        denominator = expanded_mask.sum(dim=(1, 2, 3)).clamp_min(1)
        motion_revisit = (revisit_penalties * expanded_mask).sum(
            dim=(1, 2, 3)
        ) / denominator
        density_kernel = torch.exp(
            -0.5 * (revisit_distances / config.density_radius_metres).square()
        )
        motion_density = (density_kernel * expanded_mask).sum(
            dim=(1, 2, 3)
        ) / denominator
    else:
        motion_revisit = positions.new_zeros(candidate_count)
        motion_density = positions.new_zeros(candidate_count)

    view_directions = geometry["actor_centers"] - positions
    view_directions = view_directions / (
        view_directions.square().sum(dim=-1, keepdim=True)
        + epsilon * epsilon
    ).sqrt()
    pair_similarities = torch.stack(
        [
            (
                view_directions[:, left]
                * view_directions[:, right]
            ).sum(dim=-1).mean(dim=1)
            for left in range(planner.view_count)
            for right in range(left + 1, planner.view_count)
        ],
        dim=1,
    )
    diversity = _hinge(
        torch,
        (
            pair_similarities
            - np.cos(np.deg2rad(planner.target_pairwise_angle_degrees))
        )
        / (1.0 - np.cos(np.deg2rad(planner.target_pairwise_angle_degrees))),
        config.hinge_temperature,
    ).mean(dim=1)

    sdf_values = (
        _sample_sdf(functional, field, positions, sdf)
        - config.sdf_clearance_calibration_metres
    )
    clearance_deficit = config.clearance_metres - sdf_values
    clearance_violation = _hinge(
        torch,
        clearance_deficit / config.clearance_metres,
        config.hinge_temperature,
    ).flatten(start_dim=1)
    clearance = _stable_power_norm(
        torch,
        clearance_violation,
        order=config.clearance_norm_order,
        dim=1,
    ).square()
    actor_clearance = _actor_clearance_component(
        torch,
        positions,
        all_bounds_min,
        all_bounds_max,
        config,
    )
    components = {
        "shot": shot_coverage + focused_actor_distance,
        "shot_coverage": shot_coverage,
        "focused_actor_distance": focused_actor_distance,
        "motion": (
            config.motion_translation_weight * motion_translation
            + config.motion_rotation_weight * motion_rotation
            + config.motion_direction_change_weight * motion_direction_change
            + config.motion_footprint_weight * motion_footprint
            + config.motion_revisit_weight * motion_revisit
            + config.motion_density_weight * motion_density
            + config.roll_level_weight * roll_level
            + config.roll_smoothness_weight * roll_smoothness
        ),
        "motion_translation": motion_translation,
        "motion_rotation": motion_rotation,
        "motion_direction_change": motion_direction_change,
        "motion_footprint": motion_footprint,
        "motion_revisit": motion_revisit,
        "motion_density": motion_density,
        "roll_level": roll_level,
        "roll_smoothness": roll_smoothness,
        "diversity": diversity,
        "clearance": clearance,
        "actor_clearance": actor_clearance,
        "aim": aim,
    }
    total = (
        config.shot_weight * components["shot"]
        + config.motion_weight * components["motion"]
        + config.diversity_weight * components["diversity"]
        + config.clearance_weight * components["clearance"]
        + config.actor_clearance_weight * components["actor_clearance"]
        + config.aim_weight * components["aim"]
    )
    return total, components, {
        **geometry,
        "sdf_values": sdf_values,
        "spatial_footprint_metres": spatial_footprint,
    }


def _objective(
    torch: Any,
    functional: Any,
    poses: Any,
    bounds_min: Any,
    bounds_max: Any,
    field: Any,
    sdf: SingleRoomSDF,
    planner: CameraPlannerConfig,
    config: SingleRoomSDFAdamConfig,
    *,
    all_bounds_min: Any,
    all_bounds_max: Any,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Score one legacy camera candidate without exposing the population axis."""

    totals, components, geometry = _population_objective(
        torch,
        functional,
        poses[None],
        bounds_min[None],
        bounds_max[None],
        field,
        sdf,
        planner,
        config,
        all_bounds_min=all_bounds_min,
        all_bounds_max=all_bounds_max,
    )
    return (
        totals[0],
        {name: value[0] for name, value in components.items()},
        {name: value[0] for name, value in geometry.items()},
    )
