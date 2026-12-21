"""Batched Adam optimization of dense indoor actor routes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from perpetua.pipelines.indoor.route_types import AdamRouteConfig
from perpetua.pipelines.indoor.sdf_barrier import (
    barrier,
    preference,
    shortfall,
)
from perpetua.pipelines.shared.trajectory_filter import temporal_blur


def _torch(device: str) -> tuple[Any, Any]:
    """Import torch and check the requested device is real.

    The device used to be hardcoded to CUDA, which is right for a pipeline run and wrong
    for iterating on the objective: nothing here needs a GPU, and the unit tests have
    always exercised the same code on CPU. Blender builds the navigation grid, not torch.
    """

    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError("Adam indoor route planning requires PyTorch") from exc
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Adam indoor route planning asked for CUDA, which is absent")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Adam indoor route planning asked for MPS, which is absent")
    return torch, functional

@dataclass(frozen=True)
class _ObjectiveInputs:
    """Per-scene tensors and bounds that every optimiser step reuses."""

    region_field: Any
    origin: Any
    extent: Any
    domain_margin_m: float
    separation_target_m: float
    upper: Any
    acceleration_weight: Any
    blur_seconds: tuple[float, ...]


def _trial_value(value: Any, trials: int, dimensions: int) -> Any:
    """Add explicit trial axes when an objective input varies by trial."""

    ndim = getattr(value, "ndim", 0)
    if ndim == 0 or (dimensions == 2 and ndim == 1):
        return value
    if dimensions == 1 and ndim == 1 and value.shape[0] == trials:
        return value[:, None, None]
    if dimensions == 2 and ndim == 2 and value.shape == (trials, 2):
        return value[:, None, None, :]
    raise ValueError("objective input does not match the trial batch")


def _blur_trials(
    torch: Any,
    functional: Any,
    positions: Any,
    blur_seconds: tuple[float, ...],
    frames_per_second: float,
) -> Any:
    """Blur each trial by its own width, in one pass per distinct width.

    A single grouped convolution cannot carry a different kernel per trial, and the sweep
    varies the width across trials, so trials sharing a width are blurred together.
    """

    trials, actors, frames, _ = positions.shape
    blurred = [
        temporal_blur(
            torch,
            functional,
            positions[
                [trial for trial in range(trials) if blur_seconds[trial] == width]
            ].reshape(-1, frames, 2),
            fps=frames_per_second,
            seconds=width,
        )
        for width in sorted(set(blur_seconds))
    ]
    order = [
        trial
        for width in sorted(set(blur_seconds))
        for trial in range(trials)
        if blur_seconds[trial] == width
    ]
    restored = torch.cat(blurred, dim=0).reshape(trials, actors, frames, 2)
    return restored[[order.index(trial) for trial in range(trials)]]


def _route_objective(
    torch: Any,
    functional: Any,
    positions: Any,
    inputs: _ObjectiveInputs,
    config: AdamRouteConfig,
    frames_per_second: float,
) -> tuple[Any, dict[str, Any], Any]:
    """Score a batch of candidate routes, and return the route that was scored.

    Every bound here is a distance in metres and every term is the same ``barrier`` on how
    far past it the route goes, so there is one mechanism and one unit in the whole
    descent. Speed and acceleration are per-frame displacement and per-frame curvature
    rather than m/s and m/s^2: the ``fps`` and ``fps^2`` conversions are what put those
    terms nine hundred times above the positional ones and left the weights inert.

    Nothing is enforced outside the objective. A route that walks too fast pays for it in
    the same currency as one that walks through a wall, and the optimiser trades them.

    ``positions`` are the raw parameters and are never scored directly. Adam steps every
    one of them by about ``lr`` per iteration however small its gradient, and one frame is
    one parameter, so the raw route carries ``lr`` metres of injected curvature - nine
    metres per second squared at the production learning rate, against a two metre bound.
    Blurring first removes those frequencies from the score and the gradient together, and
    the blurred route is what the caller audits and exports, exactly as both camera
    planners do. See ``pipelines/shared/trajectory_filter``.

    ``positions`` is ``(trials, actors, frames, 2)``. Trials share the scene and the hard
    bounds but carry their own blur width, and their
    parameters are disjoint, so one backward pass optimises the whole sweep without the
    gradients mixing.
    """

    trials, actors, frames, _ = positions.shape
    positions = _blur_trials(
        torch, functional, positions, inputs.blur_seconds, frames_per_second
    )
    origin = _trial_value(inputs.origin, trials, 2)
    extent = _trial_value(inputs.extent, trials, 2)
    normalized_trials = (positions - origin) / extent
    normalized = normalized_trials.reshape(trials * actors, frames, 2)
    query = normalized.mul(2.0).sub(1.0).reshape(trials * actors, frames, 1, 2)
    region_fields = inputs.region_field
    if region_fields.shape[0] == 1:
        region_fields = region_fields.expand(trials, -1, -1, -1)
    elif region_fields.shape[0] != trials:
        raise ValueError("region_field must contain one field or one per trial")
    signed_distance = (
        functional.grid_sample(
            region_fields.repeat_interleave(actors, dim=0),
            query,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        .squeeze(1)
        .squeeze(-1)
        .reshape(trials, actors, frames)
    )

    # Hard rule: stay on legal floor. Border sampling holds the edge value rather than
    # reading zero, which a signed field would report as "exactly on the boundary" and
    # make leaving the grid cheaper than clipping a wall.
    # Border sampling holds the edge value rather than reading zero, which a signed
    # field would report as "exactly on the boundary" and make leaving the grid cheaper
    # than clipping a wall. It is also flat out there, so the distance past the edge has
    # to enter the deficit itself or a route that escapes has nothing pulling it home.
    outside = torch.linalg.vector_norm(
        (normalized_trials - normalized_trials.clamp(0.0, 1.0)) * extent,
        dim=-1,
    )
    # Hard rule, and the two halves are kept apart: how far inside the margin a route
    # sits is bounded by the margin, while how far off the grid it has wandered is not.
    # Summing them made a route that had left the map indistinguishable from one hugging
    # a wall, because both simply saturated.
    domain_margin = _trial_value(inputs.domain_margin_m, trials, 1)
    static_cost = barrier(
        torch,
        torch.maximum(
            shortfall(domain_margin - signed_distance, domain_margin),
            shortfall(outside, domain_margin),
        ),
        config.collision_weight,
        scale=config.barrier_scale,
        cap_efolds=config.barrier_cap_efolds,
    )

    # Hard rule: keep actors apart, at every frame and for every pair.
    distances = torch.linalg.vector_norm(
        positions[:, :, None] - positions[:, None, :], dim=-1
    )
    if actors == 1:
        separation_cost = torch.zeros_like(static_cost)
    else:
        separation_target = _trial_value(inputs.separation_target_m, trials, 1)
        separation_cost = barrier(
            torch,
            shortfall(
                separation_target - distances[:, inputs.upper],
                separation_target,
            ),
            config.collision_weight,
            scale=config.barrier_scale,
            cap_efolds=config.barrier_cap_efolds,
        )

    # Speed, as metres travelled between consecutive frames rather than m/s.
    max_step_m = config.max_route_speed_mps / frames_per_second
    step = positions[:, :, 1:] - positions[:, :, :-1]
    step_m = torch.linalg.vector_norm(step, dim=-1)
    speed_cost = preference(
        torch, shortfall(step_m - max_step_m, max_step_m), config.speed_weight
    )

    # Acceleration, split into the two limits it actually mixes. A scalar bound on the
    # magnitude cannot tell them apart, and the magnitude is dominated by turning: the
    # worst frame of the previous run read 6.70 m/s^2, of which 6.69 was turning and 0.24
    # was along the path. Eighty-two percent of over-limit frames were like that, so a
    # scalar bound spends itself fighting corners that are perfectly walkable.
    #
    #   along-path  is leg power - how hard a body can speed up or brake.
    #   lateral     is balance and friction - the sideways force that pulls the root
    #               through a corner. A constant bound is the physical one: it costs a
    #               pivot on the spot almost nothing, since v^2/r vanishes with speed,
    #               and forbids a fast tight turn, which is the way a walker works.
    acceleration = (
        positions[:, :, 2:] - 2.0 * positions[:, :, 1:-1] + positions[:, :, :-2]
    )
    # Heading over the same frames the second difference spans. A near-stationary frame
    # has no meaningful heading, but it needs none: the turning bound goes to zero with
    # speed, so a standing actor simply may not swing round.
    leading = step[:, :, :-1]
    heading = leading / torch.linalg.vector_norm(
        leading, dim=-1, keepdim=True
    ).clamp_min(1e-9)
    along_m = (acceleration * heading).sum(dim=-1).abs()
    # Clamped above zero, not at it: a frame accelerating purely along its heading leaves
    # nothing under the root, and sqrt has an infinite derivative there, so one such frame
    # turns the whole batch to NaN.
    lateral_m = (
        (torch.linalg.vector_norm(acceleration, dim=-1).square() - along_m.square())
        .clamp_min(1e-12)
        .sqrt()
    )

    max_along_m = config.max_acceleration_mps2 / frames_per_second**2
    max_lateral_m = config.max_lateral_acceleration_mps2 / frames_per_second**2
    acceleration_cost = preference(
        torch, shortfall(along_m - max_along_m, max_along_m), inputs.acceleration_weight
    ) + preference(
        torch,
        shortfall(lateral_m - max_lateral_m, max_lateral_m),
        inputs.acceleration_weight,
    )

    per_trial = static_cost + separation_cost + speed_cost + acceleration_cost
    return (
        per_trial.sum(),
        {
            "loss": per_trial,
            "static": static_cost,
            "separation": separation_cost,
            "speed": speed_cost,
            "acceleration": acceleration_cost,
        },
        positions,
    )


def optimize_route_seed_batch(
    seeds: np.ndarray,
    region_fields: np.ndarray,
    origins: np.ndarray,
    extents: np.ndarray,
    config: AdamRouteConfig,
    *,
    frames_per_second: float,
    domain_margin_m: float,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[Mapping[str, Any], ...]]:
    """Optimize same-shaped scene seeds in one independent Adam batch."""

    torch, functional = _torch(config.device)
    seeds = np.asarray(seeds, dtype=np.float32)
    region_fields = np.asarray(region_fields, dtype=np.float32)
    origins = np.asarray(origins, dtype=np.float32)
    extents = np.asarray(extents, dtype=np.float32)
    if seeds.ndim != 4 or seeds.shape[1:] != (
        config.actor_count,
        config.total_frames,
        2,
    ):
        raise ValueError("seeds must have shape (scenes, actors, frames, 2)")
    scenes = len(seeds)
    if region_fields.ndim != 3 or len(region_fields) != scenes:
        raise ValueError(
            "region_fields must contain one equally shaped field per scene"
        )
    if origins.shape != (scenes, 2) or extents.shape != (scenes, 2):
        raise ValueError("origins and extents must have shape (scenes, 2)")
    widths = config.trial_grid()
    trials_per_scene = len(widths)
    blur_seconds = tuple(width for _scene in range(scenes) for width in widths)
    parameters = torch.nn.Parameter(
        torch.as_tensor(seeds, device=config.device).repeat_interleave(
            trials_per_scene, dim=0
        )
    )
    repeated_fields = torch.as_tensor(
        np.repeat(region_fields, trials_per_scene, axis=0),
        dtype=torch.float32,
        device=config.device,
    )[:, None]
    repeated_origins = torch.as_tensor(
        np.repeat(origins, trials_per_scene, axis=0), device=config.device
    )
    repeated_extents = torch.as_tensor(
        np.repeat(extents, trials_per_scene, axis=0), device=config.device
    )
    trial_count = scenes * trials_per_scene
    inputs = _ObjectiveInputs(
        region_field=repeated_fields,
        origin=repeated_origins,
        extent=repeated_extents,
        domain_margin_m=torch.full(
            (trial_count,), domain_margin_m, device=config.device
        ),
        separation_target_m=torch.full(
            (trial_count,),
            config.actor_separation_m + config.max_route_speed_mps / frames_per_second,
            device=config.device,
        ),
        upper=torch.triu(
            torch.ones(
                (config.actor_count, config.actor_count),
                dtype=torch.bool,
                device=config.device,
            ),
            diagonal=1,
        ),
        acceleration_weight=config.acceleration_weight,
        blur_seconds=blur_seconds,
    )
    optimizer = torch.optim.Adam((parameters,), lr=config.learning_rate)
    history: list[Mapping[str, Any]] = []
    components: dict[str, Any] = {}
    for step in range(1, config.iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        total, components, _smoothed = _route_objective(
            torch,
            functional,
            parameters,
            inputs,
            config,
            frames_per_second,
        )
        total.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == config.iterations:
            values = {
                name: value.detach().cpu().numpy().reshape(scenes, trials_per_scene)
                for name, value in components.items()
            }
            history.append(
                {
                    "step": step,
                    **{name: value.tolist() for name, value in values.items()},
                }
            )
            if progress_callback is not None:
                progress_callback(
                    {
                        "kind": "route",
                        "phase": "batched Adam route optimization",
                        "completed": step,
                        "total": config.iterations,
                        "scene_count": scenes,
                        **{name: float(value.mean()) for name, value in values.items()},
                    }
                )
    with torch.no_grad():
        _total, components, smoothed = _route_objective(
            torch,
            functional,
            parameters,
            inputs,
            config,
            frames_per_second,
        )
    final_components = {
        name: value.detach().cpu().numpy().reshape(scenes, trials_per_scene)
        for name, value in components.items()
    }
    routes = (
        smoothed.cpu()
        .numpy()
        .reshape(
            scenes,
            trials_per_scene,
            config.actor_count,
            config.total_frames,
            2,
        )
    )
    return routes, final_components, tuple(history)

