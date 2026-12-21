"""CPU coverage for the batched route objective.

``_torch`` requires CUDA, but the objective does not, so a descent that only misbehaves
on a GPU is reproducible here in seconds.
"""

from itertools import cycle, islice

import numpy as np
import pytest
import torch

from perpetua.pipelines.indoor.route_optimizer import (
    _ObjectiveInputs,
    _route_objective,
)
from perpetua.pipelines.indoor.route_types import AdamRouteConfig
from perpetua.pipelines.indoor.sdf_barrier import (
    audit_rounding_margin,
    signed_region_field,
)

CELL = 0.1
FPS = 30.0
SIZE = 60


def _region() -> np.ndarray:
    region = np.zeros((SIZE, SIZE), dtype=bool)
    region[6:-6, 6:-6] = True
    return region


def _config(**overrides: object) -> AdamRouteConfig:
    base = {
        "actor_count": 2,
        "total_frames": 60,
        "iterations": 10,
        "blur_seconds": (0.25, 0.5, 0.75, 1.0),
    }
    return AdamRouteConfig(**{**base, **overrides})


def _inputs(
    config: AdamRouteConfig, trials: int = 4, **overrides: object
) -> _ObjectiveInputs:
    # One blur width per trial. The sweep grid is exactly the blur widths now, so a test
    # that batches a different number of trials has to say so.
    blur = tuple(islice(cycle(config.trial_grid()), trials))
    values = {
        "region_field": torch.as_tensor(
            signed_region_field(_region(), CELL), dtype=torch.float32
        )[None, None],
        "origin": torch.zeros(2),
        "extent": torch.as_tensor(CELL * np.asarray((SIZE - 1, SIZE - 1), dtype=np.float32)),
        "domain_margin_m": audit_rounding_margin(CELL),
        "separation_target_m": config.actor_separation_m + config.max_route_speed_mps / FPS,
        "upper": torch.triu(
            torch.ones((config.actor_count, config.actor_count), dtype=torch.bool), diagonal=1
        ),
        "acceleration_weight": config.acceleration_weight,
        "blur_seconds": blur,
    }
    return _ObjectiveInputs(**{**values, **overrides})


def _straight(config: AdamRouteConfig, trials: int, speed_fraction: float = 0.5) -> torch.Tensor:
    step = config.max_route_speed_mps / FPS * speed_fraction
    walk = torch.arange(config.total_frames, dtype=torch.float32)[None, None, :, None] * step
    base = torch.full((trials, config.actor_count, config.total_frames, 2), 1.2)
    offset = torch.arange(config.actor_count, dtype=torch.float32)[None, :, None, None] * 1.6
    return base + walk + offset


def test_every_term_is_zero_when_its_bound_is_met() -> None:
    """The property the whole rescale rests on: a satisfied term contributes nothing, so
    weights express priority rather than accidental unit scale."""

    config = _config()
    positions = _straight(config, trials=4)

    _total, terms, _smoothed = _route_objective(
        torch, torch.nn.functional, positions, _inputs(config),
        config, FPS,
    )

    for name in ("static", "separation", "speed"):
        assert float(terms[name].max()) == pytest.approx(0.0, abs=1e-6), name


def test_the_blur_preserves_a_straight_walk_but_brings_it_to_rest_at_the_ends() -> None:
    """Reflected padding mirrors the route about each endpoint, so a walk that arrives at
    full speed is forced to decelerate into its own reflection. The interior is untouched
    - a straight line stays straight to within a hundredth of a metre per second squared -
    and the ends are left for the acceleration barrier to pay for, which is the whole
    point of not enforcing anything outside the objective. Both camera planners pad the
    same way.
    """

    config = _config(total_frames=600, blur_seconds=(0.75,))
    # _straight walks the diagonal, so this is exactly the speed limit.
    positions = _straight(config, trials=1, speed_fraction=1.0 / np.sqrt(2.0))

    _total, _terms, smoothed = _route_objective(
        torch, torch.nn.functional, positions, _inputs(config, trials=1), config, FPS
    )

    route = smoothed.detach().numpy()[0, 0]
    radius = round(0.5 * 0.75 * FPS)
    accel = np.linalg.norm(np.diff(np.diff(route, axis=0), axis=0), axis=-1) * FPS**2
    speed = np.linalg.norm(np.diff(route, axis=0), axis=-1) * FPS

    assert accel[radius:-radius].max() < 0.05
    assert speed[radius:-radius].mean() == pytest.approx(config.max_route_speed_mps, rel=1e-3)
    assert speed[0] < 0.2 * config.max_route_speed_mps


def test_a_collision_outranks_any_beauty_preference() -> None:
    """Priority has to be structural. Under bounded squared hinges a total collision cost
    at most 2.0 while acceleration was unbounded, so smoothness could buy itself room by
    walking actors through each other. Now every bound saturates at the same ceiling and
    the weights alone order them, so the ordering holds however badly each is missed."""

    config = _config()
    inputs = _inputs(config)
    # Two actors standing on the same spot for every frame: separation missed by its
    # whole bound.
    collided = torch.full((4, config.actor_count, config.total_frames, 2), 3.0)

    _total, terms, _smoothed = _route_objective(
        torch, torch.nn.functional, collided, inputs, config, FPS
    )

    worst_beauty = float(terms["acceleration"].max())
    ratio = config.collision_weight / config.acceleration_weight
    assert float(terms["separation"].min()) > 0.9 * ratio * worst_beauty
    assert float(terms["separation"].min()) > float(terms["speed"].max())


def test_speed_is_priced_by_the_objective_now_that_nothing_clamps_it() -> None:
    """Speed used to be projected onto its bound after every step, which made it exact
    but put it outside the objective, where no weight could trade it against anything."""

    config = _config()
    inputs = _inputs(config)
    legal = _straight(config, trials=4, speed_fraction=0.5)
    speeding = _straight(config, trials=4, speed_fraction=4.0)

    _total, slow, _smoothed = _route_objective(torch, torch.nn.functional, legal, inputs, config, FPS)
    _total, fast, _smoothed = _route_objective(
        torch, torch.nn.functional, speeding, inputs, config, FPS
    )

    assert float(slow["speed"].max()) == pytest.approx(0.0, abs=1e-6)
    assert float(fast["speed"].min()) > 0.0


def test_batched_trials_do_not_share_gradients() -> None:
    config = _config()
    # Over the speed limit, so a term that the blur width changes is actually active. A
    # legal route zeroes every term now that coverage is gone, and zero gradients are
    # trivially equal.
    positions = torch.nn.Parameter(_straight(config, trials=4, speed_fraction=4.0))

    total, _terms, _smoothed = _route_objective(
        torch, torch.nn.functional, positions, _inputs(config), config, FPS
    )
    total.backward()

    assert positions.grad is not None
    # Trials carry different blur widths, so their gradients must differ.
    assert not torch.allclose(positions.grad[0], positions.grad[3])


def test_head_and_tail_both_converge_into_the_room() -> None:
    """A step parameterisation repaired only the head: early steps moved every later
    frame, so the tail sat unchanged from step 100 to 1500.

    Nothing is projected here any more, so this is also the end-to-end check that the
    barrier alone pulls an escaped route home.
    """

    config = _config(total_frames=120)
    region = _region()
    # Start outside the room but already far enough apart that this exercises the
    # domain rule rather than the separation one.
    # A short walk rather than a constant: an utterly still route sits at its own mean,
    walk = torch.arange(config.total_frames, dtype=torch.float32)[None, None, :, None] * 0.01
    positions = torch.nn.Parameter(
        torch.full((4, config.actor_count, config.total_frames, 2), -0.8)
        + torch.arange(config.actor_count, dtype=torch.float32)[None, :, None, None] * 1.6
        + walk
    )
    # The production learning rate. A larger one converges no faster here: Adam's step is
    # about ``lr`` per frame however small the gradient, and neighbouring frames are
    # independent parameters, so the lr is also the curvature it injects every iteration.
    optimizer = torch.optim.Adam((positions,), lr=0.01)

    first = None
    for _ in range(2500):
        optimizer.zero_grad(set_to_none=True)
        total, terms, _smoothed = _route_objective(
            torch, torch.nn.functional, positions, _inputs(config), config, FPS
        )
        total.backward()
        optimizer.step()
        if first is None:
            first = float(terms["static"].detach().mean())

    # The domain rule is what this test is about. Total loss rises on the way in because
    # a route that starts still and has to cross a metre necessarily builds speed and
    # curvature, and with nothing projected those now cost something.
    assert float(terms["static"].detach().mean()) < first
    assert torch.isfinite(optimizer.state[positions]["exp_avg_sq"]).all()
    final = positions.detach().numpy()
    rows = np.rint(final[..., 1] / CELL).astype(int).clip(0, SIZE - 1)
    cols = np.rint(final[..., 0] / CELL).astype(int).clip(0, SIZE - 1)
    inside = region[rows, cols]
    half = config.total_frames // 2
    head, tail = inside[..., :half].mean(), inside[..., half:].mean()
    # This deliberately impossible input proves that the capped barrier retains signal
    # across the whole timeline; the exact post-Adam audit remains the shipping gate.
    assert head > 0.5 and tail > 0.5
    assert abs(head - tail) < 0.3


def test_trial_grid_is_one_trial_per_blur_width() -> None:
    """Coverage was the other axis and read exactly zero at every step of every trial
    across four consecutive runs: a gyration floor the seed already clears cannot ask an
    actor to go anywhere, so all four of its values gave bit-identical routes."""

    assert _config(blur_seconds=(0.25, 0.5, 1.0)).trial_grid() == (0.25, 0.5, 1.0)


def test_objective_reports_one_value_per_trial() -> None:
    """The planner reduces these per trial and means them for the dashboard; scalars
    would have made both impossible, and only a GPU run would have found out."""

    config = _config()
    positions = _straight(config, trials=4, speed_fraction=0.05)

    _total, terms, _smoothed = _route_objective(
        torch, torch.nn.functional, positions, _inputs(config), config, FPS
    )

    for name, value in terms.items():
        assert value.shape == (4,), name
        assert float(value.mean()) == pytest.approx(float(value.detach().mean()))


def test_a_lone_violating_frame_is_not_averaged_away() -> None:
    """A route whose closest approach was 0.17 m against a 1.20 m bound scored 0.004
    under a plain mean and passed as satisfied. The audit rejects on one frame.

    The approach has to be wider than the blur to be a real one: a single-frame spike in
    the parameters is not in the trajectory, and the trajectory is what ships.
    """

    config = _config()
    inputs = _inputs(config)
    positions = _straight(config, trials=4)
    # Half a second together, legally apart for the other fifty frames.
    positions[:, 1, 20:35] = positions[:, 0, 20:35]

    _total, terms, _smoothed = _route_objective(
        torch, torch.nn.functional, positions, inputs, config, FPS
    )

    assert float(terms["separation"].min()) > 0.5


def test_a_wide_fast_turn_is_free_and_a_tight_one_is_not() -> None:
    """A scalar bound on acceleration magnitude cannot tell leg power from turning, and
    turning dominates it: the worst frame of a real run read 6.70 m/s^2, of which 6.69 was
    turning and 0.24 along the path, and 82% of over-limit frames looked like that.

    Lateral is bounded as a force, not a rotation. Kimodo takes only the root path and
    picks its own facing, so a corner obliges nobody to pivot; what the feet must make is
    the sideways acceleration that pulls the root round, and that is v^2/r.
    """

    config = _config(total_frames=90, blur_seconds=(0.25,))
    inputs = _inputs(config)
    frames = config.total_frames

    def arc(radius: float, speed_mps: float) -> torch.Tensor:
        omega = speed_mps / radius / FPS
        angle = torch.arange(frames, dtype=torch.float32) * omega
        centre = torch.tensor((3.0, 3.0))
        path = centre + radius * torch.stack((angle.cos(), angle.sin()), dim=-1)
        return path[None, None].repeat(1, config.actor_count, 1, 1)

    # Both at the same speed, so both pay the identical endpoint cost where reflected
    # padding decelerates the blur to a near-stop, and the only difference is the radius.
    # 1.5 m/s round 2.0 m needs 1.1 m/s^2 sideways, an easy lean; round 0.3 m it needs
    # 7.5 m/s^2, beyond what feet can hold.
    wide = _route_objective(
        torch, torch.nn.functional, arc(2.0, 1.5), inputs, config, FPS
    )[1]["acceleration"]
    tight = _route_objective(
        torch, torch.nn.functional, arc(0.3, 1.5), inputs, config, FPS
    )[1]["acceleration"]

    # Both carry the same endpoint cost, so the gap between them is the lateral term
    # alone.
    assert float(tight.min()) > float(wide.max())
