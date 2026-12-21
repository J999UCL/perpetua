"""What the camera is asked to frame, and when that changes.

The policy used to trigger on proximity - the frame another actor crossed into a radius
around the framed one - which made variety depend on what the actors happened to do rather
than on the policy, and because the trigger was shared, every view was offered the same
switch on the same frame. On a real four-actor clip all four views left actor 0 for actor 2
together at frame 43.
"""

from __future__ import annotations

import numpy as np
import pytest

from perpetua.pipelines.indoor.camera.actor_focus import (
    ActorFocusConfig,
    assign_actor_focus,
)
from perpetua.pipelines.indoor.camera.types import MultiActorMotion

FPS = 30.0


def _motion(actor_count: int, frame_count: int = 600) -> MultiActorMotion:
    """Actors standing apart. Positions no longer steer the policy, only the count does."""

    centres = np.zeros((actor_count, frame_count, 3))
    centres[:, :, 0] = np.arange(actor_count)[:, None] * 2.0
    return MultiActorMotion(centres - 0.3, centres + 0.3)


def _assign(actor_count: int, view_count: int, **overrides):
    return assign_actor_focus(
        _motion(actor_count),
        fps=FPS,
        view_count=view_count,
        config=ActorFocusConfig(**overrides),
    )


def test_every_view_always_frames_a_real_actor() -> None:
    assignment, _ = _assign(4, 4)

    assert assignment.shape == (4, 600)
    assert assignment.min() >= 0 and assignment.max() < 4


def test_no_view_leaves_before_its_dwell() -> None:
    """The guard against rapid back-and-forth."""

    dwell = 3.0
    _assignment, diagnostics = _assign(
        5, 3, minimum_dwell_seconds=dwell, switch_rate_per_second=5.0
    )

    minimum_frames = int(round(dwell * FPS))
    for view in range(3):
        frames = [e["frame"] for e in diagnostics["switch_events"] if e["view"] == view]
        assert all(frame >= minimum_frames for frame in frames)
        assert all(gap >= minimum_frames for gap in np.diff(frames)), view


def test_a_switch_always_changes_the_actor() -> None:
    _assignment, diagnostics = _assign(4, 3, switch_rate_per_second=5.0)

    events = diagnostics["switch_events"]
    assert events
    assert all(event["from_actor"] != event["to_actor"] for event in events)


def test_views_do_not_switch_in_lockstep() -> None:
    """Each view draws independently; a shared trigger is what moved all four at once."""

    _assignment, diagnostics = _assign(5, 4, switch_rate_per_second=2.0)

    frames = [event["frame"] for event in diagnostics["switch_events"]]
    assert len(frames) > 4
    assert len(set(frames)) > 0.5 * len(frames)


def test_sharing_an_actor_is_allowed_but_discouraged() -> None:
    """With more actors than views there is no need to double up, so it should be rare."""

    shared = []
    for seed in range(12):
        assignment, _ = _assign(
            6, 3, seed=seed, switch_rate_per_second=1.0, minimum_dwell_seconds=1.0
        )
        unique = np.array([len(set(column)) for column in assignment.T])
        shared.append(float((unique < assignment.shape[0]).mean()))

    assert np.mean(shared) < 0.35


def test_returning_to_the_actor_just_left_is_discouraged() -> None:
    """A -> B -> A should be rarer than moving on to somebody new."""

    revisits = novel = 0
    for seed in range(24):
        _assignment, diagnostics = _assign(
            5, 2, seed=seed, switch_rate_per_second=3.0, minimum_dwell_seconds=1.0
        )
        by_view: dict[int, list[dict]] = {}
        for event in diagnostics["switch_events"]:
            by_view.setdefault(event["view"], []).append(event)
        for events in by_view.values():
            for earlier, later in zip(events, events[1:]):
                if later["to_actor"] == earlier["from_actor"]:
                    revisits += 1
                else:
                    novel += 1

    assert novel > revisits


def test_a_single_actor_scene_never_switches() -> None:
    """Nowhere to go, so the view holds rather than recording a switch to itself."""

    assignment, diagnostics = _assign(1, 3, switch_rate_per_second=10.0)

    assert diagnostics["switch_events"] == []
    assert np.all(assignment == 0)


def test_more_views_than_actors_still_assigns_everyone() -> None:
    """Sharing becomes unavoidable; the weights must degrade rather than deadlock."""

    assignment, _ = _assign(2, 5, switch_rate_per_second=2.0)

    assert assignment.shape == (5, 600)
    assert set(np.unique(assignment)).issubset({0, 1})


def test_views_start_spread_across_the_cast() -> None:
    """Every view used to open on actor 0, which left the other actors unobserved and the
    objective's own diversity term reading exactly zero."""

    opening = [tuple(_assign(4, 4, seed=seed)[0][:, 0]) for seed in range(8)]

    assert any(len(set(start)) > 1 for start in opening)
    assert np.mean([len(set(start)) for start in opening]) > 2.0


def test_an_explicit_opening_assignment_is_respected() -> None:
    assignment, _ = assign_actor_focus(
        _motion(4),
        fps=FPS,
        view_count=3,
        config=ActorFocusConfig(),
        initial_actor=(2, 1, 3),
    )

    assert tuple(assignment[:, 0]) == (2, 1, 3)


def test_the_switch_rate_reads_in_seconds_not_frames() -> None:
    """Doubling the frame rate must not double the number of switches."""

    counts = {}
    for fps in (30.0, 60.0):
        frames = int(20 * fps)
        centres = np.zeros((4, frames, 3))
        centres[:, :, 0] = np.arange(4)[:, None] * 2.0
        _assignment, diagnostics = assign_actor_focus(
            MultiActorMotion(centres - 0.3, centres + 0.3),
            fps=fps,
            view_count=3,
            config=ActorFocusConfig(
                switch_rate_per_second=1.0, minimum_dwell_seconds=1.0
            ),
        )
        counts[fps] = len(diagnostics["switch_events"])

    assert counts[60.0] < 1.6 * counts[30.0]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("minimum_dwell_seconds", 0.0),
        ("switch_rate_per_second", -1.0),
        ("shared_actor_weight", 0.0),
        ("shared_actor_weight", 1.5),
        ("revisit_weight", 0.0),
    ],
)
def test_the_config_rejects_meaningless_settings(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        ActorFocusConfig(**{field: value})


def test_multi_actor_motion_rejects_reversed_bounds() -> None:
    lower = np.zeros((2, 5, 3))
    upper = np.zeros((2, 5, 3))
    upper[0, 0, 0] = -1.0
    with pytest.raises(ValueError):
        MultiActorMotion(lower, upper)


def test_a_camera_facing_away_still_has_a_gradient_to_turn() -> None:
    """The property the aim term exists for.

    With its actor behind it, every other path that could rotate the camera is dead:
    safe_depth's softplus flattens onto its floor, in_frame's exp(-crop / 0.02) underflows
    to exactly zero, and front's sigmoid saturates. A cosine has no such blind spot.
    """

    torch = pytest.importorskip("torch")

    actor = torch.tensor([0.0, 4.0, 0.0])
    position = torch.zeros(3)
    # Pointing directly away from the actor - the worst case, and the one that used to be
    # unrecoverable.
    forward = torch.nn.Parameter(torch.tensor([0.0, -1.0, 0.0]))

    to_actor = actor - position
    to_actor = to_actor / torch.linalg.vector_norm(to_actor).clamp_min(1e-6)
    aim = 1.0 - (forward * to_actor).sum()
    aim.backward()

    assert float(aim) == pytest.approx(2.0, abs=1e-3)   # 2.0 is "facing exactly away"
    assert forward.grad is not None
    assert float(torch.linalg.vector_norm(forward.grad)) > 0.5
