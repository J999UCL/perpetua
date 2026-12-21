"""Actor-choice policy for multi-actor cameras.

Production camera seeds choose focus jointly with spline controls at control knots. This
module owns the shared dwell, switching, sharing, and revisit policy; the standalone dense
assignment helper remains useful for policy inspection.

A view holds an actor for a minimum dwell and then carries a small independent chance of
moving on. Switching used to be triggered instead by proximity -- the frame
another actor crossed into a radius around the framed one -- which made variety a property
of what the actors happened to do rather than of the policy: no approach meant no switch
at all, clustering meant a burst, and because the trigger was shared every view was offered
the same switch on the same frame. On a real four-actor clip all four views left actor 0
for actor 2 together at frame 43, which is also why the objective's own view diversity term
read exactly zero.

Where a view goes next is a weighted draw rather than a rule, so the preferences compose
without any of them being absolute: an actor another view is already framing stays possible
but unlikely, and so does the actor this view has just left. The same weights choose the
opening assignment, which spreads views over the cast without hard-coding view *i* to actor
*i* -- there is no assumption anywhere about how many views or actors exist.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .types import MultiActorMotion

__all__ = ["ActorFocusConfig", "actor_choice_weights", "assign_actor_focus"]


@dataclass(frozen=True)
class ActorFocusConfig:
    """How long a view stays with an actor, and how it picks the next one."""

    # A view cannot leave before this, which is what stops rapid back-and-forth.
    minimum_dwell_seconds: float = 3.0
    # Chance per second of moving on once the dwell has elapsed. Expressed as a rate so it
    # means the same thing at any frame rate; the mean hold is the dwell plus 1/rate.
    switch_rate_per_second: float = 0.5
    # Relative likelihood of choosing an actor another view is already framing, applied
    # once per view already on them. Below one discourages sharing without forbidding it,
    # which matters when there are fewer actors than views and it is unavoidable. On a
    # four-actor clip this lifts the mean number of distinct actors framed at once from
    # 3.05 at 0.35 to about 3.2, and no setting leaves all four views on one actor.
    shared_actor_weight: float = 0.15
    # Relative likelihood of returning to the actor this view has just left.
    revisit_weight: float = 0.25
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("minimum_dwell_seconds", "switch_rate_per_second"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        for name in ("shared_actor_weight", "revisit_weight"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
            object.__setattr__(self, name, value)


def actor_choice_weights(
    actor_count: int,
    *,
    current: int | None,
    previous: int | None,
    held_by_others: Sequence[int],
    config: ActorFocusConfig,
) -> np.ndarray:
    """Relative likelihood of framing each actor next.

    Every preference is a multiplier rather than a filter, so they compose and none of them
    can empty the field on its own. Only ``current`` is excluded outright, because a switch
    that changes nothing is not a switch.
    """

    weights = np.ones(actor_count, dtype=np.float64)
    for actor in held_by_others:
        weights[actor] *= config.shared_actor_weight
    if previous is not None:
        weights[previous] *= config.revisit_weight
    if current is not None:
        weights[current] = 0.0
    return weights


def _draw(weights: np.ndarray, rng: np.random.Generator) -> int | None:
    total = float(weights.sum())
    if total <= 0.0:
        return None
    return int(rng.choice(len(weights), p=weights / total))


def assign_actor_focus(
    motion: MultiActorMotion,
    *,
    fps: float,
    view_count: int,
    config: ActorFocusConfig,
    initial_actor: Sequence[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decide, per view and per frame, which actor the camera is focused on.

    Returns a ``(view_count, frame_count)`` array of actor indices and diagnostics holding
    a ``switch_events`` list of ``{view, frame, from_actor, to_actor}`` records.

    ``initial_actor`` overrides the opening assignment; left unset, the same weights that
    choose later actors choose it, so views spread over the cast.
    """

    if motion.actor_count < 1:
        raise ValueError("actor focus assignment requires at least one actor")
    if view_count < 1:
        raise ValueError("actor focus assignment requires at least one view")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    if initial_actor is not None:
        if len(initial_actor) != view_count:
            raise ValueError("initial_actor must match the number of views")
        if any(not 0 <= actor < motion.actor_count for actor in initial_actor):
            raise ValueError("initial_actor indices must reference a valid actor")

    frame_count = motion.frame_count
    actor_count = motion.actor_count
    rng = np.random.default_rng(config.seed)
    dwell_frames = max(1, int(round(config.minimum_dwell_seconds * fps)))
    # A per-second rate converted to the chance of switching on any one frame, so the
    # policy behaves the same at any frame rate.
    switch_probability = 1.0 - math.exp(-config.switch_rate_per_second / fps)

    current: list[int] = []
    for view in range(view_count):
        if initial_actor is not None:
            current.append(int(initial_actor[view]))
            continue
        weights = actor_choice_weights(
            actor_count,
            current=None,
            previous=None,
            held_by_others=current,
            config=config,
        )
        chosen = _draw(weights, rng)
        current.append(0 if chosen is None else chosen)

    previous: list[int | None] = [None] * view_count
    eligible_from = [dwell_frames] * view_count
    assignment = np.empty((view_count, frame_count), dtype=np.int64)
    events: list[dict[str, Any]] = []

    for frame in range(frame_count):
        assignment[:, frame] = current
        for view in range(view_count):
            if frame < eligible_from[view]:
                continue
            if rng.random() >= switch_probability:
                continue
            weights = actor_choice_weights(
                actor_count,
                current=current[view],
                previous=previous[view],
                held_by_others=[
                    current[other] for other in range(view_count) if other != view
                ],
                config=config,
            )
            chosen = _draw(weights, rng)
            if chosen is None:
                # One actor in the scene, so there is nowhere to go; hold rather than
                # record a switch to the actor already being framed.
                continue
            events.append(
                {
                    "view": view,
                    "frame": frame,
                    "from_actor": current[view],
                    "to_actor": chosen,
                }
            )
            previous[view] = current[view]
            current[view] = chosen
            eligible_from[view] = frame + dwell_frames

    return assignment, {"switch_events": events}
