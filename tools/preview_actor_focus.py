"""Print the focus schedule a camera run would be handed, without running the camera.

Which actor each view frames is decided before the pose optimizer starts, from actor
motion alone, so it can be inspected on its own - no GPU, no Blender, no camera. That
matters because the assignment is what the optimizer is *told* to achieve: a bad schedule
looks like a camera bug much later, and much less legibly.

    uv run python tools/preview_actor_focus.py <adam_route_plan.json> --views 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from perpetua.pipelines.indoor.camera.actor_focus import (
    ActorFocusConfig,
    assign_actor_focus,
)
from perpetua.pipelines.indoor.camera.types import MultiActorMotion

# Only the box centre is read, so any plausible body extent gives the same schedule.
_BODY_HALF_EXTENT_METRES = 0.3


def _load_actor_centres(path: Path) -> np.ndarray:
    """Per-actor world positions from a route plan or an actor recipe."""

    document = json.loads(path.read_text(encoding="utf-8"))
    if "trajectories_world" in document:
        return np.asarray(document["trajectories_world"], dtype=np.float64)[..., :3]
    if "actors" in document:
        routes = [
            np.asarray(actor["navigation"]["route"]["route_world"], dtype=np.float64)
            for actor in document["actors"]
        ]
        frames = min(len(route) for route in routes)
        return np.stack([route[:frames, :3] for route in routes])
    raise ValueError(
        f"{path} is neither an Adam route plan nor an actor recipe: "
        "expected 'trajectories_world' or 'actors'"
    )


def _runs(row: np.ndarray) -> list[tuple[int, int, int]]:
    """Contiguous ``(actor, start_frame, end_frame_inclusive)`` spans."""

    spans: list[tuple[int, int, int]] = []
    start = 0
    for frame in range(1, len(row) + 1):
        if frame == len(row) or row[frame] != row[start]:
            spans.append((int(row[start]), start, frame - 1))
            start = frame
    return spans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="adam_route_plan.json or actor_recipe.json")
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--minimum-dwell-seconds", type=float, default=None)
    parser.add_argument("--switch-rate-per-second", type=float, default=None)
    parser.add_argument("--shared-actor-weight", type=float, default=None)
    parser.add_argument("--revisit-weight", type=float, default=None)
    args = parser.parse_args()

    overrides = {
        name: getattr(args, name)
        for name in (
            "minimum_dwell_seconds",
            "switch_rate_per_second",
            "shared_actor_weight",
            "revisit_weight",
        )
        if getattr(args, name) is not None
    }
    config = ActorFocusConfig(seed=args.seed, **overrides)

    centres = _load_actor_centres(args.plan)
    motion = MultiActorMotion(
        centres - _BODY_HALF_EXTENT_METRES, centres + _BODY_HALF_EXTENT_METRES
    )
    assignment, diagnostics = assign_actor_focus(
        motion, fps=args.fps, view_count=args.views, config=config
    )

    actors, frames = motion.actor_count, motion.frame_count
    print(
        f"{args.plan.name}: {actors} actors, {frames} frames "
        f"({frames / args.fps:.1f} s at {args.fps:g} fps), {args.views} views"
    )
    print(
        f"  dwell >= {config.minimum_dwell_seconds:g}s, "
        f"switch rate {config.switch_rate_per_second:g}/s, "
        f"shared x{config.shared_actor_weight:g}, revisit x{config.revisit_weight:g}, "
        f"seed {config.seed}\n"
    )

    for view in range(args.views):
        for index, (actor, start, end) in enumerate(_runs(assignment[view])):
            label = f"view {view}" if index == 0 else " " * 6
            held = (end - start + 1) / args.fps
            print(f"{label} | actor {actor}  frames {start:4d}-{end:4d}  ({held:5.1f} s)")

    switches = [
        sum(1 for e in diagnostics["switch_events"] if e["view"] == view)
        for view in range(args.views)
    ]
    unique_per_frame = np.array([len(set(column)) for column in assignment.T])
    shared = float((unique_per_frame < args.views).mean())
    all_on_one = float((unique_per_frame == 1).mean())
    revisits = 0
    for view in range(args.views):
        events = [e for e in diagnostics["switch_events"] if e["view"] == view]
        revisits += sum(
            1
            for earlier, later in zip(events, events[1:])
            if later["to_actor"] == earlier["from_actor"]
        )
    never = sorted(set(range(actors)) - set(np.unique(assignment).tolist()))

    print(f"\nswitches per view          : {switches}")
    print(f"distinct actors framed     : {unique_per_frame.mean():.2f} of {min(actors, args.views)}")
    print(f"frames with a shared actor : {100 * shared:.1f}%")
    print(f"frames all views on one    : {100 * all_on_one:.1f}%")
    print(f"immediate revisits         : {revisits}")
    print(f"actors never framed        : {never if never else 'none'}")


if __name__ == "__main__":
    main()
