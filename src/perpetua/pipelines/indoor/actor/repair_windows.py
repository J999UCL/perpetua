# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Map colliding frames to their actor-motion sections."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

RepairInterval = tuple[int, int]


def collision_repair_sections(
    collision_frames: Iterable[int],
    section_intervals: Sequence[RepairInterval],
) -> tuple[RepairInterval, ...]:
    """Return the configured sections containing zero-based collision frames."""

    frames = sorted(set(int(frame) for frame in collision_frames))
    if not frames:
        return ()

    intervals = tuple(section_intervals)
    if any(end <= start for start, end in intervals):
        raise ValueError("collision repair sections must have positive length")

    selected = []
    for interval in intervals:
        start, end = interval
        if any(start <= frame < end for frame in frames):
            selected.append(interval)
    if any(not any(start <= frame < end for start, end in intervals) for frame in frames):
        raise ValueError("collision frame lies outside the actor motion sections")
    return tuple(selected)


def select_collision_repair_section(
    collision_frames: Iterable[int],
    section_intervals: Sequence[RepairInterval],
    *,
    penetration_by_frame: Mapping[int, float],
) -> RepairInterval:
    """Choose the affected section with the deepest reported collision."""

    frames = tuple(sorted(set(int(frame) for frame in collision_frames)))
    sections = collision_repair_sections(frames, section_intervals)
    if not sections:
        raise ValueError("cannot select a repair section without collision frames")

    def severity(interval: RepairInterval) -> tuple[float, int]:
        start, end = interval
        return (
            max(
                (penetration_by_frame.get(frame, 0.0) for frame in frames if start <= frame < end),
                default=0.0,
            ),
            -start,
        )

    return max(sections, key=severity)
