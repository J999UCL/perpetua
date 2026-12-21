"""Dividing a clip into planning or generation spans.

Both the Kimodo prompt schedule and the camera's segmented optimiser cut a clip into
spans of at most some length. Chunking greedily at that length leaves whatever does not
divide as a runt tail - 450 frames became ``[300, 150]`` and 310 became ``[300, 10]`` -
and a span that short is useless to either consumer: too brief to hold a prompt, and too
brief to plan a camera move through.
"""

from __future__ import annotations

__all__ = ["split_segment_frames"]


def split_segment_frames(total_frames: int, maximum_frames: int) -> tuple[int, ...]:
    """Divide ``total_frames`` into the fewest near-equal spans of at most ``maximum``.

    Dividing evenly rather than chunking earns a floor worth relying on. For
    ``count >= 2``, ``count = ceil(total / maximum)`` implies
    ``total > maximum * (count - 1)``, so the smallest span exceeds
    ``maximum * (count - 1) / count``, which is at least half the maximum. No span is ever
    a runt, which is what lets a caller size a fixed-width transition against it.

    A total at or under the maximum is returned whole.
    """

    if total_frames < 1:
        raise ValueError("total_frames must be positive")
    if maximum_frames < 1:
        raise ValueError("maximum_frames must be positive")
    count = max(1, -(-total_frames // maximum_frames))
    base, extra = divmod(total_frames, count)
    return tuple(base + 1 if index < extra else base for index in range(count))
