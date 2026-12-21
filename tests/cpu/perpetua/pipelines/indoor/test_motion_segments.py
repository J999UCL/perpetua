"""How a clip's frame count becomes Kimodo prompt segments.

Segments used to be chunked greedily at a hardcoded 300, so anything that was not a
multiple left a runt tail: 450 became ``[300, 150]`` and 310 became ``[300, 10]``. A
ten-frame dance segment is meaningless, and it is also too short to hold a transition,
which is what made a longer blend impossible.
"""

from pathlib import Path

import numpy as np
import pytest

from perpetua.pipelines.indoor.actor.runtime_io import (
    split_segment_frames,
)
from perpetua.pipelines.indoor.adam_contract import AdamActorRoute
from perpetua.pipelines.shared.kimodo.model import MAX_SEGMENT_FRAMES

TOTALS = [60, 120, 299, 300, 301, 310, 360, 449, 450, 500, 600, 601, 750, 900, 1000]


@pytest.mark.parametrize("total", TOTALS)
def test_every_frame_survives_the_split(total: int) -> None:
    assert sum(split_segment_frames(total, MAX_SEGMENT_FRAMES)) == total


@pytest.mark.parametrize("total", TOTALS)
def test_no_segment_exceeds_the_model_limit(total: int) -> None:
    assert max(split_segment_frames(total, MAX_SEGMENT_FRAMES)) <= MAX_SEGMENT_FRAMES


@pytest.mark.parametrize("total", [t for t in TOTALS if t > MAX_SEGMENT_FRAMES])
def test_no_runt_segment_once_a_split_is_needed(total: int) -> None:
    """The floor the fixed transition width depends on.

    For ``count = ceil(total / 300) >= 2``, ``total > 300 * (count - 1)``, so the smallest
    span exceeds ``300 * (count - 1) / count``, which is at least 150. A 45-frame blend is
    therefore never more than a third of any segment.
    """

    assert min(split_segment_frames(total, MAX_SEGMENT_FRAMES)) >= 150


def test_the_split_is_as_even_as_integers_allow() -> None:
    for total in TOTALS:
        segments = split_segment_frames(total, MAX_SEGMENT_FRAMES)
        assert max(segments) - min(segments) <= 1, total


def test_short_clips_stay_whole() -> None:
    """Under the cap there is nothing to split, and a single segment never blends at all:
    `multi_prompt` is `len(prompts) > 1`."""

    for total in (60, 120, 299, 300):
        assert split_segment_frames(total, MAX_SEGMENT_FRAMES) == (total,)


def test_five_hundred_frames_becomes_two_even_halves() -> None:
    assert split_segment_frames(500, MAX_SEGMENT_FRAMES) == (250, 250)


def test_four_hundred_eighty_frames_preserves_the_balanced_sampling() -> None:
    assert split_segment_frames(480, MAX_SEGMENT_FRAMES) == (240, 240)


def test_streaming_segments_reserve_the_overlap_without_exceeding_the_model_cap() -> None:
    from perpetua.pipelines.indoor.actor.config import (
        ActorPipelineConfig,
        MotionSegment,
    )
    from perpetua.pipelines.indoor.actor.runtime_io import (
        generation_motion_segments,
    )

    overlap_frames = 5
    expected = {
        480: ((240, 240), (240, 245)),
        600: ((200, 200, 200), (200, 205, 205)),
    }
    for total_frames, (
        expected_content_frames,
        expected_call_frames,
    ) in expected.items():
        config = ActorPipelineConfig(
            segments=tuple(
                MotionSegment("free", frames, 1.0)
                for frames in split_segment_frames(total_frames, MAX_SEGMENT_FRAMES)
            ),
            num_transition_frames=overlap_frames,
            prompt_frames=MAX_SEGMENT_FRAMES,
        )
        positions = np.column_stack(
            (np.arange(total_frames, dtype=np.float32), np.zeros((total_frames, 2)))
        )
        route = AdamActorRoute(
            positions_world=positions,
            clearance_metres=np.ones(total_frames),
            smooth_root_2d=positions[:, :2],
            first_heading_angle=0.0,
            support_height=0.0,
        )

        content_frames = tuple(
            segment.frames for segment in generation_motion_segments(config, route)
        )
        call_frames = tuple(
            frames + (overlap_frames if index else 0)
            for index, frames in enumerate(content_frames)
        )

        assert content_frames == expected_content_frames
        assert sum(content_frames) == total_frames
        assert call_frames == expected_call_frames
        assert max(call_frames) <= MAX_SEGMENT_FRAMES


def test_a_smaller_cap_produces_more_segments() -> None:
    """`prompt_frames` is the cap now, where the code previously ignored it in favour of
    a literal 300."""

    assert split_segment_frames(600, 200) == (200, 200, 200)


@pytest.mark.parametrize("bad", [0, -1])
def test_a_nonpositive_total_or_cap_raises(bad: int) -> None:
    with pytest.raises(ValueError):
        split_segment_frames(bad, MAX_SEGMENT_FRAMES)
    with pytest.raises(ValueError):
        split_segment_frames(300, bad)


def _request_document(**overrides: object) -> dict:
    """A minimal valid request. The root constraint has to cover every frame - the
    runtime rejects anything sparser - so it is built from segment_frames."""

    segment_frames = list(overrides.pop("segment_frames", [250]))
    total = sum(segment_frames)
    document = {
        "schema_version": 3,
        "model_name": "nvidia/Kimodo-SMPLX-RP-v1",
        "prompts": ["a person walks"] * len(segment_frames),
        "segment_frames": segment_frames,
        "num_transition_frames": 45,
        "denoising_steps": 100,
        "candidate_seeds": [7],
        "first_heading_angle": 0.0,
        "constraint": {
            "frame_indices": list(range(total)),
            "smooth_root_2d": [[0.01 * frame, 0.0] for frame in range(total)],
        },
        "output_dir": "/tmp/kimodo",
        "continuation_motion_path": None,
    }
    document.update(overrides)
    return document


def _request(**overrides: object):
    from perpetua.pipelines.shared.kimodo.runtime import (
        KimodoRuntimeRequest,
    )

    return KimodoRuntimeRequest.from_mapping(
        _request_document(**overrides), request_directory=Path("/tmp")
    )


def test_boundary_keyframes_round_trip_through_a_request_document() -> None:
    """Pinned keyframes are separate from the blend width, so they travel separately."""

    request = _request(boundary_keyframes=3)

    assert request.boundary_keyframes == 3
    assert request.to_dict()["boundary_keyframes"] == 3


def test_a_request_written_before_the_split_still_loads() -> None:
    """Older documents carry only num_transition_frames, when one value meant both."""

    assert _request().boundary_keyframes == 2


def test_a_single_segment_is_not_rejected_for_a_blend_it_never_runs() -> None:
    """`multi_prompt` is `len(prompts) > 1`, so one segment never transitions. Without
    this a sixty-frame clip fails on a forty-five frame width that would never be used."""

    request = _request(segment_frames=[60], num_transition_frames=45)

    assert request.segment_frames == (60,)


def test_a_divisible_clip_segments_exactly_as_before() -> None:
    """The relaxation must not move any configuration that already worked."""

    assert split_segment_frames(600, 60) == (60,) * 10
    assert split_segment_frames(480, 60) == (60,) * 8
