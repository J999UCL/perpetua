import json

import numpy as np

from perpetua.pipelines.indoor.actor.config import ActorPipelineConfig, MotionSegment
from perpetua.pipelines.indoor.actor.runtime_io import (
    concatenate_runtime_motion_npz,
    generation_motion_blocks,
    write_block_generation_request,
)
from perpetua.pipelines.indoor.adam_contract import AdamActorRoute


def _config(frames: int = 120) -> ActorPipelineConfig:
    return ActorPipelineConfig(segments=(MotionSegment("free", frames, 0.0),))


def _route(frames: int = 120) -> AdamActorRoute:
    positions = np.column_stack((np.linspace(0.0, 1.0, frames), np.zeros((frames, 2))))
    return AdamActorRoute(
        positions_world=positions,
        clearance_metres=np.ones(frames),
        smooth_root_2d=positions[:, :2].astype(np.float32),
        first_heading_angle=0.0,
        support_height=0.0,
    )


def test_adam_route_is_split_into_one_complete_kimodo_sequence() -> None:
    block = generation_motion_blocks(_config(), _route())[0]
    assert block.frames == 120
    assert [(segment.start_frame, segment.frames, segment.section) for segment in block.segments] == [(0, 120, "free")]


def test_generation_request_contains_dense_adam_root(tmp_path) -> None:
    config = _config()
    route = _route()
    block = generation_motion_blocks(config, route)[0]
    path = write_block_generation_request(
        tmp_path / "request.json",
        config,
        route,
        block,
        tmp_path / "runtime",
        prompts=("A person walks naturally.",),
        candidate_seed=123,
        continuation_motion_path=None,
    )
    document = json.loads(path.read_text())
    assert document["segment_frames"] == [120]
    assert document["constraint"]["frame_indices"] == list(range(120))
    assert len(document["constraint"]["smooth_root_2d"]) == 120


def test_runtime_segments_concatenate_on_the_frame_axis(tmp_path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    np.savez(first, posed_joints=np.ones((2, 3)), model_name=np.asarray("kimodo"))
    np.savez(second, posed_joints=np.full((2, 3), 2.0), model_name=np.asarray("kimodo"))
    output = concatenate_runtime_motion_npz(((first, 2), (second, 2)), tmp_path / "combined.npz")
    with np.load(output, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["posed_joints"][:, 0], (1.0, 1.0, 2.0, 2.0))
