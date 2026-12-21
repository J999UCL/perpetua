# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import queue
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from perpetua.pipelines.indoor.actor import blender_assembly, runtime_io
from perpetua.pipelines.shared.kimodo import runtime as kimodo_runtime


def _request_document(output_dir, *, seed=11, frames=12):
    root_2d = np.column_stack(
        (
            np.linspace(0.0, 1.0, frames, dtype=np.float32),
            np.linspace(0.0, 0.2, frames, dtype=np.float32),
        )
    )
    return {
        "schema_version": 3,
        "model_name": "nvidia/Kimodo-SMPLX-RP-v1",
        "prompts": ["A person walks forward."],
        "segment_frames": [frames],
        "num_transition_frames": 2,
        "boundary_keyframes": 2,
        "denoising_steps": 25,
        "candidate_seeds": [seed],
        "first_heading_angle": 0.25,
        "constraint": {
            "frame_indices": list(range(frames)),
            "smooth_root_2d": root_2d.tolist(),
        },
        "output_dir": str(output_dir),
        "continuation_motion_path": None,
    }


def _motion(frames=12, joints=22):
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (frames, joints, 3, 3)).copy()
    roots = np.zeros((frames, 3), dtype=np.float32)
    roots[:, 0] = np.linspace(0.0, 1.0, frames, dtype=np.float32)
    return {
        "posed_joints": np.zeros((frames, joints, 3), dtype=np.float32),
        "global_rot_mats": rotations.copy(),
        "local_rot_mats": rotations.copy(),
        "foot_contacts": np.zeros((frames, 4), dtype=bool),
        "smooth_root_pos": roots.copy(),
        "root_positions": roots.copy(),
        "global_root_heading": np.tile(np.array((0.0, 1.0), dtype=np.float32), (frames, 1)),
    }


def _split_amass(path: Path, frames=12):
    np.savez(
        path,
        trans=np.zeros((frames, 3), dtype=np.float32),
        root_orient=np.full((frames, 3), 1.0, dtype=np.float32),
        pose_body=np.full((frames, 63), 2.0, dtype=np.float32),
        pose_jaw=np.full((frames, 3), 3.0, dtype=np.float32),
        pose_eye=np.full((frames, 6), 4.0, dtype=np.float32),
        pose_hand=np.full((frames, 90), 5.0, dtype=np.float32),
        betas=np.zeros(16, dtype=np.float32),
        gender=np.array("neutral"),
        mocap_frame_rate=np.array(30.0),
    )


class _FakeBatchRuntime:
    resolved_model_name = "kimodo-smplx-rp"
    fps = 30
    device = "cuda:0"

    def __init__(self, *, bad_frame_count_index=None):
        self.bad_frame_count_index = bad_frame_count_index
        self.batches: list = []

    def generate_batch(self, batch):
        self.batches.append(batch)
        motions = []
        for index, item in enumerate(batch.items):
            frames = item.total_frames
            if index == self.bad_frame_count_index:
                frames += 1
            motions.append(_motion(frames))
        return tuple(motions)

    def save_motion(self, motion, output_path):
        np.savez(output_path, **motion)

    def export_amass(self, motion, output_path):
        _split_amass(output_path, len(motion["root_positions"]))


def _write_request(path: Path, document: dict) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _write_batch_request(path: Path, item_paths: list[Path]) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "items": [str(item) for item in item_paths],
                "seed": 123,
                "numpy_seed": 456,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_run_batch_runtime_generates_all_items_in_one_call(tmp_path):
    item_paths = [
        _write_request(
            tmp_path / f"item_{index}.json",
            _request_document(tmp_path / f"output_{index}", seed=index),
        )
        for index in range(3)
    ]
    batch = kimodo_runtime.KimodoBatchRuntimeRequest(
        items=tuple(
            kimodo_runtime.load_runtime_request(path) for path in item_paths
        ),
        seed=123,
        numpy_seed=456,
    )
    runtime = _FakeBatchRuntime()
    batch_path = _write_batch_request(tmp_path / "batch.batch.json", item_paths)

    manifests = kimodo_runtime.run_batch_runtime(
        batch, request_path=batch_path, runtime=runtime
    )

    assert len(runtime.batches) == 1
    assert len(runtime.batches[0].items) == 3
    assert [manifest["status"] for manifest in manifests] == ["complete"] * 3
    for index, manifest in enumerate(manifests):
        assert manifest["completed_candidate_count"] == 1
        manifest_path = Path(manifest["runtime_manifest_path"])
        assert manifest_path.is_file()
        assert json.loads(manifest_path.read_text())["status"] == "complete"


def test_batch_request_accepts_every_actor_without_a_width_cap(tmp_path):
    items = tuple(
        kimodo_runtime.load_runtime_request(
            _write_request(
                tmp_path / f"actor_{index}.json",
                _request_document(tmp_path / f"actor_{index}"),
            )
        )
        for index in range(7)
    )

    batch = kimodo_runtime.KimodoBatchRuntimeRequest(items, seed=123, numpy_seed=456)

    assert batch.items == items


def test_batch_request_requires_one_sampled_segment_per_item(tmp_path):
    document = _request_document(tmp_path / "actor")
    document["prompts"] = ["Walk.", "Turn."]
    document["segment_frames"] = [6, 6]
    item = kimodo_runtime.load_runtime_request(
        _write_request(tmp_path / "actor.json", document)
    )

    with pytest.raises(ValueError, match="exactly one prompt segment"):
        kimodo_runtime.KimodoBatchRuntimeRequest((item,), seed=123, numpy_seed=456)


def test_adam_generation_uses_the_existing_sampled_segments_as_blocks():
    segments = (
        runtime_io.GenerationSegment(0, 0, 240, "free", "moving", 2.0),
        runtime_io.GenerationSegment(1, 240, 240, "free", "moving", 2.0),
    )
    build_blocks = getattr(blender_assembly, "_segment_generation_blocks", None)

    assert callable(build_blocks)
    assert build_blocks(segments) == (
        runtime_io.GenerationBlock(0, 0, 240, (segments[0],)),
        runtime_io.GenerationBlock(1, 240, 240, (segments[1],)),
    )


def test_run_batch_runtime_reports_one_failure_without_losing_the_others(tmp_path):
    item_paths = [
        _write_request(
            tmp_path / f"item_{index}.json",
            _request_document(tmp_path / f"output_{index}", seed=index),
        )
        for index in range(2)
    ]
    batch = kimodo_runtime.KimodoBatchRuntimeRequest(
        items=tuple(
            kimodo_runtime.load_runtime_request(path) for path in item_paths
        ),
        seed=123,
        numpy_seed=456,
    )
    runtime = _FakeBatchRuntime(bad_frame_count_index=1)
    batch_path = _write_batch_request(tmp_path / "batch.batch.json", item_paths)

    manifests = kimodo_runtime.run_batch_runtime(
        batch, request_path=batch_path, runtime=runtime
    )

    assert manifests[0]["status"] == "complete"
    assert manifests[1]["status"] == "failed"
    assert manifests[1]["completed_candidate_count"] == 0


def test_load_batch_runtime_request_reads_referenced_item_files(tmp_path):
    item_paths = [
        _write_request(
            tmp_path / f"item_{index}.json",
            _request_document(tmp_path / f"output_{index}", seed=index),
        )
        for index in range(2)
    ]
    batch_path = tmp_path / "batch.batch.json"
    batch_path.write_text(
        json.dumps(
                {
                    "schema_version": 3,
                    "items": [path.name for path in item_paths],
                    "seed": 123,
                    "numpy_seed": 456,
                }
        ),
        encoding="utf-8",
    )

    batch = kimodo_runtime.load_batch_runtime_request(batch_path)

    assert len(batch.items) == 2
    assert [item.candidate_seeds[0] for item in batch.items] == [0, 1]


def test_serve_runtime_requests_dispatches_batch_files_to_batch_runner(tmp_path):
    item_paths = [
        _write_request(
            tmp_path / f"item_{index}.json",
            _request_document(tmp_path / f"output_{index}", seed=index),
        )
        for index in range(2)
    ]
    batch_path = tmp_path / "batch.batch.json"
    batch_path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "items": [path.name for path in item_paths],
                "seed": 123,
                "numpy_seed": 456,
            }
        ),
        encoding="utf-8",
    )
    requests = io.StringIO(f"{batch_path}\n")
    responses = io.StringIO()
    batch_calls = []

    def runtime_factory(model_name):
        return SimpleNamespace(model_name=model_name)

    def batch_runner(batch, *, request_path, runtime):
        batch_calls.append((batch, request_path, runtime))
        return [
            {
                "status": "complete",
                "runtime_manifest_path": str(item.output_dir / "runtime_manifest.json"),
            }
            for item in batch.items
        ]

    assert (
        kimodo_runtime.serve_runtime_requests(
            requests,
            responses,
            runtime_factory=runtime_factory,
            batch_runner=batch_runner,
        )
        == 0
    )
    assert len(batch_calls) == 1
    response = json.loads(
        responses.getvalue()
        .strip()
        .removeprefix(kimodo_runtime.RUNTIME_RESPONSE_PREFIX)
    )
    assert response["status"] == "complete"
    assert len(response["runtime_manifest_paths"]) == 2


def test_worker_submit_batch_and_wait_next_batch_result_stay_in_order(tmp_path):
    manifest_a = tmp_path / "a" / "runtime_manifest.json"
    manifest_a.parent.mkdir(parents=True)
    manifest_a.write_text('{"completed_candidate_count": 1}', encoding="utf-8")
    manifest_b = tmp_path / "b" / "runtime_manifest.json"
    manifest_b.parent.mkdir(parents=True)
    manifest_b.write_text('{"completed_candidate_count": 1}', encoding="utf-8")

    response_1 = json.dumps(
        {"status": "complete", "runtime_manifest_paths": [str(manifest_a)]}
    )
    response_2 = json.dumps(
        {"status": "complete", "runtime_manifest_paths": [str(manifest_b)]}
    )
    written_lines: list[str] = []
    worker = object.__new__(runtime_io._KimodoRuntimeWorker)
    worker.process = SimpleNamespace(
        poll=lambda: None,
        stdin=SimpleNamespace(write=written_lines.append, flush=lambda: None),
        stdout=iter(
            (
                f"{kimodo_runtime.RUNTIME_RESPONSE_PREFIX}{response_1}\n",
                f"{kimodo_runtime.RUNTIME_RESPONSE_PREFIX}{response_2}\n",
            )
        ),
    )
    worker._pending = deque()
    worker._results = queue.Queue()

    worker.submit_batch(
        [tmp_path / "req_a.json"],
        tmp_path / "batch_1.batch.json",
        tmp_path / "log.txt",
        seed=123,
        numpy_seed=456,
    )
    worker.submit_batch(
        [tmp_path / "req_b.json"],
        tmp_path / "batch_2.batch.json",
        tmp_path / "log.txt",
        seed=789,
        numpy_seed=1011,
    )
    worker._reader_thread = threading.Thread(target=worker._read_responses, daemon=True)
    worker._reader_thread.start()

    assert worker.wait_next_batch_result() == [manifest_a.resolve()]
    assert worker.wait_next_batch_result() == [manifest_b.resolve()]
    assert (tmp_path / "batch_1.batch.json").is_file()
    assert (tmp_path / "batch_2.batch.json").is_file()


def test_adam_producer_submits_next_segment_before_queueing_blender_jobs(
    tmp_path, monkeypatch
):
    actor_count = 7
    segments = (
        runtime_io.GenerationSegment(0, 0, 240, "free", "moving", 2.0),
        runtime_io.GenerationSegment(1, 240, 240, "free", "moving", 2.0),
    )
    contexts = tuple(
        SimpleNamespace(
            sections=segments,
            config=SimpleNamespace(num_transition_frames=5),
        )
        for _ in range(actor_count)
    )
    events = []
    request_owners = {}

    def write_request(context, block, continuation):
        actor_index = next(
            index for index, item in enumerate(contexts) if item is context
        )
        path = tmp_path / f"actor_{actor_index}_segment_{block.index}.json"
        request_owners[path] = (actor_index, block.index, continuation)
        return path

    def submit(_python, request_paths, *_args, **_kwargs):
        events.append(
            ("submit", tuple(request_owners[path][:2] for path in request_paths))
        )

    manifest_batches = deque(
        [
            [tmp_path / f"manifest_{actor_index}_{segment_index}.json"]
            for segment_index in range(2)
            for actor_index in range(actor_count)
        ]
    )

    def candidate(manifest):
        actor_index, segment_index = map(int, manifest.stem.split("_")[-2:])
        frames = 240 + (5 if segment_index else 0)
        motion_path = tmp_path / f"motion_{actor_index}_{segment_index}.npz"
        amass_path = tmp_path / f"amass_{actor_index}_{segment_index}.npz"
        np.savez(motion_path, **_motion(frames))
        np.savez(
            amass_path,
            trans=np.zeros((frames, 3), dtype=np.float32),
            poses=np.zeros((frames, 165), dtype=np.float32),
            gender=np.array("neutral"),
            betas=np.zeros(16, dtype=np.float32),
            mocap_frame_rate=np.array(30, dtype=np.int32),
        )
        return (
            runtime_io.RuntimeCandidate(
                0,
                actor_index,
                motion_path,
                amass_path,
                True,
                {},
            ),
        )

    class RecordingQueue(queue.Queue):
        def put(self, item, *args, **kwargs):
            if isinstance(item, blender_assembly._ActorSegmentJob):
                events.append(("queue", item.actor_index, item.block.index))
            return super().put(item, *args, **kwargs)

    monkeypatch.setattr(
        blender_assembly,
        "_write_actor_segment_request",
        write_request,
    )
    monkeypatch.setattr(
        blender_assembly,
        "_submit_batch_runtime",
        submit,
    )
    monkeypatch.setattr(
        blender_assembly,
        "_wait_batch_runtime_result",
        lambda _python: manifest_batches.popleft(),
    )
    monkeypatch.setattr(blender_assembly, "read_runtime_manifest", candidate)

    messages = RecordingQueue()
    blender_assembly._produce_actor_segments(
        contexts,
        123,
        tuple((index,) for index in range(actor_count)),
        tmp_path / "python",
        tmp_path,
        messages,
        threading.Event(),
        None,
    )

    assert events[:actor_count] == [
        ("submit", ((actor_index, 0),)) for actor_index in range(actor_count)
    ]
    assert events[actor_count : actor_count * 2] == [
        ("submit", ((actor_index, 1),)) for actor_index in range(actor_count)
    ]
    assert events[actor_count * 2] == ("queue", 0, 0)
    for actor_index in range(actor_count):
        request = tmp_path / f"actor_{actor_index}_segment_1.json"
        assert request_owners[request][2] == tmp_path / f"motion_{actor_index}_0.npz"


def _run_labelled_streaming_producer(tmp_path, monkeypatch, content_frames):
    overlap_frames = 5
    segments = tuple(
        runtime_io.GenerationSegment(
            index,
            sum(content_frames[:index]),
            frames,
            "free",
            "moving",
            1.0,
        )
        for index, frames in enumerate(content_frames)
    )
    context = SimpleNamespace(
        sections=segments,
        config=SimpleNamespace(num_transition_frames=overlap_frames),
    )
    events = []
    request_segments = {}
    manifests = deque()

    for segment in segments:
        call_frames = segment.frames + (overlap_frames if segment.index else 0)
        labels = np.arange(call_frames, dtype=np.float32) + segment.index * 100
        motion_path = tmp_path / f"segment_{segment.index}" / "motion.npz"
        amass_path = tmp_path / f"segment_{segment.index}" / "motion_amass.npz"
        motion_path.parent.mkdir(parents=True)
        motion = _motion(call_frames)
        motion["smooth_root_pos"] = np.repeat(labels[:, None], 3, axis=1)
        np.savez(motion_path, **motion)
        np.savez(
            amass_path,
            trans=np.repeat(labels[:, None], 3, axis=1),
            poses=np.zeros((call_frames, 165), dtype=np.float32),
            gender=np.array("neutral"),
            betas=np.zeros(16, dtype=np.float32),
            mocap_frame_rate=np.array(30, dtype=np.int32),
        )
        manifest = tmp_path / f"manifest_{segment.index}.json"
        manifests.append((manifest, motion_path, amass_path))

    def write_request(_context, block, _continuation):
        path = tmp_path / f"request_{block.index}.json"
        request_segments[path] = block.index
        return path

    def submit(_python, request_paths, *_args, **_kwargs):
        events.append(("submit", request_segments[request_paths[0]]))

    candidates = {}

    def wait(_python):
        manifest, motion_path, amass_path = manifests.popleft()
        segment_index = int(manifest.stem.rsplit("_", 1)[1])
        events.append(("result", segment_index))
        candidates[manifest] = (
            runtime_io.RuntimeCandidate(0, 0, motion_path, amass_path, True, {}),
        )
        return [manifest]

    class RecordingQueue(queue.Queue):
        def put(self, item, *args, **kwargs):
            if isinstance(item, blender_assembly._ActorSegmentJob):
                events.append(("queue", item.block.index, item.block.start_frame))
            return super().put(item, *args, **kwargs)

    monkeypatch.setattr(blender_assembly, "_write_actor_segment_request", write_request)
    monkeypatch.setattr(blender_assembly, "_submit_batch_runtime", submit)
    monkeypatch.setattr(blender_assembly, "_wait_batch_runtime_result", wait)
    monkeypatch.setattr(
        blender_assembly, "read_runtime_manifest", lambda manifest: candidates[manifest]
    )

    messages = RecordingQueue()
    blender_assembly._produce_actor_segments(
        (context,),
        123,
        ((0,),),
        tmp_path / "python",
        tmp_path,
        messages,
        threading.Event(),
        None,
    )
    jobs = tuple(
        item
        for item in tuple(messages.queue)
        if isinstance(item, blender_assembly._ActorSegmentJob)
    )
    return events, jobs


def test_continuation_overlap_replaces_the_predecessor_tail_without_duplication(
    tmp_path, monkeypatch
):
    _events, jobs = _run_labelled_streaming_producer(
        tmp_path, monkeypatch, (10, 10)
    )

    with np.load(jobs[0].candidate.motion_path) as predecessor:
        finalized_predecessor = predecessor["smooth_root_pos"][:, 0]
    with np.load(jobs[1].candidate.motion_path) as current:
        current_content = current["smooth_root_pos"][:, 0]

    np.testing.assert_array_equal(
        finalized_predecessor,
        np.concatenate((np.arange(5), np.arange(100, 105))),
    )
    np.testing.assert_array_equal(current_content, np.arange(105, 115))
    assembled = np.concatenate((finalized_predecessor, current_content))
    assert assembled.size == 20
    assert not np.array_equal(assembled[5:10], assembled[10:15])


def test_three_segment_producer_buffers_until_successor_and_flushes_at_logical_offsets(
    tmp_path, monkeypatch
):
    events, jobs = _run_labelled_streaming_producer(
        tmp_path, monkeypatch, (10, 10, 10)
    )

    assert events == [
        ("submit", 0),
        ("result", 0),
        ("submit", 1),
        ("result", 1),
        ("submit", 2),
        ("queue", 0, 0),
        ("result", 2),
        ("queue", 1, 10),
        ("queue", 2, 20),
    ]
    assert tuple(job.block.start_frame for job in jobs) == (0, 10, 20)
