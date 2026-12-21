# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from perpetua.pipelines.shared.kimodo import runtime as kimodo_runtime


def _request_document(output_dir="output", *, candidate_seeds=(11, 22)):
    root_2d = np.column_stack(
        (
            np.linspace(0.0, 1.0, 12, dtype=np.float32),
            np.linspace(0.0, 0.2, 12, dtype=np.float32),
        )
    )
    return {
        "schema_version": 3,
        "model_name": "nvidia/Kimodo-SMPLX-RP-v1",
        "prompts": [
            "A person walks forward.",
            "The person turns smoothly.",
        ],
        "segment_frames": [6, 6],
        "num_transition_frames": 2,
        "boundary_keyframes": 2,
        "denoising_steps": 25,
        "candidate_seeds": list(candidate_seeds),
        "first_heading_angle": 0.25,
        "constraint": {
            "frame_indices": list(range(12)),
            "smooth_root_2d": root_2d.tolist(),
        },
        "output_dir": output_dir,
        "continuation_motion_path": None,
    }


def test_request_stream_reuses_one_loaded_runtime(tmp_path):
    request_paths = []
    for index in range(2):
        path = tmp_path / f"request_{index}.json"
        path.write_text(
            json.dumps(_request_document(str(tmp_path / f"output_{index}")))
        )
        request_paths.append(path)
    requests = io.StringIO("".join(f"{path}\n" for path in request_paths))
    responses = io.StringIO()
    loaded = []
    used = []

    def runtime_factory(model_name):
        runtime = SimpleNamespace(model_name=model_name)
        loaded.append(runtime)
        return runtime

    def runner(request, *, request_path, runtime):
        used.append((request_path, runtime))
        return {
            "status": "complete",
            "runtime_manifest_path": str(request.output_dir / "runtime_manifest.json"),
        }

    assert (
        kimodo_runtime.serve_runtime_requests(
            requests,
            responses,
            runtime_factory=runtime_factory,
            runner=runner,
        )
        == 0
    )
    assert len(loaded) == 1
    assert [path for path, _runtime in used] == [
        path.resolve() for path in request_paths
    ]
    assert all(runtime is loaded[0] for _path, runtime in used)
    response_lines = responses.getvalue().splitlines()
    assert len(response_lines) == 2
    assert all(
        line.startswith(kimodo_runtime.RUNTIME_RESPONSE_PREFIX)
        for line in response_lines
    )


def _motion(frames=12, joints=22):
    rotations = np.broadcast_to(
        np.eye(3, dtype=np.float32), (frames, joints, 3, 3)
    ).copy()
    roots = np.zeros((frames, 3), dtype=np.float32)
    roots[:, 0] = np.linspace(0.0, 1.0, frames, dtype=np.float32)
    roots[:, 2] = np.linspace(0.0, 0.2, frames, dtype=np.float32)
    return {
        "posed_joints": np.zeros((frames, joints, 3), dtype=np.float32),
        "global_rot_mats": rotations.copy(),
        "local_rot_mats": rotations.copy(),
        "foot_contacts": np.zeros((frames, 4), dtype=bool),
        "smooth_root_pos": roots.copy(),
        "root_positions": roots.copy(),
        "global_root_heading": np.tile(
            np.array((0.0, 1.0), dtype=np.float32), (frames, 1)
        ),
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


class _FakeRuntime:
    resolved_model_name = "kimodo-smplx-rp"
    fps = 30
    device = "cuda:0"

    def __init__(self, *, failing_seed=None, generated_frames=None):
        self.failing_seed = failing_seed
        self.generated_frames = generated_frames
        self.generated_seeds = []

    def generate(self, request, seed):
        self.generated_seeds.append(seed)
        if seed == self.failing_seed:
            raise RuntimeError("candidate generation failed")
        frames = (
            request.total_frames
            if self.generated_frames is None
            else self.generated_frames
        )
        return _motion(frames)

    def save_motion(self, motion, output_path):
        np.savez(output_path, **motion)

    def export_amass(self, motion, output_path):
        _split_amass(output_path, len(motion["root_positions"]))


def _write_request(tmp_path, document=None):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(document or _request_document()), encoding="utf-8")
    return path


def test_module_import_keeps_torch_and_official_kimodo_lazy():
    assert "torch" not in kimodo_runtime.__dict__
    assert "load_model" not in kimodo_runtime.__dict__
    assert "kimodo.constraints" not in sys.modules


def test_runtime_module_does_not_eagerly_import_indoor_generation_dependencies():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import perpetua.pipelines.shared.kimodo.runtime; "
                "assert 'perpetua.pipelines.indoor.environment' not in sys.modules; "
                "assert 'gin' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_json_and_npz_requests_share_the_strict_schema(tmp_path):
    json_path = _write_request(tmp_path)
    json_request = kimodo_runtime.load_runtime_request(json_path)
    assert json_request.output_dir == (tmp_path / "output").resolve()
    assert json_request.prompts == (
        "A person walks forward.",
        "The person turns smoothly.",
    )
    assert json_request.segment_frames == (6, 6)
    assert json_request.num_transition_frames == 2
    assert json_request.total_frames == 12
    assert json_request.constraint.frame_indices == tuple(range(12))

    tuple_document = _request_document()
    tuple_document["prompts"] = tuple(tuple_document["prompts"])
    tuple_document["segment_frames"] = tuple(tuple_document["segment_frames"])
    tuple_request = kimodo_runtime.KimodoRuntimeRequest.from_mapping(
        tuple_document, request_directory=tmp_path
    )
    assert tuple_request.prompts == json_request.prompts
    assert tuple_request.segment_frames == json_request.segment_frames

    document = _request_document("npz-output")
    npz_path = tmp_path / "request.npz"
    np.savez(
        npz_path,
        **{
            key: (
                json.dumps(value)
                if key == "constraint"
                else np.asarray("")
                if key == "continuation_motion_path" and value is None
                else np.asarray(value)
            )
            for key, value in document.items()
        },
    )
    npz_request = kimodo_runtime.load_runtime_request(npz_path)
    assert npz_request.to_dict() == {
        **json_request.to_dict(),
        "output_dir": str((tmp_path / "npz-output").resolve()),
    }


def test_request_rejects_schema_v1_and_legacy_fields(tmp_path):
    document = _request_document()
    document["schema_version"] = 1
    with pytest.raises(ValueError, match="schema_version must equal 3"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )

    document = _request_document()
    document["prompt"] = document.pop("prompts")[0]
    document["content_frames"] = sum(document.pop("segment_frames"))
    document.pop("num_transition_frames")
    with pytest.raises(ValueError, match="request fields mismatch"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )


def test_request_rejects_invalid_multi_prompt_fields(tmp_path):
    document = _request_document()
    document["prompts"] = []
    with pytest.raises(ValueError, match="prompts must be a nonempty"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )

    document = _request_document()
    document["prompts"][1] = " "
    with pytest.raises(ValueError, match="prompt must be a nonempty string"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )

    document = _request_document()
    document["segment_frames"] = [6]
    with pytest.raises(ValueError, match="same length as prompts"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )

    document = _request_document()
    document["segment_frames"][0] = 0
    with pytest.raises(ValueError, match="must be at least 1"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )

    document = _request_document()
    document["segment_frames"][1] = 301
    with pytest.raises(ValueError, match="cannot exceed 300"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )

    document = _request_document()
    document["num_transition_frames"] = 6
    with pytest.raises(ValueError, match="less than every segment"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )

    document = _request_document()
    document["num_transition_frames"] = 0
    with pytest.raises(ValueError, match="must be at least 1"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )


def test_request_rejects_invalid_frames_seeds_and_constraint_shape(tmp_path):
    document = _request_document()
    document["candidate_seeds"] = [1, 1]
    with pytest.raises(ValueError, match="must be unique"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )

    document = _request_document()
    document["constraint"]["frame_indices"] = list(range(11))
    document["constraint"]["smooth_root_2d"] = document["constraint"]["smooth_root_2d"][
        :11
    ]
    with pytest.raises(ValueError, match="one target for every frame"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )

    document = _request_document()
    document["constraint"]["smooth_root_2d"] = [[0, 0]]
    with pytest.raises(ValueError, match="must have shape"):
        kimodo_runtime.KimodoRuntimeRequest.from_mapping(
            document, request_directory=tmp_path
        )


def test_canonical_amass_packs_standard_smplx_pose_order(tmp_path):
    source = tmp_path / "split.npz"
    output = tmp_path / "packed.npz"
    _split_amass(source, frames=3)
    kimodo_runtime.canonicalize_amass_npz(source, output)

    with np.load(output, allow_pickle=False) as data:
        assert data["poses"].shape == (3, 165)
        assert data["poses"].dtype == np.float32
        assert np.all(data["poses"][:, :3] == 1.0)
        assert np.all(data["poses"][:, 3:66] == 2.0)
        assert np.all(data["poses"][:, 66:69] == 3.0)
        assert np.all(data["poses"][:, 69:75] == 4.0)
        assert np.all(data["poses"][:, 75:] == 5.0)
        assert data["trans"].dtype == np.float32


def test_runtime_generates_sequential_candidates_and_records_all_paths(tmp_path):
    request_path = _write_request(tmp_path)
    request = kimodo_runtime.load_runtime_request(request_path)
    runtime = _FakeRuntime()
    manifest = kimodo_runtime.run_runtime(
        request, request_path=request_path, runtime=runtime
    )

    assert runtime.generated_seeds == [11, 22]
    assert manifest["status"] == "complete"
    assert manifest["completed_candidate_count"] == 2
    assert manifest["request"] == request.to_dict()
    assert set(manifest["request"]) == set(_request_document())
    assert Path(manifest["runtime_manifest_path"]).is_file()
    for candidate in manifest["candidates"]:
        assert candidate["status"] == "complete"
        assert Path(candidate["paths"]["motion_npz"]).is_file()
        assert Path(candidate["paths"]["amass_npz"]).is_file()
        assert candidate["paths"]["error_json"] is None
        with np.load(candidate["paths"]["amass_npz"], allow_pickle=False) as data:
            assert data["poses"].shape == (12, 165)


def test_runtime_validates_motion_against_total_frames(tmp_path):
    request_path = _write_request(tmp_path)
    request = kimodo_runtime.load_runtime_request(request_path)
    runtime = _FakeRuntime(generated_frames=request.segment_frames[0])
    manifest = kimodo_runtime.run_runtime(
        request, request_path=request_path, runtime=runtime
    )

    assert manifest["status"] == "failed"
    assert manifest["completed_candidate_count"] == 0
    for candidate in manifest["candidates"]:
        assert candidate["error"]["stage"] == "validate_motion"
        assert candidate["error"]["message"] == "expected 12 frames, got 6"


def test_runtime_reports_waypoint_deviation_without_rejecting_motion(tmp_path):
    request_path = _write_request(tmp_path, _request_document(candidate_seeds=(11,)))
    request = kimodo_runtime.load_runtime_request(request_path)

    class ConstraintViolatingRuntime(_FakeRuntime):
        def generate(self, request, seed):
            motion = super().generate(request, seed)
            motion["root_positions"][6, 0] = 0.9
            return motion

    manifest = kimodo_runtime.run_runtime(
        request, request_path=request_path, runtime=ConstraintViolatingRuntime()
    )

    candidate = manifest["candidates"][0]
    assert manifest["status"] == "complete"
    assert candidate["status"] == "complete"
    assert Path(candidate["paths"]["motion_npz"]).is_file()
    worst = candidate["validation"]["worst_constraint"]
    assert worst["frame_index"] == 6
    assert worst["prompt_index"] == 1
    assert worst["prompt"] == "The person turns smoothly."
    expected = np.asarray(_request_document()["constraint"]["smooth_root_2d"][6])
    generated = np.asarray(worst["generated_root_2d"])
    assert worst["expected_root_2d"] == pytest.approx(expected)
    assert worst["error_metres"] > 0.0
    assert worst["error_metres"] == pytest.approx(
        float(np.linalg.norm(generated - expected))
    )
    assert candidate["paths"]["error_json"] is None


def test_runtime_validates_the_root_trajectory_exported_to_amass(tmp_path):
    request_path = _write_request(tmp_path, _request_document(candidate_seeds=(11,)))
    request = kimodo_runtime.load_runtime_request(request_path)

    class StaleSmoothRootRuntime(_FakeRuntime):
        def generate(self, request, seed):
            motion = super().generate(request, seed)
            motion["smooth_root_pos"][6, 0] = 9.0
            return motion

    manifest = kimodo_runtime.run_runtime(
        request, request_path=request_path, runtime=StaleSmoothRootRuntime()
    )

    candidate = manifest["candidates"][0]
    assert candidate["status"] == "complete"
    assert candidate["validation"]["maximum_root_constraint_error_metres"] < 0.05
    assert candidate["validation"]["maximum_reported_smooth_root_error_metres"] > 8.0


def test_runtime_keeps_processing_after_one_candidate_error(tmp_path):
    request_path = _write_request(tmp_path)
    request = kimodo_runtime.load_runtime_request(request_path)
    runtime = _FakeRuntime(failing_seed=11)
    manifest = kimodo_runtime.run_runtime(
        request, request_path=request_path, runtime=runtime
    )

    assert runtime.generated_seeds == [11, 22]
    assert manifest["status"] == "partial"
    assert manifest["completed_candidate_count"] == 1
    failed = manifest["candidates"][0]
    assert failed["error"]["stage"] == "generate"
    error_path = Path(failed["paths"]["error_json"])
    assert error_path.is_file()
    assert (
        json.loads(error_path.read_text())["message"] == "candidate generation failed"
    )


def test_runtime_load_failure_still_writes_runtime_manifest_and_error(tmp_path):
    request_path = _write_request(tmp_path)
    request = kimodo_runtime.load_runtime_request(request_path)

    class InvalidRuntime(_FakeRuntime):
        fps = 60

    manifest = kimodo_runtime.run_runtime(
        request, request_path=request_path, runtime=InvalidRuntime()
    )

    assert manifest["status"] == "failed"
    assert manifest["completed_candidate_count"] == 0
    assert Path(manifest["runtime_manifest_path"]).is_file()
    error_path = Path(manifest["runtime_error_path"])
    assert error_path.is_file()
    assert json.loads(error_path.read_text())["stage"] == "load_nvidia_runtime"


def test_nvidia_runtime_uses_supported_model_constraint_and_call_signature():
    calls = {}

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

    class FakeTorch:
        cuda = FakeCuda()
        long = "long"
        float32 = "float32"

        @staticmethod
        def tensor(value, **kwargs):
            return SimpleNamespace(value=np.asarray(value), kwargs=kwargs)

    class FakeConstraint:
        def __init__(self, skeleton, frame_indices, smooth_root_2d, **_kwargs):
            calls["constraint_instance"] = self
            calls["constraint"] = (skeleton, frame_indices, smooth_root_2d)

    class FakeModel:
        fps = 30.0
        skeleton = object()

        def __call__(self, *args, **kwargs):
            calls["model_call"] = (args, kwargs)
            return {
                key: value[np.newaxis] for key, value in _motion(sum(args[1])).items()
            }

    model = FakeModel()

    def load_model(*args, **kwargs):
        calls["load_model"] = (args, kwargs)
        return model, "kimodo-smplx-rp"

    class FakeConverter:
        def __init__(self, **kwargs):
            calls["converter"] = kwargs

        def convert_save_npz(self, motion, path):
            _split_amass(Path(path), len(motion["root_positions"]))

    dependencies = kimodo_runtime._NvidiaDependencies(
        torch=FakeTorch,
        load_model=load_model,
        root_constraint_type=FakeConstraint,
        full_body_constraint_type=FakeConstraint,
        end_effector_constraint_type=FakeConstraint,
        seed_everything=lambda seed, deterministic: calls.setdefault(
            "seed", (seed, deterministic)
        ),
        save_kimodo_npz=lambda path, motion: np.savez(path, **motion),
        complete_motion_dict=lambda *args, **kwargs: None,
        amass_converter_type=FakeConverter,
    )
    runtime = kimodo_runtime.NvidiaKimodoRuntime(
        "nvidia/Kimodo-SMPLX-RP-v1", dependencies=dependencies
    )
    request = kimodo_runtime.KimodoRuntimeRequest.from_mapping(
        _request_document("/tmp/unused-kimodo-runtime-test"),
        request_directory=Path("/"),
    )
    result = runtime.generate(request, 11)

    assert calls["load_model"] == (
        ("nvidia/Kimodo-SMPLX-RP-v1",),
        {
            "device": "cuda:0",
            "default_family": "Kimodo",
            "return_resolved_name": True,
        },
    )
    assert calls["seed"] == (11, True)
    assert calls["constraint"][0] is model.skeleton
    np.testing.assert_array_equal(calls["constraint"][1].value, np.arange(12))
    np.testing.assert_allclose(
        calls["constraint"][2].value,
        np.column_stack(
            (
                np.linspace(0.0, 1.0, 12, dtype=np.float32),
                np.linspace(0.0, 0.2, 12, dtype=np.float32),
            )
        ),
    )
    args, kwargs = calls["model_call"]
    assert args == (
        ["A person walks forward.", "The person turns smoothly."],
        [6, 6],
        25,
    )
    assert kwargs == {
        "multi_prompt": True,
        "num_transition_frames": 2,
        "constraint_lst": [calls["constraint_instance"]],
        "num_samples": 1,
        "return_numpy": True,
        "first_heading_angle": 0.25,
        "post_processing": True,
    }
    assert result["posed_joints"].shape == (12, 22, 3)


def test_nvidia_runtime_constrains_the_next_block_to_the_accepted_tail(tmp_path):
    predecessor = tmp_path / "motion.npz"
    np.savez(predecessor, **_motion(frames=2))
    document = _request_document()
    document["continuation_motion_path"] = str(predecessor)
    request = kimodo_runtime.KimodoRuntimeRequest.from_mapping(
        document,
        request_directory=tmp_path,
    )
    calls = []

    class FakeTorch:
        long = "long"
        float32 = "float32"

        @staticmethod
        def arange(value, **kwargs):
            return SimpleNamespace(
                value=np.arange(value), kwargs=kwargs, device=kwargs["device"]
            )

        @staticmethod
        def tensor(value, **kwargs):
            return SimpleNamespace(value=np.asarray(value), kwargs=kwargs)

    class Constraint:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

        def to(self, *, device):
            calls.append(("to", device))
            return self

    class IndexTensor:
        def __init__(self, name):
            self.name = name

        def to(self, device):
            calls.append((self.name, device))
            return self

    class EndEffectorConstraint(Constraint):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.args = args
            self.kwargs = kwargs
            self.pos_indices = IndexTensor("pos_indices")
            self.rot_indices = IndexTensor("rot_indices")

        def crop_move(self):
            return type(self)(*self.args, **self.kwargs)

    runtime = object.__new__(kimodo_runtime.NvidiaKimodoRuntime)
    runtime._dependencies = SimpleNamespace(
        torch=FakeTorch,
        full_body_constraint_type=Constraint,
        end_effector_constraint_type=EndEffectorConstraint,
    )
    runtime._model = SimpleNamespace(skeleton="skeleton")
    runtime.device = "cuda:0"

    constraints = runtime._continuation_constraints(request)

    assert len(constraints) == 2
    assert calls[0][0][0] == "skeleton"
    np.testing.assert_array_equal(calls[0][0][1].value, np.arange(2))
    np.testing.assert_allclose(calls[0][0][4].value, [[0.0, 0.0], [1.0, 0.2]])
    assert calls[2][1]["joint_names"] == [
        "LeftHand",
        "RightHand",
        "LeftFoot",
        "RightFoot",
    ]
    assert calls[1] == ("to", "cuda:0")
    assert calls[3:6] == [
        ("pos_indices", "cuda:0"),
        ("rot_indices", "cuda:0"),
        ("to", "cuda:0"),
    ]
    constraints[1].crop_move()
    assert calls[7:] == [("pos_indices", "cuda:0"), ("rot_indices", "cuda:0")]
