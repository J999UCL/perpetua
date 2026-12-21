from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from perpetua.pipelines.indoor import pipeline, worker
from perpetua.pipelines.indoor.adam_contract import AdamActorRoutes

EXPECTED_STAGE_ORDER = ("environment", "route", "actor", "camera", "package")


def test_pipeline_and_worker_stage_ownership_is_explicit() -> None:
    assert getattr(pipeline, "STAGE_ORDER", None) == EXPECTED_STAGE_ORDER
    assert worker.STAGES == EXPECTED_STAGE_ORDER


def test_camera_worker_accepts_an_atomically_published_retry(tmp_path: Path) -> None:
    stage_root = tmp_path / "stages" / "camera"
    output = stage_root / "output"
    output.mkdir(parents=True)
    for name in worker.CAMERA_OUTPUT_FILES:
        (output / name).write_bytes(b"complete")

    assert worker._camera_output_complete(output)
    assert worker._run_stage(
        {
            "work_root": str(tmp_path),
            "stage_inputs": {},
            "frame_count": 240,
            "camera": {},
        },
        "camera",
        stage_root,
    ) == {"output": str(output)}
    (output / "camera_recipe.json").unlink()
    assert not worker._camera_output_complete(output)


def test_injected_worker_runner_owns_command_log(tmp_path: Path, monkeypatch) -> None:
    paths = pipeline._stage_paths(tmp_path / "run", "package")
    observed = {}

    def command_runner(stage, command, log_path):
        observed.update(stage=stage, command=command, log_path=log_path)
        (paths.root / "attempt_result.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "request_digest": "request-digest",
                }
            ),
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(
        pipeline.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("local subprocess was started"),
    )
    result = pipeline._run_worker(
        Path("/opt/blender/blender"),
        tmp_path / "run" / "request.json",
        "package",
        paths,
        command_runner=command_runner,
        overwrite_output=True,
    )

    assert result["request_digest"] == "request-digest"
    assert observed["stage"] == "package"
    assert observed["command"][0] == "/opt/blender/blender"
    assert "--overwrite-output" in observed["command"]
    assert observed["log_path"] == paths.log
    assert not paths.log.exists()


def test_indoor_stage_runtime_validation_is_resource_specific(monkeypatch) -> None:
    observed = []
    manifest = {"runtime": "manifest"}
    monkeypatch.setattr(worker, "load_build_manifest", lambda: manifest)
    monkeypatch.setattr(
        worker,
        "validate_blender_base_runtime",
        lambda identity: observed.append(("base", identity)),
    )
    monkeypatch.setattr(
        worker,
        "validate_torch_runtime",
        lambda identity, *, device: observed.append(("torch", identity, device)),
    )
    monkeypatch.setattr(
        worker,
        "validate_warp_runtime",
        lambda identity, *, device: observed.append(("warp", identity, device)),
    )
    monkeypatch.setattr(
        worker,
        "validate_external_kimodo_runtime",
        lambda executable, identity: observed.append(("kimodo", identity, executable)),
    )
    document = {
        "adam_route": {"device": "cuda"},
        "camera": {"device": "cuda:0"},
        "runtime": {"kimodo_python": "/opt/kimodo/bin/python"},
    }

    expected = {
        "environment": [("base", manifest)],
        "route": [("base", manifest), ("torch", manifest, "cuda")],
        "actor": [
            ("base", manifest),
            ("kimodo", manifest, "/opt/kimodo/bin/python"),
        ],
        "camera": [
            ("base", manifest),
            ("torch", manifest, "cuda:0"),
            ("warp", manifest, "cuda:0"),
        ],
        "package": [("base", manifest)],
    }
    for stage, calls in expected.items():
        observed.clear()
        worker._validate_stage_runtime(stage, document)
        assert observed == calls


def test_package_worker_uses_shared_publisher(tmp_path: Path, monkeypatch) -> None:
    run_root = tmp_path / "run"
    stage_root = run_root / "stages" / "package"
    stage_root.mkdir(parents=True)
    output = tmp_path / "published"
    observed = {}

    def publish(request, target, *, overwrite, phase_callback):
        observed.update(request=request, target=target, overwrite=overwrite)
        phase_callback("package assembly")
        return SimpleNamespace(root=target)

    monkeypatch.setattr(pipeline, "_publish_package", publish)
    document = {
        "work_root": str(run_root),
        "output": str(output),
        "frame_count": 1,
        "stage_inputs": {},
    }
    details = worker._run_stage(
        document,
        "package",
        stage_root,
        overwrite_output=True,
    )

    assert details == {"output": str(output)}
    assert observed == {
        "request": document,
        "target": output,
        "overwrite": True,
    }


def test_route_stage_declares_plan_and_optional_visualization_artifacts() -> None:
    artifact_names = getattr(pipeline, "_stage_artifact_names", None)
    assert callable(artifact_names), "stage-aware artifact resolution is not implemented"

    assert artifact_names(
        "route",
        {"route": {"write_visualization": False}},
    ) == pipeline.STAGE_ARTIFACTS["route"]
    assert artifact_names(
        "route",
        {"route": {"write_visualization": True}},
    ) == (*pipeline.STAGE_ARTIFACTS["route"], "navigation_floorplan.png")


def test_stage_checkpoints_use_the_checkpoint_filename(tmp_path: Path) -> None:
    paths = pipeline._stage_paths(tmp_path / "run", "route")

    assert paths.marker.name == "checkpoint.json"


def test_actor_checkpoint_binds_environment_and_route_inputs(tmp_path: Path) -> None:
    assert "route" in pipeline.STAGE_ARTIFACTS
    run_root = tmp_path / "run"
    environment = run_root / "stages" / "environment" / "output"
    route = run_root / "stages" / "route" / "output"
    environment.mkdir(parents=True)
    route.mkdir(parents=True)
    for name in pipeline.STAGE_ARTIFACTS["environment"]:
        (environment / name).write_text(name, encoding="utf-8")
    for name in pipeline.STAGE_ARTIFACTS["route"]:
        (route / name).write_text("{}", encoding="utf-8")

    records = pipeline._stage_input_records(
        pipeline._stage_paths(run_root, "actor"),
        "actor",
    )

    assert "route/adam_route_plan.json" in records
    assert records["route/adam_route_plan.json"]["path"] == (
        "stages/route/output/adam_route_plan.json"
    )


def test_actor_worker_receives_the_accepted_route_plan(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run_root = tmp_path / "run"
    environment = run_root / "stages" / "environment" / "output"
    route = run_root / "stages" / "route" / "output"
    actor_root = run_root / "stages" / "actor"
    environment.mkdir(parents=True)
    route.mkdir(parents=True)
    actor_root.mkdir(parents=True)
    route_plan = route / "adam_route_plan.json"
    route_plan.write_text(
        json.dumps(
            {
                "planner": "adam",
                "trajectories_world": [
                    [[float(frame), 0.0, 0.0] for frame in range(120)]
                ],
                "clearance_metres": [[1.0] * 120],
                "layer": 0,
                "diagnostics": {},
            }
        ),
        encoding="utf-8",
    )
    observed = {}

    def fake_prepare(input_dir, output_dir, config, **kwargs):
        observed.update(
            input=input_dir,
            output=output_dir,
            config=config,
            kwargs=kwargs,
        )

    monkeypatch.setattr(worker, "prepare_actor_scene", fake_prepare)
    worker._run_stage(
            {
                "work_root": str(run_root),
                "frame_count": 120,
                "actor": {"seed": 4},
            "indoor": {"seed": 4},
            "route": {},
            "runtime": {
                "kimodo_python": str(tmp_path / "kimodo"),
                "smplx_addon_zip": str(tmp_path / "smplx.zip"),
            },
        },
        "actor",
        actor_root,
    )

    assert observed["input"] == environment
    assert observed["kwargs"]["route_plan_path"] == route_plan


def _write_request(run_root: Path, document: dict | None = None) -> Path:
    request_path = run_root / "request.json"
    request_path.write_text(
        json.dumps(document or {"route": {"write_visualization": False}}),
        encoding="utf-8",
    )
    return request_path


def _write_route_artifacts(output: Path) -> None:
    for name in pipeline.STAGE_ARTIFACTS["route"]:
        (output / name).write_text("{}", encoding="utf-8")


def test_completed_route_checkpoint_is_reused_without_replanning(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert "route" in pipeline.STAGE_ARTIFACTS
    run_root = tmp_path / "run"
    environment = run_root / "stages" / "environment" / "output"
    environment.mkdir(parents=True)
    for name in pipeline.STAGE_ARTIFACTS["environment"]:
        (environment / name).write_text(name, encoding="utf-8")
    request_path = _write_request(run_root)
    paths = pipeline._stage_paths(run_root, "route")
    paths.output.mkdir(parents=True)
    _write_route_artifacts(paths.output)
    pipeline._write_stage_marker(paths, "route", "digest", "stage-digest")
    monkeypatch.setattr(
        pipeline,
        "_run_worker",
        lambda *_args, **_kwargs: pytest.fail("completed route was replanned"),
    )

    resumed = pipeline._ensure_stage(
        tmp_path / "blender",
        request_path,
        run_root,
        "route",
        "digest",
        "stage-digest",
        resume=True,
        work_parent=tmp_path,
        output_name="run",
    )

    assert resumed == paths
    checkpoint = json.loads(paths.marker.read_text(encoding="utf-8"))
    assert checkpoint["stage"] == "route"
    assert checkpoint["stage_digest"] == "stage-digest"


def test_completed_stage_ignores_provenance_hashes_and_legacy_records(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run_root = tmp_path / "run"
    environment = run_root / "stages" / "environment" / "output"
    environment.mkdir(parents=True)
    for name in pipeline.STAGE_ARTIFACTS["environment"]:
        (environment / name).write_text(name, encoding="utf-8")
    request_path = _write_request(run_root)
    paths = pipeline._stage_paths(run_root, "route")
    paths.output.mkdir(parents=True)
    _write_route_artifacts(paths.output)
    pipeline._write_stage_marker(paths, "route", "digest", "stage-digest")
    marker = json.loads(paths.marker.read_text(encoding="utf-8"))
    for record in (*marker["inputs"].values(), *marker["artifacts"].values()):
        record["sha256"] = "0" * 64
    marker["inputs"]["environment/scene_quality.json"] = {
        "path": "stages/environment/output/scene_quality.json",
        "sha256": "1" * 64,
    }
    paths.marker.write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.setattr(
        pipeline,
        "_run_worker",
        lambda *_args, **_kwargs: pytest.fail("completed route was replanned"),
    )

    resumed = pipeline._ensure_stage(
        tmp_path / "blender",
        request_path,
        run_root,
        "route",
        "digest",
        "stage-digest",
        resume=True,
        work_parent=tmp_path,
        output_name="run",
    )

    assert resumed == paths


def test_same_root_resume_does_not_hash_stage_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run_root = tmp_path / "run"
    environment = run_root / "stages" / "environment" / "output"
    environment.mkdir(parents=True)
    for name in pipeline.STAGE_ARTIFACTS["environment"]:
        (environment / name).write_text(name, encoding="utf-8")
    request_path = _write_request(run_root)
    paths = pipeline._stage_paths(run_root, "route")
    paths.output.mkdir(parents=True)
    _write_route_artifacts(paths.output)
    pipeline._write_stage_marker(paths, "route", "digest", "stage-digest")
    monkeypatch.setattr(
        pipeline,
        "file_sha256",
        lambda _path: pytest.fail("resume hashed a completed stage file"),
    )
    monkeypatch.setattr(
        pipeline,
        "_run_worker",
        lambda *_args, **_kwargs: pytest.fail("completed route was replanned"),
    )

    resumed = pipeline._ensure_stage(
        tmp_path / "blender",
        request_path,
        run_root,
        "route",
        "digest",
        "stage-digest",
        resume=True,
        work_parent=tmp_path,
        output_name="run",
    )

    assert resumed == paths


def _completed_route_run(tmp_path: Path, run_name: str, *, request_digest: str) -> Path:
    """Build a work directory with a completed environment+route pair,
    sharing the route stage_digest "route-stage-digest" across callers."""

    run_root = tmp_path / run_name
    environment = run_root / "stages" / "environment" / "output"
    environment.mkdir(parents=True)
    for name in pipeline.STAGE_ARTIFACTS["environment"]:
        (environment / name).write_text(name, encoding="utf-8")
    _write_request(run_root)
    paths = pipeline._stage_paths(run_root, "route")
    paths.output.mkdir(parents=True)
    _write_route_artifacts(paths.output)
    pipeline._write_stage_marker(
        paths, "route", request_digest, "route-stage-digest"
    )
    return run_root


def test_route_checkpoint_carries_forward_from_a_sibling_work_directory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A stage completed under a different whole-run digest (e.g. because a
    later, unrelated stage's config changed) is hard-linked into the new
    run_root instead of being rerun, as long as its own stage_digest and
    recorded content hashes still check out."""

    old_run = _completed_route_run(tmp_path, "output-old111111111", request_digest="digest-old")
    new_run = tmp_path / "output-new222222222"
    new_run.mkdir(parents=True)
    environment = new_run / "stages" / "environment" / "output"
    environment.mkdir(parents=True)
    for name in pipeline.STAGE_ARTIFACTS["environment"]:
        (environment / name).write_text(name, encoding="utf-8")
    request_path = _write_request(new_run)
    monkeypatch.setattr(
        pipeline,
        "_run_worker",
        lambda *_args, **_kwargs: pytest.fail("route was replanned instead of reused"),
    )

    resumed = pipeline._ensure_stage(
        tmp_path / "blender",
        request_path,
        new_run,
        "route",
        "digest-new",
        "route-stage-digest",
        resume=False,
        work_parent=tmp_path,
        output_name="output",
    )

    assert (resumed.output / "adam_route_plan.json").read_text(encoding="utf-8") == "{}"
    checkpoint = json.loads(resumed.marker.read_text(encoding="utf-8"))
    assert checkpoint["stage_digest"] == "route-stage-digest"
    assert checkpoint["request_digest"] == "digest-new"
    old_paths = pipeline._stage_paths(old_run, "route")
    assert (resumed.output / "adam_route_plan.json").stat().st_ino == (
        old_paths.output / "adam_route_plan.json"
    ).stat().st_ino


def _source_upgrade_request(run_root: Path, pipeline_commit: str) -> dict:
    return {
        "schema_version": 3,
        "request_digest": pipeline_commit,
        "work_root": str(run_root),
        "output": str(run_root.parent / "scene"),
        "stage_inputs": {
            stage: str(run_root / "stages" / stage / "output")
            for stage in ("environment", "route", "actor", "camera")
        },
        "frame_count": 240,
        "indoor": {"seed": 7, "room_type": "LivingRoom"},
        "route": {"navigation_cell_size": 0.1},
        "adam_route": {"actor_count": 4},
        "actor": {"seed": 7},
        "runtime": {"kimodo_python": "/opt/perpetua/bin/python"},
        "camera": {"seed": 7},
        "single_room_sdf_adam": {"iterations": 500},
        "identity": {
            "image": {"digest": "runtime"},
            "sources": {
                "pipeline": {"commit": pipeline_commit},
                "infinigen": {"commit": "infinigen"},
            },
        },
    }


def test_explicit_resume_carries_stage_across_pipeline_source_upgrade(
    tmp_path: Path,
    monkeypatch,
) -> None:
    old_run = tmp_path / "scene-old111111111"
    environment = old_run / "stages" / "environment" / "output"
    environment.mkdir(parents=True)
    for name in pipeline.STAGE_ARTIFACTS["environment"]:
        (environment / name).write_text(name, encoding="utf-8")
    _write_request(old_run, _source_upgrade_request(old_run, "old-commit"))
    old_paths = pipeline._stage_paths(old_run, "route")
    old_paths.output.mkdir(parents=True)
    _write_route_artifacts(old_paths.output)
    pipeline._write_stage_marker(
        old_paths,
        "route",
        "old-commit",
        "old-stage-digest",
    )

    new_run = tmp_path / "scene-new222222222"
    new_run.mkdir()
    environment = new_run / "stages" / "environment" / "output"
    environment.mkdir(parents=True)
    for name in pipeline.STAGE_ARTIFACTS["environment"]:
        (environment / name).write_text(name, encoding="utf-8")
    request_path = _write_request(
        new_run,
        _source_upgrade_request(new_run, "new-commit"),
    )
    monkeypatch.setattr(
        pipeline,
        "_run_worker",
        lambda *_args, **_kwargs: pytest.fail("route was replanned after source upgrade"),
    )

    resumed = pipeline._ensure_stage(
        tmp_path / "blender",
        request_path,
        new_run,
        "route",
        "new-commit",
        "new-stage-digest",
        resume=True,
        work_parent=tmp_path,
        output_name="scene",
    )

    marker = json.loads(resumed.marker.read_text(encoding="utf-8"))
    assert marker["request_digest"] == "new-commit"
    assert marker["stage_digest"] == "new-stage-digest"
    assert (resumed.output / "adam_route_plan.json").stat().st_ino == (
        old_paths.output / "adam_route_plan.json"
    ).stat().st_ino


def test_tampered_sibling_route_output_is_not_carried_forward(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A stage_digest match alone is not enough -- if the sibling's recorded
    content no longer matches its actual files, it must not be reused."""

    old_run = _completed_route_run(tmp_path, "output-old111111111", request_digest="digest-old")
    old_paths = pipeline._stage_paths(old_run, "route")
    (old_paths.output / "adam_route_plan.json").write_text(
        "tampered after completion", encoding="utf-8"
    )

    new_run = tmp_path / "output-new222222222"
    new_run.mkdir(parents=True)
    environment = new_run / "stages" / "environment" / "output"
    environment.mkdir(parents=True)
    for name in pipeline.STAGE_ARTIFACTS["environment"]:
        (environment / name).write_text(name, encoding="utf-8")
    request_path = _write_request(new_run)
    replanned = {}

    def fake_run_worker(*_args, **_kwargs):
        replanned["called"] = True
        paths = pipeline._stage_paths(new_run, "route")
        paths.root.mkdir(parents=True, exist_ok=True)
        paths.output.mkdir(parents=True, exist_ok=True)
        _write_route_artifacts(paths.output)
        return {"request_digest": "digest-new"}

    monkeypatch.setattr(pipeline, "_run_worker", fake_run_worker)

    pipeline._ensure_stage(
        tmp_path / "blender",
        request_path,
        new_run,
        "route",
        "digest-new",
        "route-stage-digest",
        resume=False,
        work_parent=tmp_path,
        output_name="output",
    )

    assert replanned.get("called") is True


def test_saved_route_plan_round_trips_for_actor_stage(tmp_path: Path) -> None:
    document = {
        "planner": "adam",
        "trajectories_world": [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        "clearance_metres": [[2.0, 2.0]],
        "layer": 0,
        "diagnostics": {"planning_room_ids": ["room"]},
    }
    path = tmp_path / "adam_route_plan.json"
    path.write_text(json.dumps(document))
    loaded = AdamActorRoutes.load(path)
    np.testing.assert_array_equal(loaded.trajectories_world, document["trajectories_world"])
    assert loaded.actor_route(0).room_ids == ("room",)
