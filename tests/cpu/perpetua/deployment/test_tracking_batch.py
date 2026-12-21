"""Exercise batch scheduling and publication without Modal or tracking work."""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from perpetua.deployment.modal import runtime
from perpetua.pipelines import batch_telemetry
from perpetua.pipelines.shared.tracking import inputs


@pytest.fixture
def batch(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "original.txt").write_text("unchanged")
    monkeypatch.setattr(runtime, "DATA_ROOT", source)
    monkeypatch.setattr(batch_telemetry, "monitor_resources", lambda *_args: None)
    run = SimpleNamespace(summary={}, log=lambda *_args, **_kwargs: None,
                          finish=lambda **_kwargs: None)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **_kwargs: run))
    spec = {
        "name": "remaining-scenes", "operation": "track-batch",
        "batch_root": "batches/test-20260929", "source_commit": "local-commit",
        "image": "test-image", "points_per_view": 5120,
        "actor_fraction": 0.3, "actor_oversample_factor": 2.0, "copy_workers": 8,
        "scenes": [
            {"name": name, "scene_run": f"run-{name}", "seed": seed}
            for name, seed in (("a", 101), ("b", 202), ("c", 303))
        ],
    }
    read_paths = []

    def read_file(path):
        read_paths.append(path)
        return iter([b"source", b" bytes"])

    return SimpleNamespace(
        spec=spec, source=source, output=tmp_path / "scratch" / "batch",
        destination=tmp_path / "published", checkout=tmp_path,
        read_file=read_file, read_paths=read_paths,
    )


def _option(command, option):
    return command[command.index(option) + 1]


def _prepared(scene_root, render_root, output_root, *, copy_files, workers,
              progress_callback=None, copy_file=None):
    assert scene_root.parent == render_root.parent
    assert copy_files is True
    assert workers == 8
    output_root.mkdir(parents=True)
    (output_root / "ready").write_text(scene_root.parent.name)
    if progress_callback is not None:
        progress_callback({"phase": "prepared inputs", "completed_files": 1, "total_files": 1})
    return output_root


def _execute(track):
    def execute(command, checkout, log_path):
        if "prepare-actor-surfaces" in command:
            assert Path(_option(command, "--inputs"), "ready").is_file()
        else:
            track(command, checkout, log_path)
    return execute


def _tracked(command, checkout, log_path):
    assert Path(_option(command, "--inputs"), "ready").is_file()
    output = Path(_option(command, "--output-root"))
    output.mkdir(parents=True)
    (output / "annotation.npy").write_bytes(b"annotation")
    (output / "tracking_manifest.json").write_text(json.dumps({"point_count": 3}))
    (output / "audit.json").write_text(json.dumps({"point_count": 3}))
    work = Path(_option(command, "--work-root"))
    work.mkdir(parents=True)
    (work / "checkpoint.json").write_text("{}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("tracking complete\n")


def test_batch_prefetches_one_scene_while_tracking_current_scene(batch, monkeypatch):
    second_started = threading.Event()
    release_second = threading.Event()
    third_started = threading.Event()
    first_finished = threading.Event()
    lock = threading.Lock()
    active = {"prepare": 0, "track": 0}
    peaks = {"prepare": 0, "track": 0}
    tracked_seeds = []
    prepared = {}

    def prepare(scene_root, render_root, output_root, **kwargs):
        name = scene_root.parent.name
        with lock:
            active["prepare"] += 1
            peaks["prepare"] = max(peaks["prepare"], active["prepare"])
        try:
            if name == "run-b":
                second_started.set()
                assert release_second.wait(5), "current tracking did not overlap next preparation"
            elif name == "run-c":
                third_started.set()
                assert first_finished.is_set(), "more than one future scene was prefetched"
            prepared[name] = output_root
            return _prepared(scene_root, render_root, output_root, **kwargs)
        finally:
            with lock:
                active["prepare"] -= 1

    def track(command, checkout, log_path):
        seed = int(_option(command, "--seed"))
        with lock:
            active["track"] += 1
            peaks["track"] = max(peaks["track"], active["track"])
        try:
            assert Path(_option(command, "--inputs"), "ready").is_file()
            tracked_seeds.append(seed)
            if seed == 101:
                assert second_started.wait(5), "next input copy did not start during tracking"
                assert "run-b" not in prepared, "tracking waited for the next scene's inputs"
                assert not third_started.is_set()
                release_second.set()
            _tracked(command, checkout, log_path)
            if seed == 101:
                first_finished.set()
        finally:
            release_second.set()
            with lock:
                active["track"] -= 1

    monkeypatch.setattr(inputs, "prepare_tracking_inputs", prepare)
    monkeypatch.setattr(runtime, "execute_tracking_command", _execute(track))
    report = runtime.run_tracking_batch(
        batch.spec, batch.checkout, batch.output,
        destination_root=batch.destination, commit=lambda: None, read_file=batch.read_file,
    )

    assert report["status"] == "complete"
    assert report["completed"] == 3
    assert report["failed"] == 0
    assert tracked_seeds == [101, 202, 303]
    assert peaks == {"prepare": 1, "track": 1}
    assert [scene["name"] for scene in report["scenes"]] == ["a", "b", "c"]
    assert (batch.source / "original.txt").read_text() == "unchanged"


@pytest.mark.parametrize("failure", ["prepare", "track"])
def test_batch_reports_failed_scene_and_continues(batch, monkeypatch, failure):
    tracked_seeds = []

    def prepare(scene_root, render_root, output_root, **kwargs):
        if failure == "prepare" and scene_root.parent.name == "run-b":
            raise OSError("missing scene inputs")
        return _prepared(scene_root, render_root, output_root, **kwargs)

    def track(command, checkout, log_path):
        seed = int(_option(command, "--seed"))
        tracked_seeds.append(seed)
        _tracked(command, checkout, log_path)
        if failure == "track" and seed == 202:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(inputs, "prepare_tracking_inputs", prepare)
    monkeypatch.setattr(runtime, "execute_tracking_command", _execute(track))
    report = runtime.run_tracking_batch(
        batch.spec, batch.checkout, batch.output,
        destination_root=batch.destination, commit=lambda: None, read_file=batch.read_file,
    )

    assert report["status"] == "partial"
    assert report["completed"] == 2
    assert report["failed"] == 1
    assert [scene["status"] for scene in report["scenes"]] == ["complete", "failed", "complete"]
    assert report["scenes"][1]["error"]
    assert tracked_seeds == ([101, 303] if failure == "prepare" else [101, 202, 303])
    with tarfile.open(batch.destination / "b" / "tracking.tar") as archive:
        names = archive.getnames()
    assert "report.json" in names
    if failure == "track":
        assert "work/checkpoint.json" in names


def test_batch_publishes_and_commits_before_removing_local_results(batch, monkeypatch):
    local_outputs = {}
    committed = set()

    def track(command, checkout, log_path):
        _tracked(command, checkout, log_path)
        seed = int(_option(command, "--seed"))
        name = next(scene["name"] for scene in batch.spec["scenes"] if scene["seed"] == seed)
        local_outputs[name] = Path(_option(command, "--output-root")).parent

    def commit():
        for name, local_output in tuple(local_outputs.items()):
            archive_path = batch.destination / name / "tracking.tar"
            if name in committed or not archive_path.exists():
                continue
            assert local_output.is_dir(), "local results were deleted before volume commit"
            with tarfile.open(archive_path) as archive:
                assert archive.extractfile("tracking/annotation.npy").read() == b"annotation"
                assert "work/checkpoint.json" not in archive.getnames()
            committed.add(name)

    monkeypatch.setattr(inputs, "prepare_tracking_inputs", _prepared)
    monkeypatch.setattr(runtime, "execute_tracking_command", _execute(track))
    report = runtime.run_tracking_batch(
        batch.spec, batch.checkout, batch.output,
        destination_root=batch.destination, commit=commit, read_file=batch.read_file,
    )

    assert report["status"] == "complete"
    assert committed == {"a", "b", "c"}
    assert all(not path.exists() for path in local_outputs.values())
    assert (batch.destination / "batch.tar").is_file()
    published_report = json.loads((batch.destination / "report.json").read_text())
    assert published_report["completed"] == 3
    assert published_report["failed"] == 0


def test_batch_keeps_local_results_when_commit_fails_and_continues(batch, monkeypatch):
    local_outputs = []
    commits = 0

    def track(command, checkout, log_path):
        _tracked(command, checkout, log_path)
        local_outputs.append(Path(_option(command, "--output-root")).parent)

    def commit():
        nonlocal commits
        commits += 1
        if commits == 1:
            raise OSError("volume commit failed")

    monkeypatch.setattr(inputs, "prepare_tracking_inputs", _prepared)
    monkeypatch.setattr(runtime, "execute_tracking_command", _execute(track))
    report = runtime.run_tracking_batch(
        batch.spec, batch.checkout, batch.output,
        destination_root=batch.destination, commit=commit, read_file=batch.read_file,
    )

    assert report["status"] == "partial"
    assert report["completed"] == 2
    assert report["failed"] == 1
    assert [scene["status"] for scene in report["scenes"]] == ["failed", "complete", "complete"]
    assert report["scenes"][0]["error"] == "volume commit failed"
    assert local_outputs[0].is_dir()
    assert all(not path.exists() for path in local_outputs[1:])


def test_batch_prepares_with_api_and_captures_only_selected_actors(batch, monkeypatch):
    batch.spec["copy_workers"] = 4
    batch.spec["scenes"][0]["capture_actor_surfaces"] = True
    prepared = []
    commands = []

    def prepare(scene_root, render_root, output_root, *, workers, copy_files,
                copy_file, progress_callback):
        assert workers == 4
        assert copy_files is True
        prepared.append(scene_root.parent.name)
        output_root.mkdir(parents=True)
        copied = output_root / "copied"
        copy_file(scene_root / "metadata.json", copied)
        assert copied.read_bytes() == b"source bytes"
        (output_root / "ready").write_text(scene_root.parent.name)
        return output_root

    execute = _execute(_tracked)

    def record_command(command, checkout, log_path):
        commands.append(command)
        execute(command, checkout, log_path)

    monkeypatch.setattr(inputs, "prepare_tracking_inputs", prepare)
    monkeypatch.setattr(runtime, "execute_tracking_command", record_command)
    report = runtime.run_tracking_batch(
        batch.spec, batch.checkout, batch.output,
        destination_root=batch.destination, commit=lambda: None, read_file=batch.read_file,
    )

    assert report["status"] == "complete"
    assert prepared == ["run-a", "run-b", "run-c"]
    assert batch.read_paths == [f"runs/indoor/run-{name}/scene/metadata.json" for name in "abc"]
    actor_commands = [command for command in commands if "prepare-actor-surfaces" in command]
    assert len(actor_commands) == 1
    command = actor_commands[0]
    assert command[0] == "/opt/perpetua/bin/python"
    assert _option(command, "--scene-package") == str(batch.source / "runs/indoor/run-a/scene")
    assert _option(command, "--render-package") == str(batch.source / "runs/indoor/run-a/render")
    assert _option(command, "--inputs").endswith("/scenes/a/inputs")
