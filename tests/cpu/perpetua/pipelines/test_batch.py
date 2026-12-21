from __future__ import annotations

import json
import sys
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from perpetua.pipelines import run_cli
from perpetua.pipelines.batch import (
    RunSpec,
    _default_command,
    run_batch,
)

FAKE_CHILD = r"""
import json
import os
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
events = Path(sys.argv[2])
delay = float(sys.argv[3])
mode = sys.argv[4]
environment_delay = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0

def record(event):
    with events.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": event, "ordinal": int(sys.argv[5]), "time": time.monotonic_ns()}) + "\n")

record("start")
time.sleep(environment_delay)
environment_marker = root / "scene-work" / "scene-test" / "stages" / "environment" / "checkpoint.json"
environment_marker.parent.mkdir(parents=True)
environment_marker.write_text(json.dumps({"stage": "environment", "status": "complete"}), encoding="utf-8")
record("environment-complete")
time.sleep(delay)
(root / "resolved-settings.json").write_text(json.dumps({
    name: os.environ.get(name)
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "TMPDIR",
        "PERPETUA_RUNTIME_TEMP_ROOT",
        "PERPETUA_RUNTIME_IDENTITY",
        "MPLCONFIGDIR",
        "PYTHONPYCACHEPREFIX",
        "WANDB_DIR",
    )
}), encoding="utf-8")
(root / "timing" / "events").mkdir(parents=True)
(root / "timing" / "summary.json").write_text(
    json.dumps({"status": "ok", "ordinal": int(sys.argv[5])}),
    encoding="utf-8",
)
(root / "progress.json").write_text(
    json.dumps({"status": "complete", "ordinal": int(sys.argv[5])}),
    encoding="utf-8",
)
if mode == "generation-failure":
    record("end")
    raise SystemExit(9)
(root / "scene").mkdir(parents=True)
(root / "scene" / "scene.blend").write_bytes(b"blend")
if mode != "publish-failure":
    (root / "dataset" / "sequence").mkdir(parents=True)
    (root / "dataset" / "dataset_manifest.json").write_text("{}", encoding="utf-8")
    (root / "dataset" / "sequence" / "arrays.npz").write_bytes(b"arrays")
    (root / "tracking-inputs.tar").write_bytes(b"inputs")
record("end")
"""


def _events(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_batch_refills_generation_slots_while_serial_publisher_syncs(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text("", encoding="utf-8")
    events = tmp_path / "events.jsonl"
    publisher_active = 0
    peak_publishers = 0
    publisher_lock = threading.Lock()

    def command(spec: RunSpec) -> tuple[str, ...]:
        assert spec.log_path.is_relative_to(tmp_path / "work" / "refill")
        assert not spec.log_path.is_relative_to(tmp_path / "published")
        delay = 0.02 if spec.ordinal == 1 else 0.18
        return (
            sys.executable,
            "-c",
            FAKE_CHILD,
            str(spec.scratch_root),
            str(events),
            str(delay),
            "success",
            str(spec.ordinal),
        )

    def sync() -> None:
        nonlocal publisher_active, peak_publishers
        with publisher_lock:
            publisher_active += 1
            peak_publishers = max(peak_publishers, publisher_active)
            with events.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps({"event": "sync-start", "time": time.monotonic_ns()})
                    + "\n"
                )
        time.sleep(0.12)
        with events.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps({"event": "sync-end", "time": time.monotonic_ns()})
                + "\n"
            )
        with publisher_lock:
            publisher_active -= 1

    result = run_batch(
        count=6,
        parallel=5,
        manifest=manifest,
        batch_name="refill",
        work_root=tmp_path / "work",
        publish_root=tmp_path / "published",
        command_factory=command,
        sync=sync,
        poll_interval=0.005,
    )

    recorded = _events(events)
    generation_events = sorted(
        (event for event in recorded if event["event"] in {"start", "end"}),
        key=lambda event: int(event["time"]),
    )
    active = 0
    peak = 0
    for event in generation_events:
        active += 1 if event["event"] == "start" else -1
        peak = max(peak, active)
    first_sync_start = next(
        int(event["time"]) for event in recorded if event["event"] == "sync-start"
    )
    first_sync_end = next(
        int(event["time"])
        for event in recorded
        if event["event"] == "sync-end" and int(event["time"]) > first_sync_start
    )
    starts_during_publish = [
        event
        for event in recorded
        if event["event"] == "start"
        and first_sync_start < int(event["time"]) < first_sync_end
    ]

    assert result.attempts == 6
    assert result.published == 6
    assert result.generation_failed == 0
    assert result.publish_failed == 0
    assert 1 < peak <= 5
    assert peak_publishers == 1
    assert starts_during_publish

    batch = json.loads((result.batch_root / "batch.json").read_text())
    assert len(batch["runs"]) == 6
    settings = [run["resolved_settings"] for run in batch["runs"]]
    assert {item["CUDA_VISIBLE_DEVICES"] for item in settings} == {"0"}
    for name in (
        "TMPDIR",
        "PERPETUA_RUNTIME_TEMP_ROOT",
        "PERPETUA_RUNTIME_IDENTITY",
        "MPLCONFIGDIR",
        "PYTHONPYCACHEPREFIX",
        "WANDB_DIR",
    ):
        assert len({item[name] for item in settings}) == 6
    assert not any(result.work_root.glob("run-*"))
    assert len(tuple((result.batch_root / "timings").iterdir())) == 6
    for timing in (result.batch_root / "timings").iterdir():
        assert (timing / "summary.json").is_file()
        assert (timing / "progress.json").is_file()


def test_batch_records_generation_and_publication_failures_and_exact_layout(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text("", encoding="utf-8")
    events = tmp_path / "events.jsonl"

    def command(spec: RunSpec) -> tuple[str, ...]:
        modes = {1: "success", 2: "generation-failure", 3: "publish-failure"}
        return (
            sys.executable,
            "-c",
            FAKE_CHILD,
            str(spec.scratch_root),
            str(events),
            "0.01",
            modes[spec.ordinal],
            str(spec.ordinal),
        )

    result = run_batch(
        count=3,
        parallel=5,
        manifest=manifest,
        batch_name="failures",
        work_root=tmp_path / "work",
        publish_root=tmp_path / "published",
        command_factory=command,
        sync=lambda: None,
        poll_interval=0.005,
    )

    assert result.as_dict()["attempts"] == 3
    assert result.published == 1
    assert result.generation_failed == 1
    assert result.publish_failed == 1
    batch = json.loads((result.batch_root / "batch.json").read_text())
    by_ordinal = {run["ordinal"]: run for run in batch["runs"]}
    assert [by_ordinal[index]["status"] for index in (1, 2, 3)] == [
        "published",
        "generation_failed",
        "publish_failed",
    ]
    assert len(list((result.batch_root / "failures").glob("*.json"))) == 2

    published_run = result.batch_root / by_ordinal[1]["output"]
    assert {path.name for path in published_run.iterdir()} == {"scene.blend", "dataset.tar", "tracking-inputs.tar"}
    assert (published_run / "scene.blend").read_bytes() == b"blend"
    assert (published_run / "tracking-inputs.tar").read_bytes() == b"inputs"
    with tarfile.open(published_run / "dataset.tar") as bundle:
        assert "./dataset_manifest.json" in bundle.getnames()
        assert "./sequence/arrays.npz" in bundle.getnames()
        assert "timing/summary.json" in bundle.getnames()
    assert not (result.work_root / "run-000001").exists()
    assert (result.work_root / "run-000002").exists()
    assert (result.work_root / "run-000003").exists()


def test_batch_serializes_environment_and_overlaps_downstream(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text("", encoding="utf-8")
    events = tmp_path / "events.jsonl"

    def command(spec: RunSpec) -> tuple[str, ...]:
        return (
            sys.executable,
            "-c",
            FAKE_CHILD,
            str(spec.scratch_root),
            str(events),
            "0.50",
            "success",
            str(spec.ordinal),
            "0.04",
        )

    result = run_batch(
        count=5,
        parallel=5,
        manifest=manifest,
        batch_name="staggered",
        work_root=tmp_path / "work",
        publish_root=tmp_path / "published",
        command_factory=command,
        sync=lambda: None,
        poll_interval=0.002,
    )

    active_environments = 0
    active_runs = 0
    peak_environments = 0
    peak_runs = 0
    for event in sorted(_events(events), key=lambda item: int(item["time"])):
        if event["event"] == "start":
            active_environments += 1
            active_runs += 1
        elif event["event"] == "environment-complete":
            active_environments -= 1
        elif event["event"] == "end":
            active_runs -= 1
        peak_environments = max(peak_environments, active_environments)
        peak_runs = max(peak_runs, active_runs)

    assert result.published == 5
    assert peak_environments == 1
    assert peak_runs == 5
    batch = json.loads((result.batch_root / "batch.json").read_text())
    assert batch["parallel"] == 5
    assert batch["environment_parallel"] == 1


def test_failed_sync_removes_uncommitted_run_directory(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text("", encoding="utf-8")
    events = tmp_path / "events.jsonl"

    def command(spec: RunSpec) -> tuple[str, ...]:
        return (
            sys.executable,
            "-c",
            FAKE_CHILD,
            str(spec.scratch_root),
            str(events),
            "0.01",
            "success",
            str(spec.ordinal),
        )

    sync_calls = 0

    def sync() -> None:
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 1:
            raise RuntimeError("volume commit failed")

    result = run_batch(
        count=1,
        manifest=manifest,
        batch_name="sync-failure",
        work_root=tmp_path / "work",
        publish_root=tmp_path / "published",
        command_factory=command,
        sync=sync,
        poll_interval=0.005,
    )

    assert result.publish_failed == 1
    assert not any((result.batch_root / "runs").iterdir())
    batch = json.loads((result.batch_root / "batch.json").read_text())
    assert batch["runs"][0]["status"] == "publish_failed"
    assert "output" not in batch["runs"][0]
    assert "volume commit failed" in batch["runs"][0]["publish_error"]


def test_default_batch_command_marks_generated_seed_random(tmp_path: Path) -> None:
    spec = RunSpec(1, "run-1", 123, tmp_path / "run", tmp_path / "run.log")
    command = tuple(_default_command(tmp_path / "manifest.toml", "deployed", None)(spec))

    assert command[-4:] == (
        "--set",
        "pipeline.seed=123",
        "--resolved-seed-source",
        "random",
    )


def test_run_cli_forwards_resolved_seed_source(tmp_path: Path, monkeypatch) -> None:
    observed = {}

    def fake_run_manifest(manifest, **options):
        observed.update(options)
        return SimpleNamespace(
            run_root=tmp_path / "run",
            scene_package=None,
            render_root=None,
            tracking_root=None,
        )

    monkeypatch.setattr(run_cli, "run_manifest", fake_run_manifest)
    assert run_cli.main(
        [
            str(tmp_path / "manifest.toml"),
            "--run-root",
            str(tmp_path / "run"),
            "--resolved-seed-source",
            "random",
            "--record-progress",
        ]
    ) == 0
    assert observed["resolved_seed_source"] == "random"
    assert observed["record_progress"] is True
