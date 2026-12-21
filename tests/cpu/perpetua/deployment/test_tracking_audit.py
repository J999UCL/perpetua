"""Exercise audit scheduling with tiny archives and mocked check processes."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from perpetua.deployment.modal import tracking_audit
from perpetua.deployment.modal.resources import stage_resource
from perpetua.pipelines import batch_telemetry
from perpetua.pipelines.shared.tracking import flicker_audit


@pytest.fixture
def audit(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, content in {
            "tracking/tracking_manifest.json": json.dumps({
                "camera_names": ["cam"], "timeline": {"start_frame": 1},
            }).encode(),
            "tracking/dummy.npy": b"annotation",
        }.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    payload = buffer.getvalue()

    def plan(tracking_root, plan_root):
        assert (tracking_root / "dummy.npy").read_bytes() == b"annotation"
        plan_root.mkdir()
        return {"required_frames": {"cam": [0]}, "selected_observations": 1,
                "total_observations": 1}

    def read_file(path):
        if path.endswith("scene_package.json"):
            return iter([b'{"environment":{"artifacts":{"layout":null}}}'])
        return iter([b"render-array"])

    run = SimpleNamespace(summary={}, finish=lambda **kwargs: None)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **kwargs: run))
    monkeypatch.setattr(batch_telemetry, "_process_tree", lambda: (0, 0))
    monkeypatch.setattr(flicker_audit, "plan_flicker_audit", plan)
    return SimpleNamespace(
        spec={
            "name": "flicker-test", "operation": "track-audit",
            "audit_root": "audits/test", "copy_workers": 128,
            "load_workers": 2, "check_workers": 2,
            "scenes": [{"name": name, "scene_run": f"run-{name}",
                        "archive": f"batch/{name}/tracking.tar", "seed": seed}
                       for seed, name in enumerate("abcde")],
        },
        checkout=tmp_path, output=tmp_path / "scratch" / "output",
        destination=tmp_path / "published", read_file=read_file,
        read_archive=lambda path: iter([payload[:512], payload[512:]]),
    )


def _result(command, status="passed"):
    output = Path(command[command.index("--output") + 1])
    (output / "report.json").write_text(json.dumps({
        "status": status, "checks": {"visibility_mismatches": int(status == "failed")},
    }))
    return output.name


def _run(audit, *, read_archive=None, read_file=None, commit=lambda: None):
    return tracking_audit.run_tracking_audit(
        audit.spec, audit.checkout, audit.output, destination_root=audit.destination,
        read_file=read_file or audit.read_file,
        read_archive=read_archive or audit.read_archive, commit=commit,
    )


def test_audit_overlaps_two_checks_with_bounded_loading(audit, monkeypatch):
    first_checks = threading.Barrier(2)
    checking_started = threading.Event()
    next_inputs_started = threading.Event()
    first_check_finished = threading.Event()
    lock = threading.Lock()
    loaded = set()
    active_checks = 0
    peak_checks = 0

    def read_archive(path):
        name = Path(path).parent.name
        if name in "cd":
            assert checking_started.wait(5), "next scene was not loaded while checking"
        if name == "e":
            assert first_check_finished.is_set(), "loader staged more than two future scenes"
        with lock:
            loaded.add(name)
            if {"c", "d"} <= loaded:
                next_inputs_started.set()
        return audit.read_archive(path)

    def check(command, checkout, log_path):
        nonlocal active_checks, peak_checks
        name = Path(command[command.index("--output") + 1]).name
        with lock:
            active_checks += 1
            peak_checks = max(peak_checks, active_checks)
        try:
            if name in "ab":
                checking_started.set()
                first_checks.wait(timeout=5)
                assert next_inputs_started.wait(5), "loading did not overlap both checks"
                with lock:
                    assert "e" not in loaded
                first_checks.wait(timeout=5)
            _result(command)
        finally:
            with lock:
                active_checks -= 1
            if name in "ab":
                first_check_finished.set()

    commits = []
    monkeypatch.setattr(tracking_audit, "execute_tracking_command", check)
    report = _run(audit, read_archive=read_archive, commit=lambda: commits.append(True))

    assert report["status"] == "complete"
    assert report["test_status"] == "passed"
    assert report["completed"] == 5
    assert report["execution_failures"] == report["test_failures"] == 0
    assert peak_checks == 2
    assert [scene["name"] for scene in report["scenes"]] == list("abcde")
    assert all(scene["source_files"] == 4 for scene in report["scenes"])
    assert not any((audit.output.parent / "audit-inputs").iterdir())
    assert commits == [True]
    with tarfile.open(audit.destination / "audit.tar") as archive:
        assert "scenes/e/report.json" in archive.getnames()
    assert json.loads((audit.destination / "report.json").read_text())["completed"] == 5


def test_audit_mismatch_is_a_test_failure_not_an_execution_failure(audit, monkeypatch):
    audit.spec["scenes"] = audit.spec["scenes"][:3]

    def check(command, checkout, log_path):
        name = Path(command[command.index("--output") + 1]).name
        _result(command, "failed" if name == "b" else "passed")
        if name == "b":
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(tracking_audit, "execute_tracking_command", check)
    report = _run(audit)

    assert report["status"] == "complete"
    assert report["completed"] == 3
    assert report["test_status"] == "failed"
    assert report["test_failures"] == 1
    assert report["execution_failures"] == 0
    assert [scene["audit"]["status"] for scene in report["scenes"]] == ["passed", "failed", "passed"]


def test_large_scene_does_not_starve_second_scenes_file_reads(audit, monkeypatch):
    audit.spec["scenes"] = audit.spec["scenes"][:2]
    first_scene_reading = threading.Event()
    second_scene_reading = threading.Event()
    lock = threading.Lock()
    blocked_first_reads = 0

    def plan(tracking_root, plan_root):
        plan_root.mkdir()
        return {"required_frames": {"cam": list(range(70))},
                "selected_observations": 1, "total_observations": 1}

    def read_archive(path):
        if "/b/" in path:
            assert first_scene_reading.wait(5), "first scene never started its file reads"
        return audit.read_archive(path)

    def read_file(path):
        nonlocal blocked_first_reads
        if path.endswith("scene_package.json"):
            return audit.read_file(path)
        if "run-a/" in path:
            with lock:
                if not second_scene_reading.is_set():
                    blocked_first_reads += 1
            first_scene_reading.set()
            assert second_scene_reading.wait(5), "first scene filled the pool and starved the second"
        else:
            second_scene_reading.set()
        return audit.read_file(path)

    monkeypatch.setattr(flicker_audit, "plan_flicker_audit", plan)
    monkeypatch.setattr(tracking_audit, "execute_tracking_command",
                        lambda command, checkout, log_path: _result(command))
    report = _run(audit, read_archive=read_archive, read_file=read_file)

    assert report["status"] == "complete"
    assert report["completed"] == 2
    assert report["execution_failures"] == 0
    assert second_scene_reading.is_set()
    assert 1 <= blocked_first_reads <= 64
    assert [scene["source_files"] for scene in report["scenes"]] == [142, 142]


@pytest.mark.parametrize("failure", ["load", "check"])
def test_audit_continues_after_an_unexpected_scene_failure(audit, monkeypatch, failure):
    audit.spec["scenes"] = audit.spec["scenes"][:3]

    def read_file(path):
        if failure == "load" and "run-b/" in path:
            raise OSError("missing audit input")
        return audit.read_file(path)

    def check(command, checkout, log_path):
        name = Path(command[command.index("--output") + 1]).name
        if failure == "check" and name == "b":
            raise subprocess.CalledProcessError(2, command)
        _result(command)

    monkeypatch.setattr(tracking_audit, "execute_tracking_command", check)
    report = _run(audit, read_file=read_file)

    assert report["status"] == "partial"
    assert report["test_status"] == "incomplete"
    assert report["completed"] == 2
    assert report["execution_failures"] == 1
    assert report["test_failures"] == 0
    assert [scene["status"] for scene in report["scenes"]] == ["complete", "failed", "complete"]
    assert report["scenes"][1]["error"]


def test_audit_uses_two_cpu_cores_and_eight_gib_without_gpu():
    resource = stage_resource("tracking_audit").function_options()
    assert resource["cpu"] == 2
    assert resource["memory"] == 8192
    assert "gpu" not in resource
