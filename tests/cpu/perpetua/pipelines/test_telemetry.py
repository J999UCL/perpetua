from __future__ import annotations

import json

import pytest

from perpetua.pipelines.shared.telemetry import RunTelemetry


def test_telemetry_records_nested_spans_and_writes_summary(tmp_path) -> None:
    now = [0.0]
    telemetry = RunTelemetry(
        tmp_path / "timing",
        domain="indoor",
        run_id="room-001",
        process="worker-environment",
        clock=lambda: now[0],
        wall_clock=lambda: 1_700_000_000.0 + now[0],
    )

    with telemetry.span("route", "navigation", grid_cells=128):
        now[0] = 2.0
        with telemetry.span("route", "ergodic_plan", component_rank=1):
            now[0] = 5.0
    telemetry.finalize(status="complete")

    events = [
        json.loads(line)
        for line in (tmp_path / "timing" / "events" / "worker-environment.jsonl")
        .read_text()
        .splitlines()
    ]
    completed = [event for event in events if event["event"] == "span_finished"]
    assert [(event["stage"], event["phase"], event["wall_seconds"]) for event in completed] == [
        ("route", "ergodic_plan", 3.0),
        ("route", "navigation", 5.0),
    ]
    assert completed[0]["metrics"]["component_rank"] == 1

    summary = json.loads((tmp_path / "timing" / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["stages"]["route"]["inclusive_seconds"] == 5.0
    assert summary["stages"]["route"]["exclusive_seconds"] == 2.0
    assert summary["stages"]["route"]["phases"]["ergodic_plan"]["seconds"] == 3.0


def test_telemetry_closes_a_failed_span_and_preserves_error(tmp_path) -> None:
    telemetry = RunTelemetry(
        tmp_path / "timing",
        domain="indoor",
        run_id="room-001",
        process="worker-actor",
    )

    with pytest.raises(ValueError, match="bad route"):
        with telemetry.span("actor", "kimodo_runtime", attempt=2):
            raise ValueError("bad route")
    telemetry.finalize(status="failed")

    summary = json.loads((tmp_path / "timing" / "summary.json").read_text())
    phase = summary["stages"]["actor"]["phases"]["kimodo_runtime"]
    assert phase["failed"] == 1
    assert phase["errors"] == [{"type": "ValueError", "message": "bad route"}]
