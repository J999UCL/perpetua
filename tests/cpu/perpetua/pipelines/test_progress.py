from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

from rich.console import Console

from perpetua.pipelines.shared.progress import (
    PipelineDashboard,
    PipelineProgressReporter,
)


def test_reporter_writes_generic_atomic_snapshot(tmp_path) -> None:
    now = [0.0]
    progress_path = tmp_path / "progress.json"
    log_path = tmp_path / "logs" / "actor.log"
    reporter = PipelineProgressReporter(
        progress_path,
        stages=("route", "actor"),
        clock=lambda: now[0],
    )

    reporter.stage_started("actor", log_path=log_path)
    now[0] = 10.0
    reporter.units(3, 12, "generate sections", worker="kimodo")

    snapshot = json.loads(progress_path.read_text())
    assert snapshot["format"] == "perpetua_progress"
    assert snapshot["units"] == {"completed": 3, "total": 12, "percent": 25.0}
    assert snapshot["log_path"] == str(log_path)
    assert snapshot["phase"] == "generate sections"
    assert snapshot["details"] == {"worker": "kimodo"}
    assert not progress_path.with_name(f".{progress_path.name}.tmp").exists()


def test_phase_change_clears_previous_units(tmp_path) -> None:
    progress_path = tmp_path / "progress.json"
    reporter = PipelineProgressReporter(
        progress_path,
        stages=("actor",),
    )

    reporter.stage_started("actor")
    reporter.units(3, 12, "actor · generation")
    reporter.phase("actor · validation")

    snapshot = json.loads(progress_path.read_text())
    assert snapshot["phase"] == "actor · validation"
    assert snapshot["units"] is None


def test_dashboard_renders_compact_stage_list(tmp_path) -> None:
    progress_path = tmp_path / "progress.json"
    log_path = Path("/tmp/perpetua-camera.log")
    progress_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "format": "perpetua_progress",
                "stages": ["camera"],
                "completed_stages": [],
                "current_stage": "camera",
                "phase": "Adam optimization",
                "units": {"completed": 80, "total": 320, "percent": 25.0},
                "stage_elapsed_seconds": 12.0,
                "stage_eta_seconds": 36.0,
                "overall_eta_seconds": 36.0,
                "details": {"device": "cuda:0"},
                "log_path": str(log_path),
                "updated_at": 0.0,
            }
        ),
        encoding="utf-8",
    )
    dashboard = PipelineDashboard(progress_path, title="Indoor pipeline")
    console = Console(record=True, width=140)

    console.print(dashboard._render())
    rendered = console.export_text()

    assert "Camera" in rendered
    assert "80/320" in rendered
    assert "25.0%" in rendered
    assert "Adam optimization" in rendered
    assert "12s" in rendered
    assert "36s" in rendered
    assert "device=cuda:0" not in rendered
    assert str(log_path) not in rendered


def test_noninteractive_dashboard_prints_only_changed_clean_progress(tmp_path) -> None:
    progress_path = tmp_path / "progress.json"
    reporter = PipelineProgressReporter(progress_path, stages=("environment",))
    output = io.StringIO()
    console = Console(
        file=output,
        color_system=None,
        force_terminal=False,
        force_interactive=False,
    )
    dashboard = PipelineDashboard(progress_path, title="Indoor pipeline", console=console)

    with dashboard:
        reporter.stage_started("environment")
        dashboard.refresh()
        reporter.event_callback(
            {
                "kind": "infinigen",
                "event": "start",
                "phase": "rooms",
                "seed": 1007686,
                "output_path": "/tmp/scene.blend",
            }
        )
        dashboard.refresh()
        snapshot = json.loads(progress_path.read_text())
        assert snapshot["details"] == {
            "event": "start",
            "output_path": "/tmp/scene.blend",
            "seed": 1007686,
        }
        reporter.units(2, 5, "generating environment", seed=1007686)
        dashboard.refresh()
        unchanged = output.getvalue()
        dashboard.refresh()
        reporter.stage_completed("environment")
        dashboard.refresh()

    rendered = output.getvalue()
    assert "Starting rooms" in rendered
    assert "2/5" in rendered
    assert "Environment complete" in rendered
    assert rendered.index("Starting rooms") < rendered.index("2/5")
    assert unchanged == rendered[: len(unchanged)]
    assert "\x1b" not in rendered
    assert "event=start" not in rendered
    assert "seed=1007686" not in rendered
    assert "/tmp/scene.blend" not in rendered

def test_dashboard_monitors_real_child_snapshot_updates(tmp_path) -> None:
    progress_path = tmp_path / "progress.json"
    script = """
import time
from pathlib import Path
from perpetua.pipelines.shared.progress import PipelineProgressReporter

reporter = PipelineProgressReporter(Path(r'''%s'''), stages=("environment",))
reporter.stage_started("environment")
reporter.phase("loading environment")
time.sleep(0.08)
reporter.units(1, 3, "generating environment")
time.sleep(0.08)
reporter.units(3, 3, "generating environment")
reporter.stage_completed("environment")
""" % str(progress_path)
    environment = {**os.environ, "PYTHONPATH": str(Path.cwd() / "src")}
    process = subprocess.Popen([sys.executable, "-c", script], env=environment)
    output = io.StringIO()
    console = Console(
        file=output,
        color_system=None,
        force_terminal=False,
        force_interactive=False,
    )
    dashboard = PipelineDashboard(progress_path, title="Indoor pipeline", console=console)

    with dashboard:
        assert dashboard.watch_process(process, poll_interval=0.01) == 0

    rendered = output.getvalue().lower()
    assert "loading environment" in rendered
    assert "generating environment" in rendered
    assert "1/3" in rendered
    assert "environment complete" in rendered
    assert rendered.index("loading environment") < rendered.index("1/3")


def test_interactive_dashboard_uses_transient_change_driven_live_display(tmp_path) -> None:
    progress_path = tmp_path / "progress.json"
    console = Console(
        file=io.StringIO(),
        force_terminal=True,
        force_interactive=True,
    )

    dashboard = PipelineDashboard(progress_path, title="Indoor pipeline", console=console)

    assert dashboard._interactive
    assert dashboard._live.transient
    assert not dashboard._live.auto_refresh
