from __future__ import annotations

import sys
from types import SimpleNamespace

from perpetua.pipelines.shared.observability import log_stage_completion


def test_wandb_is_not_imported_without_a_configured_project(monkeypatch) -> None:
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.delitem(sys.modules, "wandb", raising=False)

    log_stage_completion("render", "/tmp/render_manifest.json")

    assert "wandb" not in sys.modules


def test_completed_stage_is_logged_when_wandb_is_configured(monkeypatch) -> None:
    events: dict[str, object] = {}
    run = SimpleNamespace(
        summary={},
        log=lambda payload: events.setdefault("log", payload),
        finish=lambda: events.setdefault("finished", True),
    )

    def initialize(**kwargs):
        events["init"] = kwargs
        return run

    monkeypatch.setenv("WANDB_PROJECT", "point-tracking")
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=initialize))

    log_stage_completion("indoor-generation", "/tmp/scene_package.json")

    assert events == {
        "init": {"project": "point-tracking", "job_type": "indoor-generation"},
        "log": {"pipeline/stage_complete": 1},
        "finished": True,
    }
    assert run.summary == {
        "pipeline/result": "/tmp/scene_package.json",
        "pipeline/status": "complete",
    }
