import importlib.util
import json
import sys
from pathlib import Path


def _module():
    path = Path(__file__).parents[3] / "tools" / "watch_indoor_queue.py"
    spec = importlib.util.spec_from_file_location("watch_indoor_queue", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_dashboard_tracks_solver_passes_and_current_room(tmp_path):
    dashboard = _module()
    log = tmp_path / "scene.log"
    events = [
        "PERPETUA_ENV_PROGRESS "
        + json.dumps(
            {"event": "stage_started", "stage": "solve_large", "scene_percent": 11.5}
        ),
        "WARNING rels=[(..., 'living-room_0/0')] name='123_SofaFactory'",
        "CLUTTER REPORT self.curr_iteration=50",
        "CLUTTER REPORT self.curr_iteration=250",
        "CLUTTER REPORT self.curr_iteration=50",
    ]
    log.write_text("\n".join(events) + "\n", encoding="utf-8")
    state = dashboard.LogState(log)

    state.update()

    assert state.stage == "solve_large"
    assert state.room == "living-room_0/0"
    assert state.factory == "SofaFactory"
    assert state.solver_pass == 2
    assert state.iteration == 50
    assert dashboard._activity(state, "solve_large") == (
        "living-room_0/0 | SofaFactory | solver pass 2, checkpoint 50/300"
    )


def test_container_log_path_resolves_inside_host_run_root(tmp_path):
    dashboard = _module()
    expected = tmp_path / "logs" / "scene_01_attempt_01_seed_7.log"
    expected.parent.mkdir()
    expected.write_text("", encoding="utf-8")

    result = dashboard._log_path(
        tmp_path,
        "/data/work/example/logs/scene_01_attempt_01_seed_7.log",
        1,
    )

    assert result == expected
