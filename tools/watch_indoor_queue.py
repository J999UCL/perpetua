"""Live terminal dashboard for queue_indoor_environments.py runs."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

EVENT_PREFIX = "PERPETUA_ENV_PROGRESS "
ITERATION_RE = re.compile(r"CLUTTER REPORT self\.curr_iteration=(\d+)")
ROOM_RE = re.compile(r"['\"]([a-z][a-z-]*_\d+/\d+)['\"]")
FACTORY_RE = re.compile(r"name=['\"]\d+_([^'\"]+Factory)['\"]")
SOLVE_LIMITS = {"solve_large": 300, "solve_medium": 200, "solve_small": 50}


@dataclass
class LogState:
    path: Path
    offset: int = 0
    stage: str = "starting"
    room: str | None = None
    factory: str | None = None
    solver_pass: int = 0
    iteration: int | None = None

    def update(self) -> None:
        if not self.path.is_file():
            return
        size = self.path.stat().st_size
        if size < self.offset:
            self.offset = 0
            self.stage = "starting"
            self.room = None
            self.factory = None
            self.solver_pass = 0
            self.iteration = None
        with self.path.open("r", encoding="utf-8", errors="replace") as stream:
            stream.seek(self.offset)
            for line in stream:
                self._consume(line.rstrip("\n"))
            self.offset = stream.tell()

    def _consume(self, line: str) -> None:
        if line.startswith(EVENT_PREFIX):
            try:
                event = json.loads(line.removeprefix(EVENT_PREFIX))
            except json.JSONDecodeError:
                event = None
            if isinstance(event, dict):
                stage = event.get("stage")
                if isinstance(stage, str) and stage != self.stage:
                    self.stage = stage
                    self.room = None
                    self.factory = None
                    self.solver_pass = 0
                    self.iteration = None

        room_match = ROOM_RE.search(line)
        if room_match:
            self.room = room_match.group(1)
        factory_match = FACTORY_RE.search(line)
        if factory_match:
            self.factory = factory_match.group(1)
        iteration_match = ITERATION_RE.search(line)
        if iteration_match:
            iteration = int(iteration_match.group(1))
            if self.iteration is None or iteration <= self.iteration:
                self.solver_pass += 1
            self.iteration = iteration


def _age(path: Path) -> str:
    if not path.exists():
        return "no log"
    seconds = max(0, int(time.time() - path.stat().st_mtime))
    if seconds < 60:
        return f"{seconds}s ago"
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}m {seconds:02d}s ago"


def _activity(state: LogState, coarse_stage: str) -> str:
    parts: list[str] = []
    if state.room:
        parts.append(state.room)
    if state.factory:
        parts.append(state.factory)
    limit = SOLVE_LIMITS.get(coarse_stage)
    if state.iteration is not None and limit is not None:
        parts.append(
            f"solver pass {state.solver_pass}, checkpoint {state.iteration}/{limit}"
        )
    elif state.solver_pass:
        parts.append(f"solver pass {state.solver_pass}")
    return " | ".join(parts) if parts else "waiting for detailed activity"


def _load_progress(root: Path) -> dict[str, object]:
    path = root / "progress.json"
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"status": "starting", "scenes": []}
    if not isinstance(document, dict):
        raise ValueError(f"progress file must contain an object: {path}")
    return document


def _log_path(root: Path, value: object, scene_index: int) -> Path:
    recorded = Path(str(value)) if value else Path()
    if recorded.is_file():
        return recorded
    if recorded.name:
        return root / "logs" / recorded.name
    return root / "logs" / f"scene_{scene_index:02d}.log"


def _render(root: Path, progress: dict[str, object], states: dict[int, LogState]) -> str:
    scenes = progress.get("scenes", [])
    if not isinstance(scenes, list):
        raise ValueError("progress scenes must be a list")
    lines = [
        f"Indoor generation: {root.name}",
        (
            f"Queue: {progress.get('status', 'unknown')}  "
            f"completed {progress.get('completed_scenes', 0)}/{progress.get('scene_count', len(scenes))}  "
            f"running {progress.get('running_scenes', 0)}"
        ),
        "",
    ]
    for scene in scenes:
        if not isinstance(scene, dict):
            continue
        index = int(scene["scene_index"])
        status = str(scene.get("status", "unknown"))
        attempt = int(scene.get("attempt", 0))
        maximum = int(scene.get("max_attempts", 0))
        seed = scene.get("seed", "-")
        percent = float(scene.get("scene_percent", 0.0))
        state = states[index]
        stage = str(scene.get("stage", state.stage))
        log_path = _log_path(root, scene.get("log"), index)
        failures = scene.get("failed_attempts", [])
        failure_count = len(failures) if isinstance(failures, list) else 0
        lines.extend(
            (
                f"Scene {index:02d}  {status.upper():9}  attempt {attempt}/{maximum}  seed {seed}",
                f"  Stage: {stage:24} {percent:5.1f}%  |  {_age(log_path)}",
                f"  Detail: {_activity(state, stage)}",
                f"  Failed attempts: {failure_count}",
                "",
            )
        )
    lines.append("Ctrl-C to exit dashboard; generation continues in the background.")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    arguments = parser.parse_args()
    if arguments.interval <= 0:
        raise ValueError("interval must be positive")
    root = arguments.run_root.expanduser().resolve(strict=True)
    states: dict[int, LogState] = {}
    hide_cursor = not arguments.once and sys.stdout.isatty()
    try:
        if hide_cursor:
            print("\033[?25l", end="", flush=True)
        while True:
            progress = _load_progress(root)
            scenes = progress.get("scenes", [])
            if isinstance(scenes, list):
                for scene in scenes:
                    if not isinstance(scene, dict):
                        continue
                    index = int(scene["scene_index"])
                    log = _log_path(root, scene.get("log"), index)
                    state = states.get(index)
                    if state is None or state.path != log:
                        state = LogState(log)
                        states[index] = state
                    state.update()
            dashboard = _render(root, progress, states)
            if arguments.once or not sys.stdout.isatty():
                print(dashboard, flush=True)
            else:
                print("\033[H\033[2J" + dashboard, end="", flush=True)
            if arguments.once:
                return 0
            time.sleep(arguments.interval)
    except KeyboardInterrupt:
        return 0
    finally:
        if hide_cursor:
            print("\033[?25h", end="", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
