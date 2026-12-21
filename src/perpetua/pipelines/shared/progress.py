"""Shared progress snapshots and terminal dashboard for composed pipelines."""

from __future__ import annotations

import json
import os
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .telemetry import RunTelemetry

PROGRESS_FORMAT = "perpetua_progress"
PROGRESS_SCHEMA_VERSION = 1


def _atomic_json_write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _duration_text(seconds: float | None) -> str:
    if seconds is None:
        return "estimating"
    remaining = max(0, round(seconds))
    hours, remaining = divmod(remaining, 3600)
    minutes, seconds = divmod(remaining, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def _humanize(value: object) -> str:
    """Turn protocol identifiers into concise operator-facing labels."""

    text = str(value).replace("_", " ").replace("-", " ").strip()
    return " ".join(text.split())


def _stage_label(stage: object) -> str:
    return _humanize(stage).capitalize()


def _display_context(details: Mapping[str, Any]) -> str:
    """Select small, actionable context from the complete snapshot diagnostics."""

    labels = {
        "attempt": "attempt",
        "attempts": "attempts",
        "retry": "retry",
        "frame": "frame",
        "frame_start": "frames",
        "frame_end": "to",
        "camera": "camera",
        "camera_name": "camera",
        "waypoints": "waypoints",
        "waypoint_count": "waypoints",
        "valid_candidates": "valid candidates",
        "candidates": "candidates",
        "loss": "loss",
    }
    context: list[str] = []
    for key, label in labels.items():
        value = details.get(key)
        if value is not None:
            context.append(f"{label} {value}")
    return " · ".join(context[:3])


class PipelineProgressReporter:
    """Write one atomic progress snapshot for a staged pipeline."""

    def __init__(
        self,
        path: Path,
        *,
        stages: Sequence[str],
        completed_stages: Sequence[str] = (),
        history_path: Path | None = None,
        profile: str | None = None,
        log_path: Path | None = None,
        telemetry: RunTelemetry | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = Path(path)
        self.stages = tuple(stages)
        self.history_path = history_path
        self.profile = profile
        self.log_path = None if log_path is None else Path(log_path)
        self.telemetry = telemetry
        self.clock = clock
        self._completed = list(completed_stages)
        self._current_stage: str | None = None
        self._stage_started_at: float | None = None
        self._phase: str | None = None
        self._phase_started_at: float | None = None
        self._run_started_at = self.clock()
        self._completed_durations: dict[str, float] = {}
        self._stage_scope: Any = None
        self._phase_scope: Any = None
        self._units: tuple[int, int] | None = None
        self._details: dict[str, Any] = {}
        self._last_write_at: float | None = None
        self._history = self._load_history()
        self._write(force=True)

    def stage_started(self, stage: str, *, log_path: Path | None = None) -> None:
        if stage not in self.stages:
            raise ValueError(f"stage {stage!r} is not in this run")
        if log_path is not None:
            self.log_path = Path(log_path)
        self._current_stage = stage
        self._stage_started_at = self.clock()
        self._completed_durations.pop(stage, None)
        self._phase = None
        self._phase_started_at = None
        self._units = None
        self._details = {}
        if self.telemetry is not None:
            self._stage_scope = self.telemetry.span(stage, "stage")
            self._stage_scope.__enter__()
        self._write(force=True)

    def stage_completed(self, stage: str) -> None:
        if stage != self._current_stage:
            raise ValueError(f"cannot complete inactive stage {stage!r}")
        started_at = self._stage_started_at
        duration = None if started_at is None else self.clock() - started_at
        if duration is not None:
            self._record_duration(stage, duration)
            self._completed_durations[stage] = duration
        self._close_phase_scope()
        self._close_stage_scope()
        self._completed.append(stage)
        self._current_stage = None
        self._stage_started_at = None
        self._phase = "checkpoint saved"
        self._units = None
        self._details = {}
        self._write(force=True)

    def phase(self, label: str, **details: Any) -> None:
        phase_changed = label != self._phase
        if phase_changed:
            self._close_phase_scope()
            self._phase_started_at = self.clock()
            self._units = None
            if self.telemetry is not None and self._current_stage is not None:
                self._phase_scope = self.telemetry.span(
                    self._current_stage,
                    label,
                    **details,
                )
                self._phase_scope.__enter__()
        self._phase = label
        self._details = details
        self._write(force=phase_changed)

    def units(
        self,
        completed: int,
        total: int,
        label: str | None = None,
        **details: Any,
    ) -> None:
        if completed < 0 or total <= 0 or completed > total:
            raise ValueError("progress units must satisfy 0 <= completed <= total")
        phase_changed = label is not None and label != self._phase
        if phase_changed:
            self.phase(label, **details)
        self._units = (completed, total)
        self._details = details
        if self.telemetry is not None and self._current_stage is not None:
            self.telemetry.progress(
                self._current_stage,
                self._phase or "running",
                completed,
                total,
                **details,
            )
        self._write(force=phase_changed)

    def failed(self, message: str) -> None:
        error = RuntimeError(message)
        self._close_phase_scope(type(error), error, error.__traceback__)
        self._close_stage_scope(type(error), error, error.__traceback__)
        self._phase = "failed"
        self._details = {"message": message}
        self._write(force=True)

    def retryable(self, message: str, **details: Any) -> None:
        """Record an expected retry without presenting it as a fatal failure."""

        self._close_phase_scope()
        self._close_stage_scope()
        self._phase = "retrying"
        self._units = None
        self._details = {"message": message, "retryable": True, **details}
        self._write(force=True)

    def callback(self, event: str, name: str, **details: Any) -> None:
        """Adapt start/finish callbacks from pipeline helpers."""

        if event == "start":
            self.phase(f"Starting {_humanize(name)}", event=event, **details)
        elif event == "finish":
            self.phase(f"Finished {_humanize(name)}", event=event, **details)
        else:
            self.phase(_humanize(name), event=event, **details)

    def event_callback(self, payload: Mapping[str, Any]) -> None:
        """Adapt structured worker events to the shared snapshot."""

        kind = str(payload.get("kind", "work"))
        phase = str(payload.get("phase", "running"))
        details = {
            str(key): value
            for key, value in payload.items()
            if key not in {"kind", "phase", "completed", "total"}
        }
        if kind == "camera" and "iteration" in payload and "iterations" in payload:
            completed = (
                (int(payload["segment"]) - 1) * int(payload["iterations"])
                + int(payload["iteration"])
            )
            total = int(payload["segments"]) * int(payload["iterations"])
            self.units(completed, total, "Camera CEM", **details)
            return
        event = payload.get("event")
        if event == "start":
            label = f"Starting {_humanize(phase)}"
        elif event == "finish":
            label = f"Finished {_humanize(phase)}"
        else:
            label = f"{_humanize(kind)} · {_humanize(phase)}"
        if "completed" in payload and "total" in payload:
            self.units(
                int(payload["completed"]),
                int(payload["total"]),
                label,
                **details,
            )
            return
        self.phase(label, **details)

    def _snapshot(self) -> dict[str, Any]:
        now = self.clock()
        elapsed = (
            None
            if self._stage_started_at is None
            else max(0.0, now - self._stage_started_at)
        )
        phase_elapsed = (
            None
            if self._phase_started_at is None
            else max(0.0, now - self._phase_started_at)
        )
        stage_eta = self._stage_eta(elapsed)
        units = None
        if self._units is not None:
            completed, total = self._units
            units = {
                "completed": completed,
                "total": total,
                "percent": 100.0 * completed / total,
            }
        return {
            "schema_version": PROGRESS_SCHEMA_VERSION,
            "format": PROGRESS_FORMAT,
            "stages": list(self.stages),
            "completed_stages": list(self._completed),
            "current_stage": self._current_stage,
            "phase": self._phase,
            "units": units,
            "stage_elapsed_seconds": elapsed,
            "phase_elapsed_seconds": phase_elapsed,
            "stage_eta_seconds": stage_eta,
            "overall_eta_seconds": self._overall_eta(stage_eta),
            "run_elapsed_seconds": max(0.0, now - self._run_started_at),
            "completed_stage_seconds": self._completed_durations,
            "details": self._details,
            "log_path": None if self.log_path is None else str(self.log_path),
            "updated_at": time.time(),
        }

    def _stage_eta(self, elapsed: float | None) -> float | None:
        if self._units is not None:
            completed, total = self._units
            if completed and elapsed is not None and elapsed > 0:
                return elapsed * (total - completed) / completed
        if self._current_stage is None or elapsed is None:
            return 0.0 if self._current_stage is None else None
        durations = self._history.get(self._current_stage, ())
        if not durations:
            return None
        return max(0.0, statistics.median(durations) - elapsed)

    def _overall_eta(self, stage_eta: float | None) -> float | None:
        if self._current_stage is None:
            return 0.0
        if stage_eta is None:
            return None
        current_index = self.stages.index(self._current_stage)
        future = self.stages[current_index + 1 :]
        durations = []
        for stage in future:
            samples = self._history.get(stage, ())
            if not samples:
                return None
            durations.append(statistics.median(samples))
        return stage_eta + sum(durations)

    def _write(self, *, force: bool = False) -> None:
        now = self.clock()
        if (
            not force
            and self._last_write_at is not None
            and now - self._last_write_at < 1.0
        ):
            return
        _atomic_json_write(self.path, self._snapshot())
        self._last_write_at = now

    def _load_history(self) -> dict[str, list[float]]:
        if self.history_path is None or not self.history_path.is_file():
            return {}
        history: dict[str, list[float]] = {}
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("profile") != self.profile:
                continue
            stage, seconds = entry.get("stage"), entry.get("seconds")
            if (
                isinstance(stage, str)
                and isinstance(seconds, (int, float))
                and seconds >= 0
            ):
                history.setdefault(stage, []).append(float(seconds))
        return history

    def _record_duration(self, stage: str, seconds: float) -> None:
        self._history.setdefault(stage, []).append(seconds)
        if self.history_path is None:
            return
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"profile": self.profile, "stage": stage, "seconds": seconds},
                    sort_keys=True,
                )
                + "\n"
            )

    def _close_phase_scope(
        self,
        exc_type: type[BaseException] | None = None,
        exc: BaseException | None = None,
        traceback: Any = None,
    ) -> None:
        if self._phase_scope is not None:
            self._phase_scope.__exit__(exc_type, exc, traceback)
            self._phase_scope = None

    def _close_stage_scope(
        self,
        exc_type: type[BaseException] | None = None,
        exc: BaseException | None = None,
        traceback: Any = None,
    ) -> None:
        if self._stage_scope is not None:
            self._stage_scope.__exit__(exc_type, exc, traceback)
            self._stage_scope = None


class PipelineDashboard:
    """Present shared progress interactively or as clean noninteractive status lines."""

    def __init__(
        self,
        progress_path: Path,
        *,
        title: str,
        log_path: Path | None = None,
        console: Any | None = None,
    ) -> None:
        from rich.console import Console
        from rich.live import Live

        self.progress_path = Path(progress_path)
        self.title = title
        self.log_path = None if log_path is None else Path(log_path)
        self._console = Console(stderr=True) if console is None else console
        self._interactive = bool(
            self._console.is_terminal and self._console.is_interactive
        )
        self._live = (
            Live(
                self._render(),
                console=self._console,
                auto_refresh=False,
                transient=True,
            )
            if self._interactive
            else None
        )
        self._last_presented: str | None = None

    def __enter__(self) -> "PipelineDashboard":
        if self._live is not None:
            self._live.start(refresh=True)
        return self

    def __exit__(self, *_: Any) -> None:
        if self._live is not None:
            self._live.stop()

    def refresh(self) -> bool:
        """Present a snapshot only when visible progress changed.

        Returns whether anything was rendered, which keeps polling callers cheap and
        makes the no-redraw contract explicit for tests and integrations.
        """

        snapshot = self._read_snapshot()
        fingerprint = self._fingerprint(snapshot)
        if fingerprint == self._last_presented:
            return False
        self._last_presented = fingerprint
        if self._live is not None:
            self._live.update(self._render(snapshot=snapshot), refresh=True)
        else:
            self._console.print(self._status_line(snapshot))
        return True

    def watch_process(self, process: Any, *, poll_interval: float = 0.25) -> int:
        """Poll a child process while presenting its atomic progress snapshots."""

        self.refresh()
        while process.poll() is None:
            time.sleep(poll_interval)
            self.refresh()
        self.refresh()
        return int(process.returncode)

    def failure(self, returncode: int) -> None:
        snapshot = self._read_snapshot()
        if self._live is not None and self._live.is_started:
            self._live.update(
                self._render(snapshot=snapshot, returncode=returncode),
                refresh=True,
            )
            return
        active_log = self._active_log_path(snapshot)
        message = snapshot.get("details", {}).get("message") or f"Worker exited {returncode}"
        line = f"{self._timestamp()} {self.title} | failed: {message}"
        if active_log is not None:
            line += f" | log {active_log}"
        tail = self._log_tail(active_log)
        self._console.print(line)
        if tail:
            self._console.print(tail)

    def retryable(self, message: str) -> None:
        snapshot = self._read_snapshot()
        active_log = self._active_log_path(snapshot)
        line = f"{self._timestamp()} {self.title} | retrying: {message}"
        if active_log is not None:
            line += f" | log {active_log}"
        self._console.print(line)

    def success(self) -> None:
        self.refresh()

    def _read_snapshot(self) -> dict[str, Any]:
        try:
            snapshot = json.loads(self.progress_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        if (
            snapshot.get("schema_version") != PROGRESS_SCHEMA_VERSION
            or snapshot.get("format") != PROGRESS_FORMAT
        ):
            return {}
        return snapshot

    @staticmethod
    def _fingerprint(snapshot: Mapping[str, Any]) -> str:
        visible = {
            "stages": snapshot.get("stages"),
            "completed_stages": snapshot.get("completed_stages"),
            "current_stage": snapshot.get("current_stage"),
            "phase": snapshot.get("phase"),
            "units": snapshot.get("units"),
            "details": {
                key: value
                for key, value in snapshot.get("details", {}).items()
                if key in {"message", "retryable", "attempt", "retry", "frame", "camera", "loss"}
            },
        }
        return json.dumps(visible, sort_keys=True, default=str)

    @staticmethod
    def _timestamp() -> str:
        return time.strftime("%H:%M:%S")

    def _status_line(self, snapshot: Mapping[str, Any]) -> str:
        if not snapshot:
            return f"{self._timestamp()} {self.title} | waiting for progress"
        completed = set(snapshot.get("completed_stages", ()))
        current = snapshot.get("current_stage")
        stages = snapshot.get("stages", ())
        if current is None and stages and len(completed) == len(stages):
            return (
                f"{self._timestamp()} {self.title} | "
                f"{_stage_label(stages[-1])} complete | {len(completed)}/{len(stages)} stages"
            )
        stage = _stage_label(current or "worker")
        phase = snapshot.get("phase") or "starting"
        segments = [f"{self._timestamp()} {self.title} | {stage}: {phase}"]
        units = snapshot.get("units")
        if isinstance(units, Mapping):
            segments.append(f"{units['completed']}/{units['total']} ({units['percent']:.1f}%)")
        segments.append(f"elapsed {_duration_text(snapshot.get('stage_elapsed_seconds'))}")
        segments.append(f"ETA {_duration_text(snapshot.get('stage_eta_seconds'))}")
        context = _display_context(snapshot.get("details", {}))
        if context:
            segments.append(context)
        return " | ".join(segments)

    def _render(
        self,
        *,
        snapshot: Mapping[str, Any] | None = None,
        returncode: int | None = None,
    ) -> Any:
        from rich.console import Group
        from rich.panel import Panel
        from rich.text import Text

        snapshot = self._read_snapshot() if snapshot is None else snapshot
        current = snapshot.get("current_stage")
        completed = set(snapshot.get("completed_stages", ()))
        stage_lines: list[Any] = []
        for stage in snapshot.get("stages", ()):
            if stage in completed:
                completed_seconds = snapshot.get("completed_stage_seconds", {}).get(stage)
                stage_lines.append(
                    Text(
                        f"✓ {_stage_label(stage)}  complete · {_duration_text(completed_seconds)}",
                        style="green",
                    )
                )
            elif stage == current:
                units = snapshot.get("units")
                progress = "estimating"
                if units:
                    progress = (
                        f"{units['completed']}/{units['total']} "
                        f"({units['percent']:.1f}%)"
                    )
                stage_lines.append(
                    Text(
                        f"→ {_stage_label(stage)}  {progress}",
                        style="yellow",
                    )
                )
            else:
                stage_lines.append(Text(f"· {_stage_label(stage)}  waiting", style="dim"))

        if not snapshot:
            stage_lines.append(Text("Waiting for worker progress…", style="yellow"))

        details = snapshot.get("details", {})
        active_log = self._active_log_path(snapshot)
        active_line: Any = Text("Waiting for work to start", style="yellow")
        if current is not None:
            units = snapshot.get("units")
            progress = "estimating"
            if units:
                progress = f"{units['completed']}/{units['total']} ({units['percent']:.1f}%)"
            text = (
                f"{_stage_label(current)}: {snapshot.get('phase') or 'running'} · {progress} · "
                f"elapsed {_duration_text(snapshot.get('stage_elapsed_seconds'))} · "
                f"ETA {_duration_text(snapshot.get('stage_eta_seconds'))}"
            )
            context = _display_context(details)
            if context:
                text += f" · {context}"
            active_line = Text(text, style="yellow")
        footer = (
            f"Stages {len(completed)}/{len(snapshot.get('stages', ()))} complete · "
            f"Run {_duration_text(snapshot.get('run_elapsed_seconds'))} · "
            f"ETA {_duration_text(snapshot.get('overall_eta_seconds'))}"
        )
        if details.get("message"):
            footer = f"{details['message']} · {footer}"
        if returncode is not None:
            footer = f"Worker exited {returncode} · {footer}"
            return Panel(
                Group(
                    *stage_lines,
                    active_line,
                    Text(
                        self._log_tail(active_log) or "No worker log was written.",
                        style="red",
                    ),
                ),
                title=self.title,
                subtitle=footer,
                border_style="red",
            )
        return Panel(Group(*stage_lines, active_line), title=self.title, subtitle=footer)

    def _active_log_path(self, snapshot: Mapping[str, Any]) -> Path | None:
        snapshot_path = snapshot.get("log_path")
        if isinstance(snapshot_path, str) and snapshot_path:
            return Path(snapshot_path)
        return self.log_path

    @staticmethod
    def _log_tail(log_path: Path | None) -> str:
        if log_path is None:
            return ""
        try:
            return "\n".join(
                log_path.read_text(errors="replace").splitlines()[-12:]
            )
        except FileNotFoundError:
            return ""


__all__ = [
    "PROGRESS_FORMAT",
    "PROGRESS_SCHEMA_VERSION",
    "PipelineDashboard",
    "PipelineProgressReporter",
]
