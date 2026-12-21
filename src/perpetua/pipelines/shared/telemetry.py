"""Low-overhead structured timing for composed pipeline runs."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


def _atomic_json_write(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _rss_mib() -> float | None:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except ImportError:
        return None


@dataclass(frozen=True)
class _ActiveSpan:
    span_id: str
    stage: str
    phase: str
    parent_span_id: str | None
    started_at: float
    cpu_started_at: float
    rss_started_mib: float | None
    metrics: Mapping[str, Any]


class RunTelemetry:
    """Append process-local timing events and summarize the whole run directory."""

    def __init__(
        self,
        root: str | Path,
        *,
        domain: str,
        run_id: str,
        process: str,
        clock: Callable[[], float] = time.perf_counter,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.domain = str(domain)
        self.run_id = str(run_id)
        self.process = str(process)
        self.clock = clock
        self.wall_clock = wall_clock
        self.events_path = self.root / "events" / f"{self.process}.jsonl"
        self._stack: list[_ActiveSpan] = []
        self._last_progress_at: dict[tuple[str, str], float] = {}
        self._write("run_started")

    @contextmanager
    def span(
        self,
        stage: str,
        phase: str,
        **metrics: Any,
    ) -> Iterator[None]:
        started_at = self.clock()
        active = _ActiveSpan(
            span_id=uuid.uuid4().hex,
            stage=str(stage),
            phase=str(phase),
            parent_span_id=None if not self._stack else self._stack[-1].span_id,
            started_at=started_at,
            cpu_started_at=time.process_time(),
            rss_started_mib=_rss_mib(),
            metrics=metrics,
        )
        self._stack.append(active)
        self._write(
            "span_started",
            span_id=active.span_id,
            parent_span_id=active.parent_span_id,
            stage=active.stage,
            phase=active.phase,
            metrics=dict(metrics),
        )
        try:
            yield
        except BaseException as error:
            self._finish_span(active, status="failed", error=error)
            raise
        else:
            self._finish_span(active, status="complete")

    def progress(
        self,
        stage: str,
        phase: str,
        completed: int,
        total: int,
        **metrics: Any,
    ) -> None:
        if not 0 <= completed <= total or total <= 0:
            raise ValueError("progress must satisfy 0 <= completed <= total")
        key = (str(stage), str(phase))
        now = self.clock()
        previous = self._last_progress_at.get(key)
        if completed not in {0, total} and previous is not None and now - previous < 1.0:
            return
        self._last_progress_at[key] = now
        self._write(
            "progress",
            stage=key[0],
            phase=key[1],
            completed=int(completed),
            total=int(total),
            metrics=dict(metrics),
        )

    def event(self, stage: str, phase: str, **metrics: Any) -> None:
        self._write(
            "event",
            stage=str(stage),
            phase=str(phase),
            metrics=dict(metrics),
        )

    def finalize(self, *, status: str, **metrics: Any) -> Path:
        if self._stack:
            self._write(
                "run_finished",
                status="failed",
                metrics={
                    "reason": "telemetry finalized with unfinished spans",
                    "unfinished_spans": [span.phase for span in self._stack],
                    **metrics,
                },
            )
        else:
            self._write("run_finished", status=str(status), metrics=dict(metrics))
        return rebuild_timing_summary(self.root)

    def _finish_span(
        self,
        active: _ActiveSpan,
        *,
        status: str,
        error: BaseException | None = None,
    ) -> None:
        if not self._stack or self._stack[-1] != active:
            raise RuntimeError("telemetry spans must finish in stack order")
        self._stack.pop()
        metrics = dict(active.metrics)
        rss_finished_mib = _rss_mib()
        if active.rss_started_mib is not None and rss_finished_mib is not None:
            metrics["rss_delta_mib"] = rss_finished_mib - active.rss_started_mib
        self._write(
            "span_finished",
            span_id=active.span_id,
            parent_span_id=active.parent_span_id,
            stage=active.stage,
            phase=active.phase,
            status=status,
            wall_seconds=max(0.0, self.clock() - active.started_at),
            cpu_process_seconds=max(0.0, time.process_time() - active.cpu_started_at),
            rss_start_mib=active.rss_started_mib,
            rss_end_mib=rss_finished_mib,
            metrics=metrics,
            error=(
                None
                if error is None
                else {"type": type(error).__name__, "message": str(error)}
            ),
        )

    def _write(self, event: str, **payload: Any) -> None:
        document = {
            "schema_version": 1,
            "event": event,
            "domain": self.domain,
            "run_id": self.run_id,
            "process": self.process,
            "pid": os.getpid(),
            "timestamp_unix": self.wall_clock(),
            **payload,
        }
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(document, sort_keys=True) + "\n")
            handle.flush()


def _events(root: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for path in sorted((root / "events").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
    return events


def rebuild_timing_summary(root: str | Path) -> Path:
    """Aggregate process-local event logs into one stable timing summary."""

    timing_root = Path(root).expanduser().resolve()
    events = _events(timing_root)
    finished = [event for event in events if event.get("event") == "span_finished"]
    finished_by_id = {
        str(event["span_id"]): event
        for event in finished
        if isinstance(event.get("span_id"), str)
    }
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in finished:
        parent = event.get("parent_span_id")
        if isinstance(parent, str):
            children[parent].append(event)

    stages: dict[str, dict[str, Any]] = {}
    for stage in sorted({str(event["stage"]) for event in finished if "stage" in event}):
        stage_events = [event for event in finished if event.get("stage") == stage]
        roots = [
            event
            for event in stage_events
            if event.get("parent_span_id") not in finished_by_id
            or finished_by_id[str(event.get("parent_span_id"))].get("stage") != stage
        ]
        phases: dict[str, dict[str, Any]] = {}
        for phase in sorted({str(event["phase"]) for event in stage_events if "phase" in event}):
            entries = [event for event in stage_events if event.get("phase") == phase]
            errors = [event["error"] for event in entries if event.get("error")]
            phases[phase] = {
                "calls": len(entries),
                "seconds": sum(float(event.get("wall_seconds", 0.0)) for event in entries),
                "failed": sum(event.get("status") == "failed" for event in entries),
                "errors": errors,
            }
        inclusive = sum(float(event.get("wall_seconds", 0.0)) for event in roots)
        child_seconds = sum(
            float(child.get("wall_seconds", 0.0))
            for root_event in roots
            for child in children.get(str(root_event.get("span_id")), ())
        )
        stages[stage] = {
            "inclusive_seconds": inclusive,
            "exclusive_seconds": max(0.0, inclusive - child_seconds),
            "failed": sum(event.get("status") == "failed" for event in stage_events),
            "phases": phases,
        }

    terminal = [event for event in events if event.get("event") == "run_finished"]
    summary = {
        "schema_version": 1,
        "status": terminal[-1].get("status", "running") if terminal else "running",
        "event_count": len(events),
        "processes": sorted({str(event.get("process")) for event in events}),
        "stages": stages,
    }
    path = timing_root / "summary.json"
    _atomic_json_write(path, summary)
    return path


__all__ = ["RunTelemetry", "rebuild_timing_summary"]
