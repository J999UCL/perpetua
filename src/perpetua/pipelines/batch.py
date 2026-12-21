"""Run independent complete pipeline attempts with bounded local concurrency."""

from __future__ import annotations

import json
import os
import queue
import secrets
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

Sync = Callable[[], None]
ENVIRONMENT_CONCURRENCY = 1


@dataclass(frozen=True)
class RunSpec:
    """Paths and seed assigned to one immutable generation attempt."""

    ordinal: int
    run_id: str
    seed: int
    scratch_root: Path
    log_path: Path


CommandFactory = Callable[[RunSpec], Sequence[str]]


@dataclass(frozen=True)
class BatchResult:
    """Final durable state of a completed batch."""

    batch_name: str
    batch_root: Path
    work_root: Path
    attempts: int
    published: int
    generation_failed: int
    publish_failed: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch_name": self.batch_name,
            "batch_root": str(self.batch_root),
            "work_root": str(self.work_root),
            "attempts": self.attempts,
            "published": self.published,
            "generation_failed": self.generation_failed,
            "publish_failed": self.publish_failed,
        }


@dataclass
class _ActiveRun:
    spec: RunSpec
    process: subprocess.Popen[bytes]
    log: Any


@dataclass(frozen=True)
class _PublishTask:
    spec: RunSpec


@dataclass(frozen=True)
class _FailureTask:
    spec: RunSpec
    failure_path: Path


@dataclass(frozen=True)
class _SyncTask:
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _default_batch_name() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"batch-{timestamp}-{secrets.token_hex(3)}"


def _validate_name(name: str) -> None:
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("batch_name must be one path component")


def _sync_filesystem() -> None:
    os.sync()


def _write_json(path: Path, document: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _default_command(
    manifest: Path,
    runtime_profile: str,
    manifest_config_base: Path | None,
) -> CommandFactory:
    def command(spec: RunSpec) -> Sequence[str]:
        values = [
            sys.executable,
            "-m",
            "perpetua.cli",
            "run",
            str(manifest),
            "--run-root",
            str(spec.scratch_root),
            "--runtime-profile",
            runtime_profile,
            "--no-dashboard",
            "--record-progress",
            "--set",
            f"pipeline.seed={spec.seed}",
            "--resolved-seed-source",
            "random",
        ]
        if manifest_config_base is not None:
            values.extend(("--manifest-config-base", str(manifest_config_base)))
        return values

    return command


def _run_environment(spec: RunSpec) -> dict[str, str]:
    environment = os.environ.copy()
    runtime_root = spec.scratch_root / ".runtime"
    directories = {
        "TMPDIR": runtime_root / "tmp",
        "PERPETUA_RUNTIME_TEMP_ROOT": runtime_root,
        "MPLCONFIGDIR": runtime_root / "matplotlib",
        "PYTHONPYCACHEPREFIX": runtime_root / "pycache",
        "WANDB_DIR": runtime_root / "wandb",
    }
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    identity = runtime_root / "runtime-identity.json"
    inherited_identity = environment.get("PERPETUA_RUNTIME_IDENTITY")
    if inherited_identity is not None and Path(inherited_identity).is_file():
        shutil.copy2(inherited_identity, identity)
    environment.update({name: str(path) for name, path in directories.items()})
    environment["PERPETUA_RUNTIME_IDENTITY"] = str(identity)
    environment["CUDA_VISIBLE_DEVICES"] = "0"
    return environment


def _environment_complete(spec: RunSpec) -> bool:
    markers = tuple(
        spec.scratch_root.glob(
            "scene-work/scene-*/stages/environment/checkpoint.json"
        )
    )
    if not markers:
        return False
    if len(markers) != 1:
        raise RuntimeError(
            f"run {spec.run_id} has {len(markers)} environment checkpoints"
        )
    document = json.loads(markers[0].read_text(encoding="utf-8"))
    return document.get("stage") == "environment" and document.get("status") == "complete"


def run_batch(
    *,
    count: int,
    manifest: str | Path,
    work_root: str | Path,
    publish_root: str | Path,
    batch_name: str | None = None,
    parallel: int = 5,
    runtime_profile: str = "deployed",
    manifest_config_base: str | Path | None = None,
    sync: Sync | None = None,
    command_factory: CommandFactory | None = None,
    poll_interval: float = 0.05,
) -> BatchResult:
    """Run exactly ``count`` attempts and publish successful outputs in the background.

    Generation and publication are separate lanes. At most one live run may still be
    inside environment generation; each completed environment releases the next run
    while earlier runs continue downstream. Failed attempts are recorded and are never
    retried.
    """

    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer")
    if isinstance(parallel, bool) or not isinstance(parallel, int) or parallel <= 0:
        raise ValueError("parallel must be a positive integer")
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")

    source_manifest = Path(manifest).expanduser().resolve(strict=True)
    config_base = (
        None
        if manifest_config_base is None
        else Path(manifest_config_base).expanduser().resolve(strict=True)
    )
    name = batch_name or _default_batch_name()
    _validate_name(name)
    scratch_batch_root = Path(work_root).expanduser().resolve() / name
    batch_root = Path(publish_root).expanduser().resolve() / name
    scratch_batch_root.mkdir(parents=True, exist_ok=False)
    logs_root = scratch_batch_root / "logs"
    failures_root = scratch_batch_root / "failures"
    logs_root.mkdir()
    failures_root.mkdir()

    specs = tuple(
        RunSpec(
            ordinal=ordinal,
            run_id=f"run-{ordinal:06d}-{secrets.token_hex(4)}",
            seed=secrets.randbits(63),
            scratch_root=scratch_batch_root / f"run-{ordinal:06d}",
            log_path=logs_root / f"run-{ordinal:06d}.log",
        )
        for ordinal in range(1, count + 1)
    )
    records: dict[str, dict[str, Any]] = {
        spec.run_id: {
            "ordinal": spec.ordinal,
            "run_id": spec.run_id,
            "seed": spec.seed,
            "status": "pending",
            "scratch_root": str(spec.scratch_root),
            "log": f"logs/{spec.log_path.name}",
        }
        for spec in specs
    }
    state_lock = threading.Lock()
    started_at = _now()
    finished_at: str | None = None

    def state_document() -> dict[str, Any]:
        statuses = [record["status"] for record in records.values()]
        return {
            "schema_version": 1,
            "batch_name": name,
            "status": "complete" if finished_at is not None else "running",
            "started_at": started_at,
            "finished_at": finished_at,
            "requested_attempts": count,
            "parallel": parallel,
            "environment_parallel": ENVIRONMENT_CONCURRENCY,
            "manifest": str(source_manifest),
            "manifest_config_base": None if config_base is None else str(config_base),
            "counts": {
                "attempts": count,
                "published": statuses.count("published"),
                "generation_failed": statuses.count("generation_failed"),
                "publish_failed": statuses.count("publish_failed"),
            },
            "runs": sorted(records.values(), key=lambda record: record["ordinal"]),
        }

    def save_state() -> None:
        with state_lock:
            _write_json(scratch_batch_root / "batch.json", state_document())

    save_state()
    publish_queue: queue.Queue[
        _PublishTask | _FailureTask | _SyncTask | None
    ] = queue.Queue()
    sync_outputs = sync or _sync_filesystem
    publisher_errors: list[Exception] = []
    publisher_ready = threading.Event()

    def publisher() -> None:
        durable_logs = batch_root / "logs"
        durable_failures = batch_root / "failures"
        durable_timings = batch_root / "timings"
        runs_root = batch_root / "runs"
        try:
            batch_root.mkdir(parents=True, exist_ok=False)
            durable_logs.mkdir()
            durable_failures.mkdir()
            durable_timings.mkdir()
            runs_root.mkdir()
            shutil.copy2(
                scratch_batch_root / "batch.json",
                batch_root / "batch.json",
            )
        except Exception as error:
            publisher_errors.append(error)
            publisher_ready.set()
            return
        publisher_ready.set()

        def mirror_state() -> None:
            temporary = batch_root / ".batch.json.tmp"
            shutil.copy2(scratch_batch_root / "batch.json", temporary)
            temporary.replace(batch_root / "batch.json")

        while True:
            task = publish_queue.get()
            try:
                if task is None:
                    return
                if isinstance(task, _SyncTask):
                    try:
                        mirror_state()
                        sync_outputs()
                    except Exception as error:
                        publisher_errors.append(error)
                    continue
                if isinstance(task, _FailureTask):
                    try:
                        shutil.copy2(task.spec.log_path, durable_logs / task.spec.log_path.name)
                        shutil.copy2(task.failure_path, durable_failures / task.failure_path.name)
                        mirror_state()
                        sync_outputs()
                    except Exception as error:
                        publisher_errors.append(error)
                    continue
                spec = task.spec
                partial = runs_root / f"{spec.run_id}.partial"
                destination = runs_root / spec.run_id
                timing_partial = durable_timings / f"{spec.run_id}.partial"
                timing_destination = durable_timings / spec.run_id
                source_scene = spec.scratch_root / "scene" / "scene.blend"
                source_dataset = spec.scratch_root / "dataset"
                source_inputs = spec.scratch_root / "tracking-inputs.tar"
                source_timing = spec.scratch_root / "timing"
                source_progress = spec.scratch_root / "progress.json"
                try:
                    archive = spec.scratch_root / "dataset.tar"
                    print(json.dumps({"event": "archive_start", "run_id": spec.run_id}), flush=True)
                    with tarfile.open(archive, "w") as bundle:
                        bundle.add(source_dataset, arcname=".")
                        bundle.add(source_timing, arcname="timing")
                        bundle.add(source_progress, arcname="progress.json")
                    print(json.dumps({"event": "archive_complete", "run_id": spec.run_id,
                                      "bytes": archive.stat().st_size}), flush=True)
                    shutil.copy2(spec.log_path, durable_logs / spec.log_path.name)
                    partial.mkdir()
                    shutil.copy2(source_scene, partial / "scene.blend")
                    print(json.dumps({"event": "publish_start", "run_id": spec.run_id}), flush=True)
                    shutil.copyfile(archive, partial / "dataset.tar")
                    shutil.copyfile(source_inputs, partial / "tracking-inputs.tar")
                    timing_partial.mkdir()
                    shutil.copy2(source_timing / "summary.json", timing_partial / "summary.json")
                    shutil.copy2(source_progress, timing_partial / "progress.json")
                    partial.replace(destination)
                    timing_partial.replace(timing_destination)
                    with state_lock:
                        records[spec.run_id].update(
                            {
                                "status": "published",
                                "publish_finished_at": _now(),
                                "output": str(destination.relative_to(batch_root)),
                                "timing": str(
                                    timing_destination.relative_to(batch_root)
                                ),
                            }
                        )
                        _write_json(
                            scratch_batch_root / "batch.json", state_document()
                        )
                    mirror_state()
                    sync_outputs()
                    print(json.dumps({"event": "publish_complete", "run_id": spec.run_id}), flush=True)
                except Exception as error:
                    if destination.exists():
                        shutil.rmtree(destination)
                    if timing_destination.exists():
                        shutil.rmtree(timing_destination)
                    if partial.exists():
                        shutil.rmtree(partial)
                    if timing_partial.exists():
                        shutil.rmtree(timing_partial)
                    failure_path = failures_root / f"{spec.run_id}.json"
                    _write_json(
                        failure_path,
                        {
                            "run_id": spec.run_id,
                            "seed": spec.seed,
                            "status": "publish_failed",
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "finished_at": _now(),
                            "scratch_root": str(spec.scratch_root),
                            "log": f"logs/{spec.log_path.name}",
                        },
                    )
                    with state_lock:
                        records[spec.run_id].pop("output", None)
                        records[spec.run_id].pop("timing", None)
                        records[spec.run_id].update(
                            {
                                "status": "publish_failed",
                                "publish_finished_at": _now(),
                                "publish_error_type": type(error).__name__,
                                "publish_error": str(error),
                                "failure": f"failures/{failure_path.name}",
                            }
                        )
                        _write_json(
                            scratch_batch_root / "batch.json", state_document()
                        )
                    try:
                        shutil.copy2(
                            failure_path,
                            durable_failures / failure_path.name,
                        )
                        mirror_state()
                        sync_outputs()
                    except Exception as metadata_error:
                        publisher_errors.append(metadata_error)
                else:
                    try:
                        shutil.rmtree(spec.scratch_root)
                    except OSError as error:
                        with state_lock:
                            records[spec.run_id]["scratch_cleanup_error"] = str(error)
                            _write_json(
                                scratch_batch_root / "batch.json", state_document()
                            )
            finally:
                publish_queue.task_done()

    publisher_thread = threading.Thread(
        target=publisher,
        name=f"{name}-publisher",
        daemon=False,
    )
    publisher_thread.start()
    publisher_ready.wait()
    if publisher_errors:
        publisher_thread.join()
        raise RuntimeError("could not initialize batch publication") from publisher_errors[0]
    build_command = command_factory or _default_command(
        source_manifest,
        runtime_profile,
        config_base,
    )
    active: dict[str, _ActiveRun] = {}
    pending = iter(specs)
    exhausted = False

    try:
        while active or not exhausted:
            while (
                len(active) < parallel
                and not exhausted
                and sum(
                    not _environment_complete(run.spec)
                    for run in active.values()
                )
                < ENVIRONMENT_CONCURRENCY
            ):
                try:
                    spec = next(pending)
                except StopIteration:
                    exhausted = True
                    break
                spec.scratch_root.mkdir(parents=True)
                log = spec.log_path.open("wb")
                process = subprocess.Popen(
                    tuple(build_command(spec)),
                    cwd=source_manifest.parent,
                    env=_run_environment(spec),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                active[spec.run_id] = _ActiveRun(spec, process, log)
                with state_lock:
                    records[spec.run_id].update(
                        {
                            "status": "running",
                            "generation_started_at": _now(),
                            "pid": process.pid,
                        }
                    )
                    _write_json(scratch_batch_root / "batch.json", state_document())

            completed = [
                run for run in active.values() if run.process.poll() is not None
            ]
            for run in completed:
                del active[run.spec.run_id]
                run.log.close()
                returncode = int(run.process.returncode or 0)
                resolved_settings = run.spec.scratch_root / "resolved-settings.json"
                if resolved_settings.is_file():
                    with state_lock:
                        records[run.spec.run_id]["resolved_settings"] = json.loads(
                            resolved_settings.read_text(encoding="utf-8")
                        )
                if returncode == 0:
                    with state_lock:
                        records[run.spec.run_id].update(
                            {
                                "status": "publishing",
                                "generation_finished_at": _now(),
                                "returncode": returncode,
                            }
                        )
                        _write_json(
                            scratch_batch_root / "batch.json", state_document()
                        )
                    publish_queue.put(_PublishTask(run.spec))
                else:
                    failure = {
                        "run_id": run.spec.run_id,
                        "seed": run.spec.seed,
                        "status": "generation_failed",
                        "returncode": returncode,
                        "finished_at": _now(),
                        "scratch_root": str(run.spec.scratch_root),
                        "log": f"logs/{run.spec.log_path.name}",
                    }
                    _write_json(failures_root / f"{run.spec.run_id}.json", failure)
                    with state_lock:
                        records[run.spec.run_id].update(
                            {
                                "status": "generation_failed",
                                "generation_finished_at": failure["finished_at"],
                                "returncode": returncode,
                                "failure": f"failures/{run.spec.run_id}.json",
                            }
                        )
                        _write_json(
                            scratch_batch_root / "batch.json", state_document()
                        )
                    publish_queue.put(
                        _FailureTask(
                            run.spec,
                            failures_root / f"{run.spec.run_id}.json",
                        )
                    )
            if active and not completed:
                time.sleep(poll_interval)
        publish_queue.join()
        finished_at = _now()
        save_state()
        publish_queue.put(_SyncTask())
        publish_queue.join()
        if publisher_errors:
            raise RuntimeError("could not sync final batch metadata") from publisher_errors[0]
    finally:
        for run in active.values():
            run.process.terminate()
            run.process.wait()
            run.log.close()
        publish_queue.put(None)
        publish_queue.join()
        publisher_thread.join()

    statuses = [record["status"] for record in records.values()]
    return BatchResult(
        batch_name=name,
        batch_root=batch_root,
        work_root=scratch_batch_root,
        attempts=count,
        published=statuses.count("published"),
        generation_failed=statuses.count("generation_failed"),
        publish_failed=statuses.count("publish_failed"),
    )


__all__ = [
    "BatchResult",
    "CommandFactory",
    "ENVIRONMENT_CONCURRENCY",
    "RunSpec",
    "Sync",
    "run_batch",
]
