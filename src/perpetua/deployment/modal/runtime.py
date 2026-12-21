"""Container activation and command execution for Modal workers."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, MutableMapping, Sequence

from .image import DATA_ROOT, PIPELINE_ROOT


def _set_fresh_runtime_paths(environment: MutableMapping[str, str]) -> None:
    runtime_root = Path(tempfile.mkdtemp(prefix="perpetua-modal-runtime-", dir="/tmp"))
    environment["PERPETUA_RUNTIME_TEMP_ROOT"] = str(runtime_root)
    environment["PERPETUA_RUNTIME_IDENTITY"] = str(runtime_root / "runtime-identity.json")


def activate_runtime() -> None:
    _set_fresh_runtime_paths(os.environ)
    python_paths = (
        PIPELINE_ROOT / "src",
        Path("/opt/perpetua/lib/python3.11/site-packages"),
    )
    for path in reversed(python_paths):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(str(path) for path in python_paths)
    subprocess.run(
        ["/opt/perpetua/bin/python", "-m", "perpetua_runtime_support.bootstrap"],
        cwd=PIPELINE_ROOT,
        env=environment,
        check=True,
    )
    from perpetua_runtime_support.overlay import activate_live_python_paths

    activate_live_python_paths()
    os.chdir(PIPELINE_ROOT)


def data_path(value: str | Path) -> Path:
    path = Path(value).expanduser().resolve()
    data_root = DATA_ROOT.resolve()
    if path == data_root or not path.is_relative_to(data_root):
        raise ValueError(f"Modal worker path must be below {DATA_ROOT}: {path}")
    return path


def run_container_command(command: Sequence[str], log_path: str | Path) -> int:
    if not command or any(not isinstance(value, str) or not value for value in command):
        raise ValueError("container command must contain nonempty strings")
    log = data_path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    entrypoint = PIPELINE_ROOT / "scripts" / "container-dev-entrypoint.sh"
    environment = os.environ.copy()
    _set_fresh_runtime_paths(environment)
    with log.open("ab") as stream:
        completed = subprocess.run(
            [str(entrypoint), *command],
            cwd=PIPELINE_ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=environment,
            check=False,
        )
    return completed.returncode


def run_render_track_command(command: Sequence[str], log_path: str | Path) -> int:
    """Keep rendering, tracking and packaging on scratch; publish portable archives."""
    durable_log = data_path(log_path)
    run_root = Path(command[command.index("--output-root") + 1]).parent
    scratch = Path(tempfile.mkdtemp(prefix="perpetua-render-track-", dir="/tmp"))
    failed_archive = run_root / "render-track-failed.tar"
    if "--resume" in command and failed_archive.is_file():
        restored = scratch.parent / f"{scratch.name}-resume.tar"
        shutil.copyfile(failed_archive, restored)
        with tarfile.open(restored) as bundle:
            bundle.extractall(scratch)
        restored.unlink()
    local_command = list(command)
    for option in ("--output-root", "--progress-path", "--progress-log-path",
                   "--timing-history", "--telemetry-dir"):
        if option in local_command:
            index = local_command.index(option) + 1
            path = Path(local_command[index])
            local_command[index] = str(scratch / path.relative_to(run_root))
    if "--tracking-request" in local_command:
        index = local_command.index("--tracking-request") + 1
        request = json.loads(Path(local_command[index]).read_text())
        for field in ("work_root", "output_root"):
            request[field] = str(scratch / Path(request[field]).relative_to(run_root))
        local_request = scratch / "tracking-request.json"
        local_request.write_text(json.dumps(request) + "\n")
        local_command[index] = str(local_request)
    local_log = scratch / "logs" / durable_log.name
    local_log.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    _set_fresh_runtime_paths(environment)
    entrypoint = PIPELINE_ROOT / "scripts/container-dev-entrypoint.sh"
    stop = threading.Event()
    phase = "render-track"
    started = time.monotonic()

    def heartbeat():
        while not stop.wait(15):
            print(json.dumps({"event": "heartbeat", "phase": phase,
                              "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        with local_log.open("ab") as log:
            completed = subprocess.run(
                [str(entrypoint), *local_command], cwd=PIPELINE_ROOT,
                stdout=log, stderr=subprocess.STDOUT, env=environment, check=False,
            )
        result_archive = scratch.parent / f"{scratch.name}.tar"
        phase = "archive"
        if completed.returncode:
            with tarfile.open(result_archive, "w") as bundle:
                bundle.add(scratch, arcname=".")
            shutil.copyfile(result_archive, failed_archive)
        else:
            integrated = "--tracking-request" in local_command
            output_passes = ["rgb", "depth", "object_index"]
            if "--output-passes" in local_command:
                output_passes = []
                for value in local_command[local_command.index("--output-passes") + 1:]:
                    if value.startswith("--"):
                        break
                    output_passes.append(value)
            artifact = ("dataset" if "rgb" in output_passes else "tracking") if integrated else "render"
            artifact_name = f"{artifact}.tar"
            print(json.dumps({"event": "archive_start", "artifact": artifact_name}), flush=True)
            with tarfile.open(result_archive, "w") as bundle:
                source = scratch / artifact if integrated else Path(local_command[local_command.index("--output-root") + 1])
                bundle.add(source, arcname=".")
                for name in ("timing", "progress.json", "logs"):
                    path = scratch / name
                    if path.exists():
                        bundle.add(path, arcname=name)
            print(json.dumps({"event": "archive_upload_start", "artifact": artifact_name,
                              "bytes": result_archive.stat().st_size}), flush=True)
            phase = "upload"
            shutil.copyfile(result_archive, run_root / artifact_name)
            artifacts = {f"{artifact}_archive": str(run_root / artifact_name)}
            if integrated:
                shutil.copyfile(scratch / "tracking-inputs.tar", run_root / "tracking-inputs.tar")
                artifacts["tracking_inputs_archive"] = str(run_root / "tracking-inputs.tar")
            (run_root / "render-track-artifacts.json").write_text(json.dumps(artifacts) + "\n")
            print(json.dumps({"event": "archive_upload_complete", **artifacts}), flush=True)
        durable_log.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_log, durable_log)
    finally:
        stop.set()
        thread.join()
    return completed.returncode


def tracking_command(spec: dict, output: Path, inputs: Path) -> list[str]:
    if spec["check"]:
        return ["/opt/perpetua/bin/python", "-m", "pytest", "-ra", *spec["test_nodes"]]
    command = [
        "/opt/perpetua/bin/python", "-m",
        "perpetua.pipelines.shared.tracking.cli", "all",
        "--inputs", str(inputs),
        "--work-root", str(output / "work"),
        "--output-root", str(output / "tracking"),
        "--backend", "warp", "--device", "cuda:0",
        "--points-per-view", str(spec["points_per_view"]),
        "--actor-fraction", str(spec["actor_fraction"]),
        "--actor-oversample-factor", str(spec["actor_oversample_factor"]),
        "--seed", str(spec["seed"]),
        "--visibility-batch-frames", "32", "--shard-count", "1",
        "--progress-path", str(output / "progress.json"),
        "--progress-log-path", str(output / "logs/progress.log"),
        "--telemetry-dir", str(output / "timing"),
    ]
    if spec.get("visibility_method", "depth") == "raycast":
        command.extend(["--visibility-method", "raycast", "--ray-scene", str(inputs / "scene.blend")])
    return command


def archive_tracking_output(output: Path, archive: Path, *, failed: bool) -> None:
    """Keep final annotations and diagnostics; retain checkpoints only on failure."""
    with tarfile.open(archive, "w") as bundle:
        for path in sorted(output.iterdir()):
            if path.name == "work" and not failed:
                audit = path / "audit"
                if audit.is_dir():
                    bundle.add(audit, arcname="work/audit")
                continue
            bundle.add(path, arcname=path.name)


def execute_tracking_command(command: list[str], checkout: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command, cwd=checkout, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def run_tracking_io_check(spec: dict, checkout: Path, output: Path, *, read_file, commit) -> dict:
    """Measure API read concurrency on disjoint sets of existing depth files."""
    import wandb

    output.mkdir(parents=True)
    source = DATA_ROOT / "runs/indoor" / spec["scene_run"] / "render"
    config = json.loads((source / "render_manifest.json").read_text())["config"]
    report = {**spec, "status": "running", "reads": [], "region": os.environ.get("MODAL_REGION")}
    started = time.monotonic()
    run = wandb.init(project="perpetua-retracking", mode="offline", dir=str(output),
                     name=spec["name"], job_type="input-io-check", config=spec)

    def event(name, **fields):
        line = json.dumps({"event": name, "elapsed_seconds": time.monotonic() - started, **fields})
        print(line, flush=True)
        with (output / "events.jsonl").open("a") as stream:
            stream.write(line + "\n")

    try:
        for camera, (method, workers) in zip(config["camera_names"],
                (("api", 8), ("api", 32), ("api", 64), ("api", 128)), strict=True):
            paths = [source / camera / f"depth_{frame:04d}.npy"
                     for frame in range(config["start_frame"], config["start_frame"] + 128)]
            def read(path):
                return sum(len(chunk) for chunk in read_file(path.relative_to(DATA_ROOT).as_posix()))
            event("read_start", method=method, workers=workers, camera=camera)
            wall, cpu = time.monotonic(), time.process_time()
            total_bytes = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for count, size in enumerate(pool.map(read, paths), start=1):
                    total_bytes += size
                    if count % 16 == 0:
                        event("read_progress", method=method, workers=workers, files=count)
            record = {"method": method, "workers": workers, "files": len(paths),
                      "bytes": total_bytes, "seconds": time.monotonic() - wall,
                      "cpu_seconds": time.process_time() - cpu}
            report["reads"].append(record)
            event("read_complete", **record)
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error=str(error))
        event("read_failed", error=str(error))
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        run.summary.update(report)
        run.finish(exit_code=0 if report["status"] == "complete" else 1)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        archive = output.parent / "tracking.tar"
        archive_tracking_output(output, archive, failed=False)
        destination = Path("/mnt/perpetua-tracking-reruns") / spec["archive"]
        destination.parent.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(archive, destination)
        shutil.copyfile(output / "report.json", destination.parent / "report.json")
        commit()
    return report


def run_tracking_batch(
    spec: dict, checkout: Path, output: Path, *, destination_root: Path | None = None,
    commit: Callable[[], None], read_file,
) -> dict:
    """Prefetch one scene while tracking another, then publish results separately."""
    import wandb
    from modal.exception import NotFoundError

    from perpetua.pipelines.batch_telemetry import monitor_resources
    from perpetua.pipelines.shared.tracking.inputs import prepare_tracking_inputs

    if destination_root is None:
        destination_root = Path("/mnt/perpetua-tracking-reruns") / spec["batch_root"]
    output.mkdir(parents=True)
    destination_root.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    records = [{**scene, "status": "pending", "timings": {}, "stages": {}}
               for scene in spec["scenes"]]
    report = {**spec, "scenes": records, "status": "running",
              "gpu": "T4" if spec.get("visibility_method") == "raycast" else "A10",
              "cpu": 4, "memory_mib": 16384, "input_transport": "modal-api",
              "region": os.environ.get("MODAL_REGION")}
    started = time.monotonic()
    stop = threading.Event()
    event_lock = threading.Lock()
    lanes = {"inputs": None, "tracking": None, "publication": None}

    def event(name: str, **fields) -> None:
        with event_lock:
            line = json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                               "elapsed_seconds": round(time.monotonic() - started, 3),
                               "event": name, **fields})
            print(line, flush=True)
            with (logs / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")

    def save(path: Path, document: dict) -> None:
        path.write_text(json.dumps(document, indent=2) + "\n")

    def root(record: dict) -> Path:
        return output.parent / "scenes" / record["name"]

    def measured(record: dict, phase: str, lane: str, action):
        phase_started = time.monotonic()
        lanes[lane] = {"scene": record["name"], "phase": phase}
        stage = record["stages"][phase] = {"start_seconds": phase_started - started}
        event("phase_start", scene=record["name"], phase=phase, lane=lane)
        try:
            value = action()
        except Exception as error:
            event("phase_failed", scene=record["name"], phase=phase, error=str(error))
            raise
        else:
            event("phase_complete", scene=record["name"], phase=phase,
                  seconds=round(time.monotonic() - phase_started, 3))
            return value
        finally:
            stage["end_seconds"] = time.monotonic() - started
            record["timings"][phase] = round(time.monotonic() - phase_started, 3)
            lanes[lane] = None

    def failed(record: dict, error: Exception) -> None:
        record.update(status="failed", error=str(error), error_type=type(error).__name__)
        event("scene_failed", scene=record["name"], error=str(error))

    def prepare(record: dict) -> Path:
        local = root(record)
        (local / "output").mkdir(parents=True)
        record["status"] = "preparing"
        source = DATA_ROOT / "runs/indoor" / record["scene_run"]
        inputs = local / "inputs"
        def copy_file(source_path: Path, destination: Path) -> None:
            try:
                with destination.open("wb") as stream:
                    for data in read_file(source_path.relative_to(DATA_ROOT).as_posix()):
                        stream.write(data)
            except NotFoundError as error:
                destination.unlink(missing_ok=True)
                raise FileNotFoundError(str(source_path)) from error
        measured(record, "prepare_inputs", "inputs", lambda: prepare_tracking_inputs(
            source / "scene", source / "render", inputs,
            copy_files=True, workers=spec["copy_workers"], copy_file=copy_file,
            visibility_method=spec.get("visibility_method", "depth"),
            progress_callback=lambda fields: event("input_progress", scene=record["name"], **fields),
        ))
        if record.get("capture_actor_surfaces", False):
            command = [
                "/opt/perpetua/bin/python", "-m",
                "perpetua.pipelines.shared.tracking.cli", "prepare-actor-surfaces",
                "--scene-package", str(source / "scene"),
                "--render-package", str(source / "render"), "--inputs", str(inputs),
            ]
            measured(record, "prepare_actor_surfaces", "inputs", lambda: execute_tracking_command(
                command, checkout, local / "output/logs/prepare-actors.log",
            ))
        record["status"] = "prepared"
        return inputs

    def publish(record: dict) -> None:
        local = root(record)
        scene_output = local / "output"
        destination = destination_root / record["name"]
        archive = local / "tracking.tar"
        try:
            destination.mkdir()
            save(scene_output / "report.json", record)
            measured(record, "archive_output", "publication", lambda: archive_tracking_output(
                scene_output, archive, failed=record["status"] == "failed",
            ))
            record["archive_bytes"] = archive.stat().st_size
            record["archive"] = f"{spec['batch_root']}/{record['name']}/tracking.tar"
            measured(record, "upload_output", "publication", lambda: shutil.copyfile(
                archive, destination / "tracking.tar",
            ))
            if record["status"] == "tracked":
                record["status"] = "publishing"
            save(scene_output / "report.json", record)
            shutil.copyfile(scene_output / "report.json", destination / "report.json")
            measured(record, "commit_output", "publication", commit)
            if record["status"] == "publishing":
                record["status"] = "complete"
            save(scene_output / "report.json", record)
            shutil.copyfile(scene_output / "report.json", destination / "report.json")
            event("scene_published", scene=record["name"], status=record["status"],
                  archive=record["archive"])
            shutil.rmtree(local)
        except Exception as error:
            failed(record, error)
            save(scene_output / "report.json", record)

    def heartbeat() -> None:
        while not stop.wait(15):
            event("heartbeat", lanes=lanes.copy())

    threads = [threading.Thread(target=heartbeat, daemon=True),
               threading.Thread(target=monitor_resources, args=(output / "telemetry", stop), daemon=True)]
    run = None
    for thread in threads:
        thread.start()
    event("batch_start", scene_count=len(records), source_commit=spec["source_commit"],
          python=sys.version, region=os.environ.get("MODAL_REGION"))
    try:
        run = wandb.init(project="perpetua-retracking", mode="offline", dir=str(output),
                         name=Path(spec["batch_root"]).name, job_type="track-batch", config=spec)
        with ThreadPoolExecutor(max_workers=1) as loader, ThreadPoolExecutor(max_workers=1) as publisher:
            pending = loader.submit(prepare, records[0]) if records else None
            publication = None
            for index, record in enumerate(records):
                wait_started = time.monotonic()
                try:
                    inputs = pending.result()
                except Exception as error:
                    failed(record, error)
                record["timings"]["input_wait"] = round(time.monotonic() - wait_started, 3)
                pending = loader.submit(prepare, records[index + 1]) if index + 1 < len(records) else None
                scene_output = root(record) / "output"
                if record["status"] != "failed":
                    try:
                        record["status"] = "tracking"
                        command = tracking_command({**spec, **record, "check": False}, scene_output, inputs)
                        record["command"] = command
                        measured(record, "tracking", "tracking", lambda: execute_tracking_command(
                            command, checkout, scene_output / "logs/worker.log",
                        ))
                        record["audit"] = json.loads((scene_output / "tracking/audit.json").read_text())
                        record["status"] = "tracked"
                    except Exception as error:
                        failed(record, error)
                inputs_path = root(record) / "inputs"
                if inputs_path.exists():
                    shutil.rmtree(inputs_path)
                wait_started = time.monotonic()
                if publication is not None:
                    publication.result()
                record["timings"]["publication_wait"] = round(time.monotonic() - wait_started, 3)
                publication = publisher.submit(publish, record)
            if publication is not None:
                publication.result()
        report["completed"] = sum(record["status"] == "complete" for record in records)
        report["failed"] = len(records) - report["completed"]
        report["status"] = "partial" if report["failed"] else "complete"
    except Exception as error:
        report.update(status="failed", error=str(error))
        event("batch_failed", error=str(error))
    finally:
        if report["status"] == "running":
            report["status"] = "cancelled"
        report["completed"] = sum(record["status"] == "complete" for record in records)
        report["failed"] = sum(record["status"] == "failed" for record in records)
        stop.set()
        for thread in threads:
            thread.join()
        metrics = output / "telemetry/resource-telemetry-summary.json"
        if metrics.exists():
            report["resources"] = json.loads(metrics.read_text())
        report["processing_seconds"] = round(time.monotonic() - started, 3)
        if run is not None:
            run.summary.update(report)
            run.finish(exit_code=0 if report["status"] == "complete" else 1)
        save(output / "report.json", report)
        archive = output.parent / "batch.tar"
        event("batch_archive_start")
        archive_tracking_output(output, archive, failed=False)
        shutil.copyfile(archive, destination_root / "batch.tar")
        commit()
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        save(output / "report.json", report)
        shutil.copyfile(output / "report.json", destination_root / "report.json")
        event("batch_finished", status=report["status"], elapsed_seconds=report["elapsed_seconds"])
    return report


def run_tracking_stage(spec: dict, checkout: Path, output: Path) -> dict:
    """Stage a single input archive locally, then publish a single result archive."""
    import wandb

    from perpetua.pipelines.batch_telemetry import monitor_resources

    output.mkdir(parents=True)
    logs = output / "logs"
    logs.mkdir()
    operation = spec["operation"]
    preparing = operation == "track-prepare"
    destination = Path("/mnt/perpetua-tracking-reruns") / spec["archive"]
    report = {
        **spec, "status": "running", "gpu": None if preparing else "A10",
        "cpu": 4, "memory_mib": 16384, "timings": {},
    }
    started = time.monotonic()
    stop = threading.Event()
    monitor_stop = threading.Event()
    event_lock = threading.Lock()
    phase = operation

    def event(event_name: str, **fields) -> None:
        record = {"time": datetime.now(timezone.utc).isoformat(), "event": event_name, **fields}
        line = json.dumps(record)
        with event_lock:
            print(line, flush=True)
            with (logs / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")

    def measured(name: str, action):
        nonlocal phase
        phase = name
        event("phase_start", phase=name)
        phase_started = time.monotonic()
        value = action()
        seconds = round(time.monotonic() - phase_started, 3)
        report["timings"][name] = seconds
        event("phase_complete", phase=name, elapsed_seconds=seconds)
        return value

    def heartbeat() -> None:
        while not stop.wait(15):
            event("heartbeat", phase=phase, elapsed_seconds=round(time.monotonic() - started, 1))

    threads = [
        threading.Thread(target=heartbeat, daemon=True),
        threading.Thread(target=monitor_resources, args=(output / "telemetry", monitor_stop)),
    ]
    run = None
    for thread in threads:
        thread.start()
    event("run_start", **report)
    inputs = output.parent / "inputs"
    archive = output.parent / ("tracking-inputs.tar" if preparing else "tracking.tar")
    try:
        run = wandb.init(
            project="perpetua-retracking", mode="offline", dir=str(output),
            name=f"{spec['name']}-{Path(spec['archive']).parent.name}",
            job_type=operation, config=spec,
        )
        if preparing:
            from perpetua.pipelines.shared.tracking.inputs import (
                archive_tracking_inputs,
                prepare_tracking_inputs,
            )

            source = DATA_ROOT / "runs/indoor" / spec["scene_run"]
            measured("prepare_inputs", lambda: prepare_tracking_inputs(
                source / "scene", source / "render", inputs,
                copy_files=True, workers=8,
                progress_callback=lambda fields: event("input_progress", **fields),
            ))
            measured("archive_inputs", lambda: archive_tracking_inputs(
                inputs, archive,
                progress_callback=lambda fields: event("input_progress", **fields),
            ))
        else:
            if not spec["check"]:
                input_archive = output.parent / "inputs.tar"
                measured("copy_inputs", lambda: shutil.copyfile(spec["inputs_path"], input_archive))
                def extract_inputs():
                    inputs.mkdir()
                    with tarfile.open(input_archive) as bundle:
                        bundle.extractall(inputs)
                measured("extract_inputs", extract_inputs)
                input_archive.unlink()
            command = tracking_command(spec, output, inputs)
            report["command"] = command
            event("command_start", command=command)
            measured("checks" if spec["check"] else "tracking", lambda: execute_tracking_command(
                command, checkout, logs / "worker.log",
            ))
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error=str(error))
        event("run_failed", error=str(error))
    finally:
        monitor_stop.set()
        threads[1].join()
        try:
            metrics = output / "telemetry/resource-telemetry-summary.json"
            if metrics.exists():
                report["resources"] = json.loads(metrics.read_text())
            if run is not None:
                run.summary.update(report)
                run.finish(exit_code=0 if report["status"] == "complete" else 1)
            (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            if not preparing or report["status"] != "complete":
                if preparing:
                    archive = output.parent / "prepare-failed.tar"
                    destination = destination.with_name("prepare-failed.tar")
                measured("archive_output", lambda: archive_tracking_output(
                    output, archive, failed=report["status"] != "complete",
                ))
            destination.parent.mkdir(parents=True, exist_ok=False)
            report["archive_bytes"] = archive.stat().st_size
            measured("upload_output", lambda: shutil.copyfile(archive, destination))
            report["elapsed_seconds"] = round(time.monotonic() - started, 3)
            event("run_finished", **report)
            text = json.dumps(report, indent=2) + "\n"
            (output / "report.json").write_text(text)
            (destination.parent / "report.json").write_text(text)
        finally:
            stop.set()
            threads[0].join()
    return report


def run_tracking_raycast(
    spec: dict, checkout: Path, output: Path, *, read_file, read_archive, commit,
    destination_root: Path | None = None,
) -> dict:
    """Run a mesh-ray trial from local Blender geometry and existing annotations."""
    import wandb

    from perpetua.pipelines.batch_telemetry import monitor_resources

    output.mkdir(parents=True)
    logs = output / "logs"
    logs.mkdir()
    inputs = output.parent / "ray-inputs"
    inputs.mkdir()
    source = f"runs/indoor/{spec['scene_run']}"
    destination = (destination_root or Path("/mnt/perpetua-tracking-reruns")) / spec["archive"]
    report = {**spec, "status": "running", "gpu": "T4", "cpu": 4,
              "memory_mib": 16384, "input_transport": "modal-api", "timings": {}}
    started = time.monotonic()
    stop, monitor_stop = threading.Event(), threading.Event()
    event_lock = threading.Lock()
    phase = "starting"

    def event(event_name: str, **fields) -> None:
        line = json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                           "elapsed_seconds": round(time.monotonic() - started, 3),
                           "event": event_name, **fields})
        with event_lock:
            print(line, flush=True)
            with (logs / "events.jsonl").open("a") as stream:
                stream.write(line + "\n")

    def measured(name: str, action):
        nonlocal phase
        phase = name
        begin = time.monotonic()
        event("phase_start", phase=name)
        try:
            return action()
        finally:
            report["timings"][name] = round(time.monotonic() - begin, 3)
            event("phase_finished", phase=name, seconds=report["timings"][name])

    def copy(reader, path: str, destination: Path) -> dict:
        begin = time.monotonic()
        size = 0
        with destination.open("wb") as stream:
            for chunk in reader(path):
                stream.write(chunk)
                size += len(chunk)
        result = {"path": path, "bytes": size, "seconds": round(time.monotonic() - begin, 3)}
        event("input_downloaded", **result)
        return result

    def download():
        with ThreadPoolExecutor(max_workers=4) as pool:
            scene_future = pool.submit(copy, read_file, f"{source}/scene/scene_package.json", inputs / "scene_package.json")
            futures = [scene_future,
                pool.submit(copy, read_file, f"{source}/render/render_preprocess.json", inputs / "preprocess.json"),
                pool.submit(copy, read_archive, spec["annotation_archive"], inputs / "annotations.tar"),
            ]
            scene_future.result()
            scene = json.loads((inputs / "scene_package.json").read_text())
            futures.append(pool.submit(copy, read_file, f"{source}/scene/{scene['scene']['path']}", inputs / "source.blend"))
            layout = scene["environment"]["artifacts"].get("layout")
            if layout is not None:
                futures.append(pool.submit(copy, read_file, f"{source}/scene/{layout['path']}", inputs / "layout.json"))
            report["downloads"] = [future.result() for future in futures]
        report["input_bytes"] = sum(item["bytes"] for item in report["downloads"])
        return layout is not None

    def extract():
        with tarfile.open(inputs / "annotations.tar") as bundle:
            members = [member for member in bundle if member.isfile() and member.name.startswith("tracking/")]
            bundle.extractall(inputs, members=members, filter="data")
        (inputs / "annotations.tar").unlink()

    def heartbeat():
        while not stop.wait(15):
            event("heartbeat", phase=phase)

    threads = [threading.Thread(target=heartbeat, daemon=True),
               threading.Thread(target=monitor_resources, args=(output / "telemetry", monitor_stop))]
    for thread in threads:
        thread.start()
    run = None
    try:
        run = wandb.init(project="perpetua-retracking", mode="offline", dir=str(output),
                         name=spec["name"], job_type="mesh-ray-trial", config=spec)
        event("run_start", scene=spec["scene"], gpu="T4", cpu=4, memory_mib=16384)
        has_layout = measured("download_inputs", download)
        measured("extract_annotations", extract)
        command = ["/opt/perpetua/bin/python", "-m",
                   "perpetua.pipelines.shared.tracking.ray_trial",
                   "--scene", str(inputs / "source.blend"),
                   "--tracking-root", str(inputs / "tracking"),
                   "--preprocess", str(inputs / "preprocess.json"),
                   "--output", str(output / "ray"), "--device", "cuda:0"]
        if has_layout:
            command.extend(("--layout", str(inputs / "layout.json")))
        report["command"] = command
        measured("raycast_worker", lambda: execute_tracking_command(command, checkout, logs / "worker.log"))
        report["ray_trial"] = json.loads((output / "ray/ray_report.json").read_text())
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error=str(error), error_type=type(error).__name__)
        event("run_failed", error=str(error))
    finally:
        monitor_stop.set()
        threads[1].join()
        try:
            metrics = output / "telemetry/resource-telemetry-summary.json"
            if metrics.exists():
                report["resources"] = json.loads(metrics.read_text())
            if run is not None:
                run.summary.update(report)
                run.finish(exit_code=0 if report["status"] == "complete" else 1)
            (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            archive = output.parent / "ray-trial.tar"
            measured("archive_output", lambda: archive_tracking_output(output, archive, failed=report["status"] != "complete"))
            destination.parent.mkdir(parents=True, exist_ok=False)
            report["archive_bytes"] = archive.stat().st_size
            measured("upload_output", lambda: shutil.copyfile(archive, destination))
            measured("commit_output", commit)
            report["elapsed_seconds"] = round(time.monotonic() - started, 3)
            event("run_finished", **report)
            (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        finally:
            stop.set()
            threads[0].join()
    return report


__all__ = ["activate_runtime", "data_path", "run_container_command", "run_render_track_command", "run_tracking_stage", "run_tracking_batch", "run_tracking_raycast"]
