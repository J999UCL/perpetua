"""Bounded CPU flicker audits with parallel API loading and local checks."""

from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from .runtime import archive_tracking_output, execute_tracking_command


def run_tracking_audit(
    spec: dict, checkout: Path, output: Path, *, read_file, read_archive, commit,
    destination_root: Path | None = None,
) -> dict:
    import wandb

    from perpetua.pipelines.batch_telemetry import _process_tree
    from perpetua.pipelines.shared.tracking.flicker_audit import plan_flicker_audit

    output.mkdir(parents=True)
    (output / "logs").mkdir()
    destination_root = destination_root or Path("/mnt/perpetua-tracking-reruns") / spec["audit_root"]
    destination_root.mkdir(parents=True, exist_ok=False)
    records = [{**scene, "status": "pending", "timings": {}} for scene in spec["scenes"]]
    report = {**spec, "status": "running", "scenes": records, "cpu": 2,
              "memory_mib": 8192, "gpu": None, "input_transport": "modal-api",
              "peak_process_tree_memory_bytes": 0}
    started = time.monotonic()
    stop = threading.Event()
    log_lock = threading.Lock()

    def event(name, **fields):
        with log_lock:
            line = json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                               "elapsed_seconds": round(time.monotonic() - started, 3),
                               "event": name, **fields})
            print(line, flush=True)
            with (output / "logs/events.jsonl").open("a") as stream:
                stream.write(line + "\n")

    def heartbeat():
        while not stop.wait(15):
            memory, processes = _process_tree()
            report["peak_process_tree_memory_bytes"] = max(report["peak_process_tree_memory_bytes"], memory)
            event("heartbeat", loading=[r["name"] for r in records if r["status"] == "loading"],
                  checking=[r["name"] for r in records if r["status"] == "checking"],
                  ready=[r["name"] for r in records if r["status"] == "ready"],
                  completed=sum(r["status"] == "complete" for r in records),
                  process_tree_memory_bytes=memory, processes=processes)

    def local_root(record):
        return output.parent / "audit-inputs" / record["name"]

    def copy(reader, source, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        with destination.open("wb") as stream:
            for chunk in reader(source):
                stream.write(chunk)
                size += len(chunk)
        return size

    def measured(record, phase, action):
        begin = time.monotonic()
        event("phase_start", scene=record["name"], phase=phase)
        record.setdefault("stages", {})[phase] = {"start_seconds": begin - started}
        try:
            return action()
        finally:
            seconds = time.monotonic() - begin
            record["timings"][phase] = round(seconds, 3)
            record["stages"][phase]["end_seconds"] = time.monotonic() - started
            event("phase_finished", scene=record["name"], phase=phase, seconds=round(seconds, 3))

    def load(record, transfers):
        record["status"] = "loading"
        root = local_root(record)
        root.mkdir(parents=True)
        archive = root / "annotations.tar"
        record["annotation_bytes"] = measured(record, "load_annotations", lambda: copy(
            read_archive, record["archive"], archive,
        ))
        def extract():
            with tarfile.open(archive) as bundle:
                members = [member for member in bundle if member.isfile() and member.name.startswith("tracking/")]
                bundle.extractall(root, members=members, filter="data")
            archive.unlink()
        measured(record, "extract_annotations", extract)
        plan = measured(record, "plan_checks", lambda: plan_flicker_audit(root / "tracking", root / "plan"))
        record["selected_observations"] = plan["selected_observations"]
        record["total_observations"] = plan["total_observations"]
        manifest = json.loads((root / "tracking/tracking_manifest.json").read_text())
        first = manifest["timeline"]["start_frame"]
        source = f"runs/indoor/{record['scene_run']}"
        scene = json.loads(b"".join(read_file(f"{source}/scene/scene_package.json")))
        layout = scene["environment"]["artifacts"].get("layout")
        files = []
        if layout is not None:
            files.append((f"{source}/scene/{layout['path']}", root / "layout.json"))
        for camera in manifest["camera_names"]:
            for name in ("camera.npz", "object-index-table.json"):
                files.append((f"{source}/render/{camera}/{name}", root / "render" / camera / name))
            for frame in plan["required_frames"].get(camera, []):
                for prefix in ("depth", "object"):
                    name = f"{prefix}_{first + frame:04d}.npy"
                    files.append((f"{source}/render/{camera}/{name}", root / "render" / camera / name))
        record["source_files"] = len(files)
        def transfer():
            remaining = iter(files)
            pending = {transfers.submit(copy, read_file, path, destination)
                       for path, destination in islice(remaining, 64)}
            size, count = 0, 0
            error = None
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    try:
                        size += future.result()
                    except Exception as exc:
                        error = exc
                        event("input_failed", scene=record["name"], error=str(exc))
                count += len(done)
                pending.update(transfers.submit(copy, read_file, path, destination)
                               for path, destination in islice(remaining, len(done)))
                if count % 128 < len(done) or not pending:
                    event("input_progress", scene=record["name"], completed=count, total=len(files))
            if error is not None:
                raise error
            return size
        record["source_bytes"] = measured(record, "load_depth_and_ids", transfer)
        record["status"] = "ready"
        event("scene_ready", scene=record["name"], selected_observations=record["selected_observations"])
        return root

    def check(record, root):
        record["status"] = "checking"
        result = output / "scenes" / record["name"]
        result.mkdir(parents=True)
        command = ["/opt/perpetua/bin/python", "-m",
                   "perpetua.pipelines.shared.tracking.flicker_audit",
                   "--tracking", str(root / "tracking"), "--render", str(root / "render"),
                   "--plan", str(root / "plan"), "--output", str(result)]
        if (root / "layout.json").exists():
            command.extend(("--layout", str(root / "layout.json")))
        def execute():
            try:
                execute_tracking_command(command, checkout, result / "worker.log")
            except subprocess.CalledProcessError as error:
                # Exit 1 with a completed report means a test found mismatches.
                if error.returncode != 1 or not (result / "report.json").exists():
                    raise
                if json.loads((result / "report.json").read_text())["status"] != "failed":
                    raise
        measured(record, "flicker_checks", execute)
        record["audit"] = json.loads((result / "report.json").read_text())
        record["status"] = "complete"
        shutil.rmtree(root)
        event("scene_checked", scene=record["name"], test_status=record["audit"]["status"],
              checks=record["audit"]["checks"])

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    run = None
    try:
        run = wandb.init(project="perpetua-retracking", mode="offline", dir=str(output),
                         name=Path(spec["audit_root"]).name, job_type="flicker-audit", config=spec)
        event("audit_start", scenes=len(records), cpu=2, memory_mib=8192,
              load_workers=2, check_workers=2, file_reads=128)
        with ThreadPoolExecutor(max_workers=128) as transfers, \
                ThreadPoolExecutor(max_workers=2) as loaders, ThreadPoolExecutor(max_workers=2) as checks:
            loading, checking, ready = {}, {}, deque()
            next_scene = 0
            while next_scene < len(records) or loading or checking or ready:
                waiting_for_pair = (not checking and len(ready) == 1
                                    and (loading or next_scene < len(records)))
                while ready and len(checking) < 2 and not waiting_for_pair:
                    record, root = ready.popleft()
                    checking[checks.submit(check, record, root)] = record
                while next_scene < len(records) and len(loading) < 2 and len(loading) + len(ready) < 2:
                    record = records[next_scene]
                    next_scene += 1
                    loading[loaders.submit(load, record, transfers)] = record
                completed, _ = wait([*loading, *checking], timeout=15, return_when=FIRST_COMPLETED)
                for future in completed:
                    pool = loading if future in loading else checking
                    record = pool.pop(future)
                    try:
                        value = future.result()
                        if pool is loading:
                            ready.append((record, value))
                    except Exception as error:
                        record.update(status="failed", error=str(error))
                        event("scene_failed", scene=record["name"], error=str(error))
        report["completed"] = sum(record["status"] == "complete" for record in records)
        report["execution_failures"] = len(records) - report["completed"]
        report["test_failures"] = sum(record.get("audit", {}).get("status") == "failed" for record in records)
        report["status"] = "partial" if report["execution_failures"] else "complete"
        report["test_status"] = "failed" if report["test_failures"] else "passed"
        if report["execution_failures"]:
            report["test_status"] = "incomplete"
    except Exception as error:
        report.update(status="failed", error=str(error), test_status="incomplete")
        event("audit_failed", error=str(error))
    finally:
        stop.set()
        thread.join()
        report["completed"] = sum(record["status"] == "complete" for record in records)
        report["execution_failures"] = sum(record["status"] == "failed" for record in records)
        report["remaining"] = len(records) - report["completed"] - report["execution_failures"]
        report["test_failures"] = sum(record.get("audit", {}).get("status") == "failed" for record in records)
        if report["status"] == "running":
            report["status"] = "cancelled"
            report["test_status"] = "incomplete"
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if run is not None:
            run.summary.update({key: value for key, value in report.items() if key != "scenes"})
            run.finish(exit_code=0 if report.get("test_status") == "passed" else 1)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        event("audit_publish_start", status=report["status"], test_status=report.get("test_status"))
        archive = output.parent / "audit.tar"
        archive_tracking_output(output, archive, failed=False)
        shutil.copyfile(archive, destination_root / "audit.tar")
        shutil.copyfile(output / "report.json", destination_root / "report.json")
        commit()
        event("audit_finished", status=report["status"], test_status=report.get("test_status"),
              elapsed_seconds=round(time.monotonic() - started, 3))
    return report
