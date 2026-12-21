"""Five-second resource sampling for a local batch process tree."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil


def _gpu_metrics() -> tuple[int, int, float]:
    completed = subprocess.run(
        (
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits",
        ),
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError("batch telemetry requires exactly one visible GPU")
    utilization, memory, power = (value.strip() for value in rows[0].split(","))
    return int(utilization), int(memory), float(power)


def _process_tree() -> tuple[int, int]:
    current = psutil.Process()
    processes = (current, *current.children(recursive=True))
    memory = 0
    count = 0
    for process in processes:
        try:
            memory += process.memory_info().rss
            count += 1
        except psutil.NoSuchProcess:
            pass
    return memory, count


def _sample(scratch_root: Path) -> dict[str, Any]:
    memory = psutil.virtual_memory()
    filesystem = os.statvfs(scratch_root)
    total = filesystem.f_blocks * filesystem.f_frsize
    free = filesystem.f_bavail * filesystem.f_frsize
    gpu_utilization, gpu_memory, gpu_power = _gpu_metrics()
    process_memory, process_count = _process_tree()
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu_utilization_percent": gpu_utilization,
        "gpu_memory_used_mib": gpu_memory,
        "gpu_power_watts": gpu_power,
        "process_tree_memory_used_bytes": process_memory,
        "host_cpu_percent": psutil.cpu_percent(interval=None),
        "host_memory_used_bytes": memory.used,
        "host_memory_available_bytes": memory.available,
        "scratch_used_bytes": total - free,
        "scratch_free_bytes": free,
        "process_tree_count": process_count,
    }


def monitor_resources(
    output_root: Path,
    stop: threading.Event,
    *,
    scratch_root: Path = Path("/tmp"),
    interval_seconds: float = 5.0,
) -> None:
    """Sample until stopped, then write peak values beside the JSONL stream."""

    output_root.mkdir(parents=True)
    samples_path = output_root / "resource-telemetry.jsonl"
    peaks = {
        "peak_gpu_utilization_percent": 0,
        "peak_gpu_memory_used_mib": 0,
        "peak_gpu_power_watts": 0.0,
        "peak_process_tree_memory_used_bytes": 0,
        "peak_host_cpu_percent": 0.0,
        "peak_host_memory_used_bytes": 0,
        "peak_scratch_used_bytes": 0,
        "minimum_scratch_free_bytes": None,
        "peak_process_tree_count": 0,
    }
    sample_count = 0
    with samples_path.open("w", encoding="utf-8") as stream:
        while True:
            sample = _sample(scratch_root)
            stream.write(json.dumps(sample, sort_keys=True) + "\n")
            stream.flush()
            sample_count += 1
            for peak, field in (
                ("peak_gpu_utilization_percent", "gpu_utilization_percent"),
                ("peak_gpu_memory_used_mib", "gpu_memory_used_mib"),
                ("peak_gpu_power_watts", "gpu_power_watts"),
                (
                    "peak_process_tree_memory_used_bytes",
                    "process_tree_memory_used_bytes",
                ),
                ("peak_host_cpu_percent", "host_cpu_percent"),
                ("peak_host_memory_used_bytes", "host_memory_used_bytes"),
                ("peak_scratch_used_bytes", "scratch_used_bytes"),
                ("peak_process_tree_count", "process_tree_count"),
            ):
                peaks[peak] = max(peaks[peak], sample[field])
            minimum_free = peaks["minimum_scratch_free_bytes"]
            peaks["minimum_scratch_free_bytes"] = (
                sample["scratch_free_bytes"]
                if minimum_free is None
                else min(minimum_free, sample["scratch_free_bytes"])
            )
            if stop.wait(interval_seconds):
                break
    summary = {"schema_version": 1, "sample_count": sample_count, **peaks}
    (output_root / "resource-telemetry-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


__all__ = ["monitor_resources"]
