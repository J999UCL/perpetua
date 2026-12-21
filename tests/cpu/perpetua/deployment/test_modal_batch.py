from __future__ import annotations

import json
import threading
from pathlib import Path

from perpetua.deployment.modal.batch_contract import (
    ASSET_VOLUME_NAME,
    BATCH_APP_NAME,
    BATCH_BILLING_TAGS,
    BATCH_DATA_ROOT,
    BATCH_FUNCTION_OPTIONS,
    BATCH_PUBLISH_ROOT,
    HUGGINGFACE_SECRET_NAME,
    REGISTRY_SECRET_NAME,
    RUN_VOLUME_NAME,
    WANDB_SECRET_NAME,
)


def test_modal_batch_contract_is_the_profiling_machine() -> None:
    assert BATCH_APP_NAME == "perpetua-batch"
    assert BATCH_BILLING_TAGS == {
        "owner": "perpetua",
        "project": "perpetua",
        "purpose": "profiling",
    }
    assert BATCH_FUNCTION_OPTIONS == {
        "gpu": "A100-80GB",
        "cpu": 32,
        "memory": 131072,
        "ephemeral_disk": 524288,
        "timeout": 86400,
        "retries": 0,
        "min_containers": 0,
    }


def test_modal_batch_contract_uses_existing_v2_resources() -> None:
    assert ASSET_VOLUME_NAME == "perpetua-data-v2"
    assert RUN_VOLUME_NAME == "perpetua-runs-v2"
    assert REGISTRY_SECRET_NAME == "perpetua-registry"
    assert HUGGINGFACE_SECRET_NAME == "perpetua-huggingface"
    assert WANDB_SECRET_NAME == "perpetua-wandb"
    assert BATCH_DATA_ROOT == Path("/mnt/perpetua-data/perpetua-runtime")
    assert BATCH_PUBLISH_ROOT == Path("/mnt/perpetua-runs/perpetua")


def test_modal_batch_app_applies_billing_tags_and_one_gpu_function() -> None:
    source = (
        Path(__file__).resolve().parents[4]
        / "src/perpetua/deployment/modal/batch_app.py"
    ).read_text(encoding="utf-8")

    assert "modal.App(BATCH_APP_NAME, tags=BATCH_BILLING_TAGS)" in source
    assert "**BATCH_FUNCTION_OPTIONS" in source
    assert "from perpetua.pipelines.batch import run_batch" in source
    assert "parallel=parallel" in source
    assert "sync=run_volume.commit" in source
    assert "monitor_resources(telemetry_root, telemetry_stop)" in source
    assert '.env({"WANDB_PROJECT": "perpetua-generation"})' in source
    assert ".remote(" not in source


def test_modal_batch_telemetry_writes_samples_and_peaks(monkeypatch, tmp_path) -> None:
    from perpetua.pipelines import batch_telemetry

    samples = iter(
        (
            {
                "timestamp": "2026-01-01T00:00:00+00:00",
                "gpu_utilization_percent": 90,
                "gpu_memory_used_mib": 100,
                "gpu_power_watts": 250.5,
                "process_tree_memory_used_bytes": 150,
                "host_cpu_percent": 12.5,
                "host_memory_used_bytes": 200,
                "host_memory_available_bytes": 300,
                "scratch_used_bytes": 400,
                "scratch_free_bytes": 500,
                "process_tree_count": 2,
            },
        )
    )
    monkeypatch.setattr(batch_telemetry, "_sample", lambda _root: next(samples))
    stop = threading.Event()
    stop.set()

    output = tmp_path / "telemetry"
    batch_telemetry.monitor_resources(output, stop)

    rows = [
        json.loads(line)
        for line in (output / "resource-telemetry.jsonl").read_text().splitlines()
    ]
    summary = json.loads(
        (output / "resource-telemetry-summary.json").read_text(encoding="utf-8")
    )
    assert len(rows) == 1
    assert summary == {
        "schema_version": 1,
        "sample_count": 1,
        "peak_gpu_utilization_percent": 90,
        "peak_gpu_memory_used_mib": 100,
        "peak_gpu_power_watts": 250.5,
        "peak_process_tree_memory_used_bytes": 150,
        "peak_host_cpu_percent": 12.5,
        "peak_host_memory_used_bytes": 200,
        "peak_scratch_used_bytes": 400,
        "minimum_scratch_free_bytes": 500,
        "peak_process_tree_count": 2,
    }
