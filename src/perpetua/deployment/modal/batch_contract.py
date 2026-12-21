"""Static deployment contract for the Perpetua Modal batch application."""

from __future__ import annotations

from pathlib import Path
from typing import Any

BATCH_APP_NAME = "perpetua-batch"
BATCH_FUNCTION_NAME = "run-batch"
ASSET_VOLUME_NAME = "perpetua-data-v2"
RUN_VOLUME_NAME = "perpetua-runs-v2"
REGISTRY_SECRET_NAME = "perpetua-registry"
HUGGINGFACE_SECRET_NAME = "perpetua-huggingface"
WANDB_SECRET_NAME = "perpetua-wandb"
ASSET_ROOT = Path("/mnt/perpetua-data")
BATCH_DATA_ROOT = ASSET_ROOT / "perpetua-runtime"
RUN_ROOT = Path("/mnt/perpetua-runs")
BATCH_PUBLISH_ROOT = RUN_ROOT / "perpetua"
BATCH_BILLING_TAGS = {
    "owner": "perpetua",
    "project": "perpetua",
    "purpose": "profiling",
}
BATCH_FUNCTION_OPTIONS: dict[str, Any] = {
    "gpu": "A100-80GB",
    "cpu": 32,
    "memory": 131072,
    "ephemeral_disk": 524288,
    "timeout": 24 * 60 * 60,
    "retries": 0,
    "min_containers": 0,
}

__all__ = [
    "ASSET_ROOT",
    "ASSET_VOLUME_NAME",
    "BATCH_APP_NAME",
    "BATCH_BILLING_TAGS",
    "BATCH_DATA_ROOT",
    "BATCH_FUNCTION_NAME",
    "BATCH_FUNCTION_OPTIONS",
    "BATCH_PUBLISH_ROOT",
    "REGISTRY_SECRET_NAME",
    "HUGGINGFACE_SECRET_NAME",
    "RUN_ROOT",
    "RUN_VOLUME_NAME",
    "WANDB_SECRET_NAME",
]
