"""One-container Modal application for concurrent Perpetua batch generation."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

import modal

from .batch_contract import (
    ASSET_ROOT,
    ASSET_VOLUME_NAME,
    BATCH_APP_NAME,
    BATCH_BILLING_TAGS,
    BATCH_DATA_ROOT,
    BATCH_FUNCTION_NAME,
    BATCH_FUNCTION_OPTIONS,
    BATCH_PUBLISH_ROOT,
    HUGGINGFACE_SECRET_NAME,
    REGISTRY_SECRET_NAME,
    RUN_ROOT,
    RUN_VOLUME_NAME,
    WANDB_SECRET_NAME,
)
from .image import (
    PIPELINE_ROOT,
    build_runtime_image,
    image_name,
    required_source_commits,
)
from .runtime import activate_runtime

PIPELINE_COMMIT, INFINIGEN_COMMIT = required_source_commits()
IMAGE_NAME = image_name(PIPELINE_COMMIT, INFINIGEN_COMMIT)

app = modal.App(BATCH_APP_NAME, tags=BATCH_BILLING_TAGS)
asset_volume = modal.Volume.from_name(ASSET_VOLUME_NAME)
run_volume = modal.Volume.from_name(RUN_VOLUME_NAME)
registry_secret = modal.Secret.from_name(
    REGISTRY_SECRET_NAME,
    required_keys=["REGISTRY_USERNAME", "REGISTRY_PASSWORD"],
)
huggingface_secret = modal.Secret.from_name(
    HUGGINGFACE_SECRET_NAME,
    required_keys=["HF_TOKEN"],
)
wandb_secret = modal.Secret.from_name(WANDB_SECRET_NAME)
runtime_image = build_runtime_image(
    modal,
    source_secret_name=REGISTRY_SECRET_NAME,
    data_root=BATCH_DATA_ROOT,
).env({"WANDB_PROJECT": "perpetua-generation"})


def _relative_manifest_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("manifest_relative_path must stay inside the pipeline repository")
    return path


def _run_batch(spec: dict[str, Any]) -> dict[str, Any]:
    if spec.get("pipeline_commit") != PIPELINE_COMMIT:
        raise ValueError("batch source revision differs from the deployed Modal image")
    if spec.get("infinigen_commit") != INFINIGEN_COMMIT:
        raise ValueError("batch Infinigen revision differs from the deployed Modal image")
    if spec.get("image_name") != IMAGE_NAME:
        raise ValueError("batch image name differs from the deployed Modal image")
    manifest_content = str(spec["manifest_content"])
    digest = hashlib.sha256(manifest_content.encode("utf-8")).hexdigest()
    if digest != spec.get("manifest_sha256"):
        raise ValueError("submitted batch manifest digest does not match its content")
    relative_manifest = _relative_manifest_path(str(spec["manifest_relative_path"]))
    relative_config_base = _relative_manifest_path(str(spec["manifest_config_base"]))
    if relative_config_base != relative_manifest.parent:
        raise ValueError("manifest config base must be the submitted manifest's parent")
    count = int(spec["count"])
    parallel = int(spec["parallel"])
    batch_name = str(spec["batch_name"])
    if count < 1:
        raise ValueError("batch count must be positive")
    if parallel < 1:
        raise ValueError("batch parallelism must be positive")
    if not batch_name or Path(batch_name).name != batch_name:
        raise ValueError("batch_name must be one path-safe name")

    asset_volume.reload()
    run_volume.reload()
    activate_runtime()
    from perpetua.pipelines.batch import run_batch

    from .batch_telemetry import monitor_resources

    with tempfile.TemporaryDirectory(prefix="perpetua-modal-batch-manifest-", dir="/tmp") as directory:
        submitted_manifest = Path(directory) / "submitted-manifest.toml"
        submitted_manifest.write_text(manifest_content, encoding="utf-8")
        telemetry_root = Path(directory) / "telemetry"
        telemetry_stop = threading.Event()
        telemetry_errors: list[BaseException] = []

        def monitor() -> None:
            try:
                monitor_resources(telemetry_root, telemetry_stop)
            except BaseException as error:
                telemetry_errors.append(error)

        telemetry_thread = threading.Thread(
            target=monitor,
            name=f"{batch_name}-resource-telemetry",
            daemon=False,
        )
        telemetry_thread.start()
        try:
            result = run_batch(
                count=count,
                manifest=submitted_manifest,
                manifest_config_base=PIPELINE_ROOT / relative_config_base,
                work_root=Path("/tmp") / "perpetua",
                publish_root=BATCH_PUBLISH_ROOT,
                batch_name=batch_name,
                parallel=parallel,
                runtime_profile="deployed",
                sync=run_volume.commit,
            )
        finally:
            telemetry_stop.set()
            telemetry_thread.join()
            published_batch_root = BATCH_PUBLISH_ROOT / batch_name
            if published_batch_root.is_dir() and telemetry_root.is_dir():
                for telemetry_file in telemetry_root.iterdir():
                    shutil.copy2(telemetry_file, published_batch_root / telemetry_file.name)
                run_volume.commit()
        if telemetry_errors:
            raise RuntimeError("batch resource telemetry failed") from telemetry_errors[0]
    return result.as_dict()


@app.function(
    name=BATCH_FUNCTION_NAME,
    image=runtime_image,
    volumes={str(ASSET_ROOT): asset_volume, str(RUN_ROOT): run_volume},
    secrets=[registry_secret, huggingface_secret, wandb_secret],
    include_source=False,
    **BATCH_FUNCTION_OPTIONS,
)
def run_perpetua_batch(spec: dict[str, Any]) -> dict[str, Any]:
    """Run all local generators and asynchronous publishers in one GPU container."""

    return _run_batch(spec)


@app.function(
    name="setup-assets",
    image=runtime_image,
    volumes={str(ASSET_ROOT): asset_volume},
    secrets=[registry_secret, huggingface_secret],
    cpu=4,
    memory=32768,
    ephemeral_disk=524288,
    timeout=24 * 60 * 60,
    retries=0,
    min_containers=0,
    include_source=False,
)
def setup_batch_assets() -> dict[str, Any]:
    """Materialize locked runtime assets in the namespaced batch data root."""

    asset_volume.reload()
    activate_runtime()
    from .assets import materialize_assets

    result = materialize_assets(data_root=BATCH_DATA_ROOT)
    asset_volume.commit()
    return result


__all__ = [
    "ASSET_VOLUME_NAME",
    "BATCH_APP_NAME",
    "BATCH_BILLING_TAGS",
    "BATCH_FUNCTION_NAME",
    "BATCH_FUNCTION_OPTIONS",
    "BATCH_PUBLISH_ROOT",
    "RUN_VOLUME_NAME",
    "app",
    "run_perpetua_batch",
    "runtime_image",
    "setup_batch_assets",
]
