"""Immutable identity and fixed provisioning settings for GCP worker images."""

from __future__ import annotations

import re
from dataclasses import dataclass

PROJECT = "your-gcp-project"
REGION = "europe-west4"
ZONE = "europe-west4-a"
IMAGE_FAMILY = "perpetua-worker"
BUILDER_MACHINE_TYPE = "e2-standard-4"
GPU_ACCELERATOR_TYPE = "nvidia-tesla-v100"
BOOT_DISK_SIZE_GB = 150
BOOT_DISK_TYPE = "pd-balanced"
OUTPUT_BUCKET = "gs://your-perpetua-runs"

_GIT_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _require_match(value: str, pattern: re.Pattern[str], description: str) -> str:
    if pattern.fullmatch(value) is None:
        raise ValueError(f"{description} must be full lowercase hexadecimal")
    return value


@dataclass(frozen=True)
class ImageIdentity:
    """Source and deployment-lock identity baked into one immutable image."""

    pipeline_commit: str
    infinigen_commit: str
    deployment_lock_sha256: str

    def __post_init__(self) -> None:
        _require_match(self.pipeline_commit, _GIT_COMMIT, "pipeline_commit")
        _require_match(self.infinigen_commit, _GIT_COMMIT, "infinigen_commit")
        _require_match(
            self.deployment_lock_sha256,
            _SHA256,
            "deployment_lock_sha256",
        )

    @property
    def image_name(self) -> str:
        return (
            f"{IMAGE_FAMILY}-{self.pipeline_commit[:12]}-"
            f"{self.infinigen_commit[:12]}-{self.deployment_lock_sha256[:12]}"
        )


def image_name(
    pipeline_commit: str,
    infinigen_commit: str,
    deployment_lock_sha256: str,
) -> str:
    """Return the immutable image name after validating every identity input."""

    return ImageIdentity(
        pipeline_commit=pipeline_commit,
        infinigen_commit=infinigen_commit,
        deployment_lock_sha256=deployment_lock_sha256,
    ).image_name


@dataclass(frozen=True)
class ImageProvisioningPlan:
    """Validated, side-effect-free configuration consumed by image provisioning."""

    identity: ImageIdentity
    project: str = PROJECT
    region: str = REGION
    zone: str = ZONE
    family: str = IMAGE_FAMILY
    machine_type: str = BUILDER_MACHINE_TYPE
    boot_disk_size_gb: int = BOOT_DISK_SIZE_GB
    boot_disk_type: str = BOOT_DISK_TYPE
    output_bucket: str = OUTPUT_BUCKET

    def __post_init__(self) -> None:
        if self.family != IMAGE_FAMILY:
            raise ValueError(f"family must be {IMAGE_FAMILY!r}")
        if not self.zone.startswith(f"{self.region}-"):
            raise ValueError("zone must belong to region")
        if self.boot_disk_size_gb <= 0:
            raise ValueError("boot_disk_size_gb must be positive")
        if not self.output_bucket.startswith("gs://"):
            raise ValueError("output_bucket must be a gs:// URI")

    @property
    def image_name(self) -> str:
        return self.identity.image_name


__all__ = [
    "BOOT_DISK_SIZE_GB",
    "BOOT_DISK_TYPE",
    "BUILDER_MACHINE_TYPE",
    "GPU_ACCELERATOR_TYPE",
    "IMAGE_FAMILY",
    "ImageIdentity",
    "ImageProvisioningPlan",
    "OUTPUT_BUCKET",
    "PROJECT",
    "REGION",
    "ZONE",
    "image_name",
]
