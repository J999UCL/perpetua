"""Conservative deployment storage budgeting."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .integrity import validate_size
from .lock import DeploymentLock, ProvisionableDeployment


class StorageBudgetError(ValueError):
    """Available storage cannot satisfy the conservative deployment budget."""


@dataclass(frozen=True)
class StorageBudget:
    """Exact components of the deployment scratch-space requirement."""

    oci_compressed_bytes: int
    conversion_reserve_bytes: int
    huggingface_selected_bytes: int
    headroom_bytes: int

    def __post_init__(self) -> None:
        for name in (
            "oci_compressed_bytes",
            "conversion_reserve_bytes",
            "huggingface_selected_bytes",
            "headroom_bytes",
        ):
            validate_size(getattr(self, name), name)

    @property
    def required_bytes(self) -> int:
        return (
            self.oci_compressed_bytes
            + self.conversion_reserve_bytes
            + self.huggingface_selected_bytes
            + self.headroom_bytes
        )


@dataclass(frozen=True)
class StorageAvailability:
    available_bytes: int
    required_bytes: int

    @property
    def remaining_bytes(self) -> int:
        return self.available_bytes - self.required_bytes


def deployment_storage_budget(
    lock: DeploymentLock | ProvisionableDeployment,
) -> StorageBudget:
    """Calculate the exact approved budget, failing if publication is pending."""

    deployment = (
        lock.require_provisionable() if isinstance(lock, DeploymentLock) else lock
    )
    return StorageBudget(
        oci_compressed_bytes=deployment.runtime_image.compressed_bytes,
        conversion_reserve_bytes=deployment.runtime_image.docker_image_bytes,
        huggingface_selected_bytes=sum(
            model.selected_bytes for model in deployment.huggingface_models
        ),
        headroom_bytes=deployment.headroom_bytes,
    )


def available_bytes(path: str | Path) -> int:
    """Return unprivileged-user-available bytes for an existing filesystem path."""

    resolved = Path(path).expanduser().resolve(strict=True)
    statistics = os.statvfs(resolved)
    return statistics.f_bavail * statistics.f_frsize


def require_storage(available: int, budget: StorageBudget) -> StorageAvailability:
    """Return the margin or raise before any transfer when capacity is insufficient."""

    observed = validate_size(available, "available_bytes")
    requirement = budget.required_bytes
    if observed < requirement:
        raise StorageBudgetError(
            f"insufficient storage: require {requirement} bytes, only {observed} bytes available"
        )
    return StorageAvailability(available_bytes=observed, required_bytes=requirement)
