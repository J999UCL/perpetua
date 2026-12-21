"""Deployment lock: the runtime image, licensed assets, and models one install uses."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from .huggingface import (
    HuggingFaceModelSpec,
    HuggingFaceSpecError,
    validate_pinned_models,
)
from .integrity import IntegrityError, validate_digest, validate_sha256, validate_size

SCHEMA_VERSION = 3
DEFAULT_ROOT = "/srv/perpetua"


class DeploymentLockError(ValueError):
    """The deployment lock is malformed."""


class ProvisioningBlockedError(DeploymentLockError):
    """No runtime image has been published and recorded yet."""


@dataclass(frozen=True)
class SourcesLock:
    pipeline: str
    infinigen: str


@dataclass(frozen=True)
class RemotePathsLock:
    source_root: str = f"{DEFAULT_ROOT}/perpetua"
    runtime_root: str = f"{DEFAULT_ROOT}/perpetua-runtime"
    data_root: str = f"{DEFAULT_ROOT}/perpetua-data"


@dataclass(frozen=True)
class PendingRuntimeImage:
    registry: str
    repository: str
    platform: str


@dataclass(frozen=True)
class LockedRuntimeImage:
    registry: str
    repository: str
    platform: str
    manifest_digest: str
    docker_config_digest: str
    compressed_bytes: int
    docker_image_bytes: int
    build_manifest_sha256: str


@dataclass(frozen=True)
class SmplxAsset:
    asset_name: str
    model_path: str
    model_sha256: str


@dataclass(frozen=True)
class BedlamAsset:
    required_paths: tuple[str, ...]


@dataclass(frozen=True)
class ProvisionableDeployment:
    sources: SourcesLock
    remote: RemotePathsLock
    runtime_image: LockedRuntimeImage
    smplx: SmplxAsset
    bedlam: BedlamAsset
    huggingface_models: tuple[HuggingFaceModelSpec, ...]
    headroom_bytes: int


@dataclass(frozen=True)
class DeploymentLock:
    sources: SourcesLock
    runtime_image: PendingRuntimeImage | LockedRuntimeImage
    smplx: SmplxAsset
    bedlam: BedlamAsset
    huggingface_models: tuple[HuggingFaceModelSpec, ...]
    headroom_bytes: int

    def require_provisionable(self) -> ProvisionableDeployment:
        if not isinstance(self.runtime_image, LockedRuntimeImage):
            raise ProvisioningBlockedError(
                "runtime_image is pending: build and push an image, then record it in "
                "runtime/deployment-lock.toml (see docs/installation.md)"
            )
        return ProvisionableDeployment(
            sources=self.sources,
            remote=RemotePathsLock(),
            runtime_image=self.runtime_image,
            smplx=self.smplx,
            bedlam=self.bedlam,
            huggingface_models=self.huggingface_models,
            headroom_bytes=self.headroom_bytes,
        )


def _safe_absolute_path(value: str, label: str) -> str:
    path = PurePosixPath(value)
    if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
        raise DeploymentLockError(f"{label} must be a safe absolute path: {value!r}")
    return str(path)


def with_deployment_root(
    deployment: ProvisionableDeployment,
    root: str,
    *,
    source_root: str | None = None,
) -> ProvisionableDeployment:
    """Place runtime and data below ``root``, optionally using a live checkout."""

    normalized = _safe_absolute_path(root, "deployment root")
    source = (
        f"{normalized}/perpetua"
        if source_root is None
        else _safe_absolute_path(source_root, "source root")
    )
    return replace(
        deployment,
        remote=RemotePathsLock(
            source_root=source,
            runtime_root=f"{normalized}/perpetua-runtime",
            data_root=f"{normalized}/perpetua-data",
        ),
    )


def with_live_source_root(
    deployment: ProvisionableDeployment, source_root: str
) -> ProvisionableDeployment:
    source = _safe_absolute_path(source_root, "source root")
    return replace(deployment, remote=replace(deployment.remote, source_root=source))


def _table(value: object, fields: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        actual = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise DeploymentLockError(
            f"{label} fields must be {sorted(fields)}, got {actual}"
        )
    return value


def _runtime_image(value: object) -> PendingRuntimeImage | LockedRuntimeImage:
    status = value.get("status") if isinstance(value, dict) else None
    common = {"status", "registry", "repository", "platform"}
    if status == "pending":
        table = dict(_table(value, common, "runtime_image"))
        table.pop("status")
        return PendingRuntimeImage(**table)
    if status != "locked":
        raise DeploymentLockError("runtime_image.status must be pending or locked")
    table = dict(
        _table(
            value,
            common
            | {
                "manifest_digest",
                "docker_config_digest",
                "compressed_bytes",
                "docker_image_bytes",
                "build_manifest_sha256",
            },
            "runtime_image",
        )
    )
    table.pop("status")
    for name in ("manifest_digest", "docker_config_digest"):
        validate_digest(table[name], f"runtime_image.{name}")
    for name in ("compressed_bytes", "docker_image_bytes"):
        validate_size(table[name], f"runtime_image.{name}", positive=True)
    validate_sha256(
        table["build_manifest_sha256"], "runtime_image.build_manifest_sha256"
    )
    return LockedRuntimeImage(**table)


def _models(value: object) -> tuple[HuggingFaceModelSpec, ...]:
    if not isinstance(value, list):
        raise DeploymentLockError("huggingface_models must be an array of tables")
    fields = {"repo_id", "revision", "selected_bytes", "include", "exclude"}
    models = []
    for index, item in enumerate(value):
        table = _table(item, fields, f"huggingface_models[{index}]")
        models.append(
            HuggingFaceModelSpec(
                repo_id=table["repo_id"],
                revision=table["revision"],
                selected_bytes=table["selected_bytes"],
                include=tuple(table["include"]),
                exclude=tuple(table["exclude"]),
            )
        )
    return validate_pinned_models(models)


def parse_deployment_lock(source: str) -> DeploymentLock:
    try:
        root = _table(
            tomllib.loads(source),
            {
                "schema_version",
                "sources",
                "runtime_image",
                "smplx",
                "bedlam",
                "huggingface_models",
                "storage",
            },
            "deployment lock",
        )
        if root["schema_version"] != SCHEMA_VERSION:
            raise DeploymentLockError(f"schema_version must equal {SCHEMA_VERSION}")
        sources = _table(root["sources"], {"pipeline", "infinigen"}, "sources")
        smplx = _table(
            root["smplx"], {"asset_name", "model_path", "model_sha256"}, "smplx"
        )
        validate_sha256(smplx["model_sha256"], "smplx.model_sha256")
        bedlam = _table(root["bedlam"], {"required_paths"}, "bedlam")
        storage = _table(root["storage"], {"headroom_bytes"}, "storage")
        return DeploymentLock(
            sources=SourcesLock(**sources),
            runtime_image=_runtime_image(root["runtime_image"]),
            smplx=SmplxAsset(**smplx),
            bedlam=BedlamAsset(tuple(bedlam["required_paths"])),
            huggingface_models=_models(root["huggingface_models"]),
            headroom_bytes=validate_size(
                storage["headroom_bytes"], "storage.headroom_bytes"
            ),
        )
    except (tomllib.TOMLDecodeError, IntegrityError, HuggingFaceSpecError) as error:
        raise DeploymentLockError(f"deployment lock is invalid: {error}") from error


def load_deployment_lock(path: str | Path) -> DeploymentLock:
    try:
        source = Path(path).expanduser().read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise DeploymentLockError(
            f"could not read deployment lock {path}: {error}"
        ) from error
    return parse_deployment_lock(source)
