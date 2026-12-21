# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Paths, schemas, manifests, and immutable-input helpers for tracking stages."""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from perpetua.pipelines.shared.tracking.render_data import (
    RenderLayout,
)
from perpetua.pipelines.shared.tracking.types import (
    DescriptorTable,
    TrackingConfig,
)

CANDIDATE_SCHEMA_VERSION = 3
SHARD_SCHEMA_VERSION = 3

__all__ = ["TrackingPipelinePaths"]


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(document, handle, allow_nan=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


@dataclasses.dataclass(frozen=True)
class TrackingPipelinePaths:
    scene_path: Path | None
    actor_recipe_path: Path | None
    render_root: Path
    work_root: Path
    output_root: Path | None = None
    inputs_root: Path | None = None
    inputs: Any = None
    actor_surfaces: Any = None
    scene_layout_path: Path | None = None

    def __post_init__(self) -> None:
        for name in ("scene_path", "actor_recipe_path", "render_root", "work_root",
                     "output_root", "inputs_root", "scene_layout_path"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value).expanduser().resolve())

    @property
    def candidates_path(self) -> Path:
        return self.work_root / "candidates.npz"

    @property
    def audit_root(self) -> Path:
        return self.work_root / "audit"

    @property
    def shards_root(self) -> Path:
        return self.work_root / "shards"


def _config_document(config: TrackingConfig) -> dict[str, Any]:
    document = dataclasses.asdict(config)
    document["camera_names"] = list(config.camera_names)
    return document


def _config_from_document(document: dict[str, Any]) -> TrackingConfig:
    values = dict(document)
    values["camera_names"] = tuple(values["camera_names"])
    return TrackingConfig(**values)


def _layout_document(layout: RenderLayout) -> dict[str, Any]:
    return dataclasses.asdict(layout)


def _load_candidate_context(
    work_root: str | Path,
) -> tuple[Path, DescriptorTable, dict[str, Any], TrackingConfig, RenderLayout]:
    root = Path(work_root).expanduser().resolve()
    candidate_path = root / "candidates.npz"
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    table, metadata = DescriptorTable.load(candidate_path)
    if metadata.get("schema_version") != CANDIDATE_SCHEMA_VERSION:
        raise ValueError("unsupported candidate schema")
    config = _config_from_document(metadata["config"])
    layout = RenderLayout(**metadata["layout"])
    return root, table, metadata, config, layout
