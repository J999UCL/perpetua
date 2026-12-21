"""Durable run state for Modal-owned indoor executions."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .image import DATA_ROOT

MODAL_STATE_SCHEMA_VERSION = 5
MODAL_STAGE_ORDER = (
    "environment",
    "route",
    "actor",
    "camera",
    "package",
    "render_track",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _identifier(value: str, label: str) -> str:
    if not value or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in value):
        raise ValueError(f"{label} contains unsupported characters")
    return value


@dataclass(frozen=True)
class ModalRunSpec:
    run_id: str
    manifest_relative_path: str
    manifest_content: str
    manifest_sha256: str
    stage_resources: dict[str, str]
    overrides: tuple[str, ...]
    resolved_seed: int
    seed_source: str
    pipeline_commit: str
    infinigen_commit: str
    image_name: str
    resume: bool = False
    upgrade_source: bool = False

    def __post_init__(self) -> None:
        _identifier(self.run_id, "run_id")
        path = Path(self.manifest_relative_path)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".toml":
            raise ValueError("manifest_relative_path must be a repository-relative TOML path")
        digest = hashlib.sha256(self.manifest_content.encode("utf-8")).hexdigest()
        if digest != self.manifest_sha256:
            raise ValueError("manifest_sha256 does not match manifest_content")
        if set(self.stage_resources) != set(MODAL_STAGE_ORDER):
            raise ValueError("stage_resources must define every Modal stage")
        if any(
            not isinstance(resource, str) or not resource
            for resource in self.stage_resources.values()
        ):
            raise ValueError("stage_resources values must be nonempty strings")
        if isinstance(self.resolved_seed, bool) or self.resolved_seed < 0:
            raise ValueError("resolved_seed must be a nonnegative integer")
        if self.seed_source not in ("random", "explicit"):
            raise ValueError("seed_source must be random or explicit")
        for name, commit in (
            ("pipeline_commit", self.pipeline_commit),
            ("infinigen_commit", self.infinigen_commit),
        ):
            if len(commit) != 40 or any(character not in "0123456789abcdef" for character in commit):
                raise ValueError(f"{name} must be a full lowercase Git commit")

    @property
    def run_root(self) -> Path:
        return DATA_ROOT / "runs/indoor" / self.run_id

    def as_dict(self) -> dict[str, Any]:
        document = asdict(self)
        document["overrides"] = list(self.overrides)
        return document

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "ModalRunSpec":
        expected = {
            "run_id",
            "manifest_relative_path",
            "manifest_content",
            "manifest_sha256",
            "stage_resources",
            "overrides",
            "resolved_seed",
            "seed_source",
            "pipeline_commit",
            "infinigen_commit",
            "image_name",
            "resume",
            "upgrade_source",
        }
        keys = set(document)
        if (
            keys not in (expected, expected - {"upgrade_source"})
            or not isinstance(document.get("overrides"), list)
            or not isinstance(document.get("stage_resources"), dict)
        ):
            raise ValueError("Modal run specification is malformed")
        return cls(
            run_id=str(document["run_id"]),
            manifest_relative_path=str(document["manifest_relative_path"]),
            manifest_content=str(document["manifest_content"]),
            manifest_sha256=str(document["manifest_sha256"]),
            stage_resources={
                str(stage): str(resource)
                for stage, resource in document["stage_resources"].items()
            },
            overrides=tuple(str(value) for value in document["overrides"]),
            resolved_seed=int(document["resolved_seed"]),
            seed_source=str(document["seed_source"]),
            pipeline_commit=str(document["pipeline_commit"]),
            infinigen_commit=str(document["infinigen_commit"]),
            image_name=str(document["image_name"]),
            resume=bool(document["resume"]),
            upgrade_source=bool(document.get("upgrade_source", False)),
        )


@dataclass
class ModalStageState:
    status: str = "pending"
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_seconds: float | None = None
    error: str | None = None


@dataclass
class ModalRunState:
    spec: ModalRunSpec
    status: str = "pending"
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    stages: dict[str, ModalStageState] = field(
        default_factory=lambda: {name: ModalStageState() for name in MODAL_STAGE_ORDER}
    )
    active_stage: str | None = None
    error: str | None = None
    result: dict[str, str | None] | None = None

    @property
    def path(self) -> Path:
        return self.spec.run_root / "modal-run.json"

    def start(self, stage: str) -> None:
        record = self._stage(stage)
        if record.status == "complete":
            return
        record.status = "running"
        record.started_at = _utc_now()
        record.finished_at = None
        record.elapsed_seconds = None
        record.error = None
        self.status = "running"
        self.active_stage = stage
        self.error = None
        self.updated_at = _utc_now()

    def complete(self, stage: str, elapsed_seconds: float | None = None) -> None:
        record = self._stage(stage)
        record.status = "complete"
        record.finished_at = _utc_now()
        record.elapsed_seconds = elapsed_seconds
        record.error = None
        if self.active_stage == stage:
            self.active_stage = None
        self.updated_at = _utc_now()

    def fail(self, stage: str, error: str, elapsed_seconds: float | None = None) -> None:
        record = self._stage(stage)
        record.status = "failed"
        record.finished_at = _utc_now()
        record.elapsed_seconds = elapsed_seconds
        record.error = error
        self.status = "failed"
        self.active_stage = stage
        self.error = error
        self.updated_at = _utc_now()

    def finish(self, result: Mapping[str, str | None]) -> None:
        self.status = "complete"
        self.active_stage = None
        self.error = None
        self.result = dict(result)
        self.updated_at = _utc_now()

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MODAL_STATE_SCHEMA_VERSION,
            "spec": self.spec.as_dict(),
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "active_stage": self.active_stage,
            "error": self.error,
            "result": self.result,
            "stages": {name: asdict(record) for name, record in self.stages.items()},
        }

    @classmethod
    def load(cls, path: str | Path) -> "ModalRunState":
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.load_from_dict(document)

    @classmethod
    def load_from_dict(cls, document: Mapping[str, Any]) -> "ModalRunState":
        if not isinstance(document, dict) or document.get("schema_version") != MODAL_STATE_SCHEMA_VERSION:
            raise ValueError("Modal run state has an unsupported schema")
        stages = document.get("stages")
        if not isinstance(stages, dict) or set(stages) != set(MODAL_STAGE_ORDER):
            raise ValueError("Modal run state has an invalid stage set")
        state = cls(
            spec=ModalRunSpec.from_dict(document["spec"]),
            status=str(document["status"]),
            created_at=str(document["created_at"]),
            updated_at=str(document["updated_at"]),
            stages={name: ModalStageState(**stages[name]) for name in MODAL_STAGE_ORDER},
            active_stage=document.get("active_stage"),
            error=document.get("error"),
            result=document.get("result"),
        )
        return state

    def _stage(self, stage: str) -> ModalStageState:
        try:
            return self.stages[stage]
        except KeyError as error:
            raise ValueError(f"unsupported Modal stage: {stage!r}") from error


__all__ = [
    "MODAL_STATE_SCHEMA_VERSION",
    "MODAL_STAGE_ORDER",
    "ModalRunSpec",
    "ModalRunState",
    "ModalStageState",
]
