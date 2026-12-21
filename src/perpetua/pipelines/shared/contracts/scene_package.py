"""Strict, environment-neutral contract for a generated scene."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

SCHEMA_VERSION = 4
MANIFEST_NAME = "scene_package.json"
PIPELINE_KINDS = frozenset({"indoor"})


@dataclass(frozen=True)
class Timeline:
    start_frame: int
    end_frame: int
    frame_count: int
    fps: float

    def __post_init__(self) -> None:
        if isinstance(self.start_frame, bool) or not isinstance(self.start_frame, int):
            raise TypeError("start_frame must be an integer")
        if isinstance(self.end_frame, bool) or not isinstance(self.end_frame, int):
            raise TypeError("end_frame must be an integer")
        if self.start_frame < 0 or self.end_frame < self.start_frame:
            raise ValueError("timeline frame range is invalid")
        if self.frame_count != self.end_frame - self.start_frame + 1:
            raise ValueError("timeline frame_count does not match its inclusive range")
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError("timeline fps must be finite and positive")

    def to_document(self) -> dict[str, int | float]:
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "frame_count": self.frame_count,
            "fps": self.fps,
        }


@dataclass(frozen=True)
class ArtifactRef:
    path: Path
    sha256: str


@dataclass(frozen=True)
class ScenePackage:
    root: Path
    manifest_path: Path
    pipeline: str
    request_digest: str
    seeds: Mapping[str, int]
    identity: Mapping[str, Any]
    timeline: Timeline
    scene: ArtifactRef
    environment: Mapping[str, ArtifactRef]
    actor_recipe: ArtifactRef
    actor_validation: ArtifactRef
    camera_recipe: ArtifactRef
    camera_validation: ArtifactRef
    camera_names: tuple[str, ...]
    document: Mapping[str, Any]


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"scene package contains non-finite JSON number {value}")


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"scene package contains duplicate key {key!r}")
        result[key] = value
    return result


def _exact_object(value: object, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    actual = set(value)
    if actual != keys:
        raise ValueError(
            f"{label} keys mismatch; missing={sorted(keys - actual)}, "
            f"extra={sorted(actual - keys)}"
        )
    return value


def _hex_digest(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _plain_name(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "/" in value
        or "\\" in value
        or "\x00" in value
    ):
        raise ValueError(f"{label} must be a plain nonempty name")
    return value


def _relative_path(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError(f"{label} must be a relative file path")
    relative = Path(value)
    if relative.is_absolute() or relative == Path(".") or ".." in relative.parts:
        raise ValueError(f"{label} must stay inside the scene package")
    target = root / relative
    if target.is_symlink() or not target.is_file():
        raise FileNotFoundError(f"{label} is not a plain file: {target}")
    return target


def _artifact(root: Path, value: object, label: str, *, verify_artifacts: bool = True) -> ArtifactRef:
    document = _exact_object(value, {"path", "sha256"}, label)
    path = _relative_path(root, document["path"], f"{label} path")
    digest = _hex_digest(document["sha256"], f"{label} sha256")
    if verify_artifacts and file_sha256(path) != digest:
        raise ValueError(f"{label} hash does not match {path}")
    return ArtifactRef(path=path, sha256=digest)


def _timeline(value: object) -> Timeline:
    document = _exact_object(
        value,
        {"start_frame", "end_frame", "frame_count", "fps"},
        "scene package timeline",
    )
    for field in ("start_frame", "end_frame", "frame_count"):
        if isinstance(document[field], bool) or not isinstance(document[field], int):
            raise ValueError(f"scene package timeline {field} must be an integer")
    fps = document["fps"]
    if isinstance(fps, bool) or not isinstance(fps, (int, float)):
        raise ValueError("scene package timeline fps must be numeric")
    return Timeline(
        start_frame=document["start_frame"],
        end_frame=document["end_frame"],
        frame_count=document["frame_count"],
        fps=float(fps),
    )


def _artifact_document(root: Path, path: str | Path) -> dict[str, str]:
    target = Path(path).expanduser().resolve(strict=True)
    root = root.resolve(strict=True)
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"scene-package artifact must be a plain file: {target}")
    try:
        relative = target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"scene-package artifact is outside {root}: {target}") from exc
    return {"path": relative.as_posix(), "sha256": file_sha256(target)}


def write_scene_package_manifest(
    root: str | Path,
    *,
    pipeline: str,
    request_digest: str,
    seeds: Mapping[str, int],
    identity: Mapping[str, Any],
    timeline: Timeline,
    scene: str | Path,
    environment: Mapping[str, str | Path],
    actor_recipe: str | Path,
    actor_validation: str | Path,
    camera_recipe: str | Path,
    camera_validation: str | Path,
    camera_names: tuple[str, ...],
) -> Path:
    """Write the one canonical manifest after every package artifact exists."""

    package_root = Path(root).expanduser().resolve(strict=True)
    if pipeline not in PIPELINE_KINDS:
        raise ValueError(f"unsupported scene-package pipeline {pipeline!r}")
    _hex_digest(request_digest, "request_digest")
    if set(seeds) != {"scene", "actor", "camera"} or any(
        isinstance(value, bool) or not isinstance(value, int) for value in seeds.values()
    ):
        raise ValueError("scene-package seeds must contain integer scene/actor/camera")
    if not isinstance(identity, Mapping):
        raise TypeError("scene-package identity must be a mapping")
    if not camera_names or len(set(camera_names)) != len(camera_names):
        raise ValueError("scene-package camera names must be nonempty and unique")
    for name in camera_names:
        _plain_name(name, "camera name")
    if not environment:
        raise ValueError("scene package requires environment artifacts")
    environment_document = {
        _plain_name(name, "environment artifact name"): _artifact_document(
            package_root, path
        )
        for name, path in sorted(environment.items())
    }
    document = {
        "schema_version": SCHEMA_VERSION,
        "pipeline": pipeline,
        "request_digest": request_digest,
        "seeds": dict(sorted(seeds.items())),
        "identity": dict(identity),
        "timeline": timeline.to_document(),
        "scene": _artifact_document(package_root, scene),
        "environment": {"artifacts": environment_document},
        "actor": {
            "recipe": _artifact_document(package_root, actor_recipe),
            "validation": _artifact_document(package_root, actor_validation),
        },
        "camera": {
            "recipe": _artifact_document(package_root, camera_recipe),
            "validation": _artifact_document(package_root, camera_validation),
            "names": list(camera_names),
        },
    }
    path = package_root / MANIFEST_NAME
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, path)
    return path


def migrate_scene_package_v3(root: str | Path) -> Path:
    """Upgrade the validation-bearing v3 manifest to the current v4 contract."""

    package_root = Path(root).expanduser().resolve(strict=True)
    manifest_path = package_root / MANIFEST_NAME
    document = json.loads(
        manifest_path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=_reject_constant,
    )
    if not isinstance(document, dict):
        raise ValueError("scene package must be an object")
    version = document.get("schema_version")
    if version == SCHEMA_VERSION:
        return manifest_path
    if version != 3 or set(document) != {
        "schema_version",
        "pipeline",
        "request_digest",
        "seeds",
        "identity",
        "timeline",
        "scene",
        "environment",
        "actor",
        "camera",
        "final_validation",
    }:
        raise ValueError("only scene-package schema v3 can be migrated to v4")
    document.pop("final_validation")
    document["schema_version"] = SCHEMA_VERSION
    temporary = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, manifest_path)
    load_scene_package(package_root)
    return manifest_path


def load_scene_package(root: str | Path, *, verify_artifacts: bool = True) -> ScenePackage:
    """Load a scene package; trusted reruns can skip reading artifacts for hashes."""

    package_root = Path(root).expanduser().resolve(strict=True)
    manifest_path = package_root / MANIFEST_NAME
    try:
        raw = manifest_path.read_bytes()
        document = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"scene package is not valid UTF-8 JSON: {manifest_path}") from exc
    root_document = _exact_object(
        document,
        {
            "schema_version",
            "pipeline",
            "request_digest",
            "seeds",
            "identity",
            "timeline",
            "scene",
            "environment",
            "actor",
            "camera",
        },
        "scene package",
    )
    if root_document["schema_version"] != SCHEMA_VERSION or isinstance(
        root_document["schema_version"], bool
    ):
        raise ValueError(f"scene package must use schema version {SCHEMA_VERSION}")
    pipeline = root_document["pipeline"]
    if pipeline not in PIPELINE_KINDS:
        raise ValueError(f"unsupported scene-package pipeline {pipeline!r}")
    request_digest = _hex_digest(root_document["request_digest"], "request_digest")
    seeds_document = _exact_object(
        root_document["seeds"], {"scene", "actor", "camera"}, "scene package seeds"
    )
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in seeds_document.values()
    ):
        raise ValueError("scene-package seeds must be integers")
    identity = root_document["identity"]
    if not isinstance(identity, dict):
        raise ValueError("scene package identity must be an object")
    timeline = _timeline(root_document["timeline"])
    scene = _artifact(package_root, root_document["scene"], "scene", verify_artifacts=verify_artifacts)
    environment_document = _exact_object(
        root_document["environment"], {"artifacts"}, "scene package environment"
    )
    raw_artifacts = environment_document["artifacts"]
    if not isinstance(raw_artifacts, dict) or not raw_artifacts:
        raise ValueError("scene package environment artifacts must be a nonempty object")
    environment = {
        _plain_name(name, "environment artifact name"): _artifact(
            package_root, value, f"environment artifact {name!r}", verify_artifacts=verify_artifacts
        )
        for name, value in raw_artifacts.items()
    }
    actor_document = _exact_object(
        root_document["actor"], {"recipe", "validation"}, "scene package actor"
    )
    camera_document = _exact_object(
        root_document["camera"],
        {"recipe", "validation", "names"},
        "scene package camera",
    )
    actor_recipe = _artifact(package_root, actor_document["recipe"], "actor recipe", verify_artifacts=verify_artifacts)
    actor_validation = _artifact(
        package_root, actor_document["validation"], "actor validation", verify_artifacts=verify_artifacts
    )
    camera_recipe = _artifact(
        package_root, camera_document["recipe"], "camera recipe", verify_artifacts=verify_artifacts
    )
    camera_validation = _artifact(
        package_root, camera_document["validation"], "camera validation", verify_artifacts=verify_artifacts
    )
    names = camera_document["names"]
    if not isinstance(names, list) or not names:
        raise ValueError("scene package camera names must be a nonempty list")
    camera_names = tuple(_plain_name(name, "camera name") for name in names)
    if len(set(camera_names)) != len(camera_names):
        raise ValueError("scene package camera names must be unique")
    return ScenePackage(
        root=package_root,
        manifest_path=manifest_path,
        pipeline=pipeline,
        request_digest=request_digest,
        seeds=MappingProxyType(dict(seeds_document)),
        identity=MappingProxyType(dict(identity)),
        timeline=timeline,
        scene=scene,
        environment=MappingProxyType(environment),
        actor_recipe=actor_recipe,
        actor_validation=actor_validation,
        camera_recipe=camera_recipe,
        camera_validation=camera_validation,
        camera_names=camera_names,
        document=MappingProxyType(root_document),
    )


__all__ = [
    "ArtifactRef",
    "MANIFEST_NAME",
    "PIPELINE_KINDS",
    "SCHEMA_VERSION",
    "ScenePackage",
    "Timeline",
    "file_sha256",
    "load_scene_package",
    "migrate_scene_package_v3",
    "write_scene_package_manifest",
]
