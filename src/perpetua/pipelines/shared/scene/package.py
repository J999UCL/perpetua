"""Atomic assembly of environment-specific outputs into one scene package."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from perpetua.pipelines.shared.contracts.scene_package import (
    Timeline,
    file_sha256,
    write_scene_package_manifest,
)


@dataclass(frozen=True)
class ScenePackageSources:
    pipeline: str
    request_digest: str
    seeds: Mapping[str, int]
    identity: Mapping[str, Any]
    timeline: Timeline
    scene: Path
    environment: Mapping[str, Path]
    actor_recipe: Path
    actor_validation: Path
    camera_recipe: Path
    camera_validation: Path
    camera_names: tuple[str, ...]


def _source(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve(strict=True)
    if resolved.is_symlink() or not resolved.is_file():
        raise ValueError(f"{label} must be a plain file: {resolved}")
    return resolved


def _json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain an object")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _copy_json(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _hardlink_scene(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError as exc:
        raise RuntimeError(f"could not hard-link scene into package: {exc}") from exc


def _normalize_actor_contract(package_root: Path) -> tuple[Path, Path]:
    recipe_path = package_root / "actor" / "actor_recipe.json"
    validation_path = package_root / "actor" / "actor_validation.json"
    scene_path = package_root / "scene.blend"
    scene_record = {
        "scene": "../scene.blend",
        "sha256": file_sha256(scene_path),
        "saved": True,
    }
    recipe = _json_object(recipe_path, "actor recipe")
    validation = _json_object(validation_path, "actor validation")
    recipe["output"] = scene_record
    _write_json(recipe_path, recipe)
    validation["output"] = scene_record
    validation["recipe"] = {
        "path": "actor_recipe.json",
        "sha256": file_sha256(recipe_path),
    }
    _write_json(validation_path, validation)
    return recipe_path, validation_path


def _normalize_camera_contract(package_root: Path) -> tuple[Path, Path]:
    recipe_path = package_root / "camera" / "camera_recipe.json"
    validation_path = package_root / "camera" / "camera_validation.json"
    scene_path = package_root / "scene.blend"
    recipe = _json_object(recipe_path, "camera recipe")
    validation = _json_object(validation_path, "camera validation")
    output = {
        "scene": "../scene.blend",
        "sha256": file_sha256(scene_path),
        "saved": True,
    }
    recipe["output"] = output
    _write_json(recipe_path, recipe)
    validation["output"] = output
    validation["recipe"] = {
        "path": "camera_recipe.json",
        "sha256": file_sha256(recipe_path),
    }
    _write_json(validation_path, validation)
    return recipe_path, validation_path


def publish_scene_package(
    output_root: str | Path,
    sources: ScenePackageSources,
) -> Path:
    """Materialize and authenticate one complete package without fallbacks."""

    output = Path(output_root).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    try:
        source_scene = _source(sources.scene, "scene")
        _hardlink_scene(source_scene, output / "scene.blend")
        environment: dict[str, Path] = {}
        for name, source_path in sorted(sources.environment.items()):
            source = _source(source_path, f"environment artifact {name!r}")
            destination = output / "environment" / source.name
            _copy_json(source, destination)
            environment[name] = destination

        actor_recipe_source = _source(sources.actor_recipe, "actor recipe")
        actor_validation_source = _source(
            sources.actor_validation, "actor validation"
        )
        camera_recipe_source = _source(sources.camera_recipe, "camera recipe")
        camera_validation_source = _source(
            sources.camera_validation, "camera validation"
        )
        _copy_json(
            actor_recipe_source, output / "actor" / "actor_recipe.json"
        )
        _copy_json(
            actor_validation_source, output / "actor" / "actor_validation.json"
        )
        _copy_json(
            camera_recipe_source, output / "camera" / "camera_recipe.json"
        )
        _copy_json(
            camera_validation_source,
            output / "camera" / "camera_validation.json",
        )
        actor_recipe, actor_validation = _normalize_actor_contract(output)
        camera_recipe, camera_validation = _normalize_camera_contract(output)
        write_scene_package_manifest(
            output,
            pipeline=sources.pipeline,
            request_digest=sources.request_digest,
            seeds=sources.seeds,
            identity=sources.identity,
            timeline=sources.timeline,
            scene=output / "scene.blend",
            environment=environment,
            actor_recipe=actor_recipe,
            actor_validation=actor_validation,
            camera_recipe=camera_recipe,
            camera_validation=camera_validation,
            camera_names=sources.camera_names,
        )
        return output
    except BaseException:
        shutil.rmtree(output)
        raise


__all__ = ["ScenePackageSources", "publish_scene_package"]
