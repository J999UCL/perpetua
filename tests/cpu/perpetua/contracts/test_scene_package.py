from __future__ import annotations

import json
from pathlib import Path

import pytest

from perpetua.pipelines.shared.contracts.scene_package import (
    Timeline,
    file_sha256,
    load_scene_package,
    migrate_scene_package_v3,
    write_scene_package_manifest,
)


def _json(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _package(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    root = tmp_path / "scene-package"
    paths = {
        "scene": root / "scene.blend",
        "layout": root / "environment" / "layout.json",
        "actor_recipe": root / "actor" / "recipe.json",
        "actor_validation": root / "actor" / "validation.json",
        "camera_recipe": root / "camera" / "recipe.json",
        "camera_validation": root / "camera" / "validation.json",
    }
    paths["scene"].parent.mkdir(parents=True)
    paths["scene"].write_bytes(b"blend")
    _json(paths["layout"], {"schema_version": 1})
    _json(paths["actor_recipe"], {"schema_version": 1})
    _json(paths["actor_validation"], {"valid": True})
    _json(paths["camera_recipe"], {"schema_version": 1})
    _json(paths["camera_validation"], {"valid": True})
    write_scene_package_manifest(
        root,
        pipeline="indoor",
        request_digest="a" * 64,
        seeds={"scene": 3, "actor": 5, "camera": 7},
        identity={"image": "sha256:runtime"},
        timeline=Timeline(1, 4, 4, 30.0),
        scene=paths["scene"],
        environment={"layout": paths["layout"]},
        actor_recipe=paths["actor_recipe"],
        actor_validation=paths["actor_validation"],
        camera_recipe=paths["camera_recipe"],
        camera_validation=paths["camera_validation"],
        camera_names=("Camera_View0", "Camera_View1"),
    )
    return root, paths


def test_scene_package_round_trip_authenticates_every_artifact(tmp_path: Path) -> None:
    root, paths = _package(tmp_path)
    package = load_scene_package(root)
    assert package.pipeline == "indoor"
    assert package.scene.path == paths["scene"]
    assert package.environment["layout"].path == paths["layout"]
    assert package.timeline == Timeline(1, 4, 4, 30.0)
    assert package.camera_names == ("Camera_View0", "Camera_View1")


def test_trusted_scene_load_does_not_read_artifacts_for_hashes(tmp_path, monkeypatch):
    root, paths = _package(tmp_path)
    from perpetua.pipelines.shared.contracts import scene_package

    def unexpected_hash(_path):
        raise AssertionError("trusted scene inputs must not be rehashed")

    monkeypatch.setattr(scene_package, "file_sha256", unexpected_hash)
    package = load_scene_package(root, verify_artifacts=False)
    assert package.scene.path == paths["scene"]
    paths["scene"].unlink()
    with pytest.raises(FileNotFoundError):
        load_scene_package(root, verify_artifacts=False)


def test_scene_package_rejects_previous_schema(tmp_path: Path) -> None:
    root, _paths = _package(tmp_path)
    manifest_path = root / "scene_package.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["schema_version"] = 3
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="schema version 4"):
        load_scene_package(root)


def test_scene_package_migrates_validation_bearing_v3_manifest(tmp_path: Path) -> None:
    root, paths = _package(tmp_path)
    final_validation = _json(root / "final_validation.json", {"valid": False})
    manifest_path = root / "scene_package.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["schema_version"] = 3
    manifest["final_validation"] = {
        "path": final_validation.relative_to(root).as_posix(),
        "sha256": file_sha256(final_validation),
    }
    manifest_path.write_text(json.dumps(manifest))

    migrate_scene_package_v3(root)

    migrated = load_scene_package(root)
    assert migrated.scene.path == paths["scene"]
    document = json.loads(manifest_path.read_text())
    assert document["schema_version"] == 4
    assert "final_validation" not in document


def test_scene_package_rejects_tampered_artifact(tmp_path: Path) -> None:
    root, paths = _package(tmp_path)
    paths["scene"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash does not match"):
        load_scene_package(root)


def test_scene_package_treats_validation_as_diagnostics(tmp_path: Path) -> None:
    root, paths = _package(tmp_path)
    _json(paths["camera_validation"], {"valid": False})
    manifest = json.loads((root / "scene_package.json").read_text())
    manifest["camera"]["validation"]["sha256"] = file_sha256(
        paths["camera_validation"]
    )
    (root / "scene_package.json").write_text(json.dumps(manifest))
    package = load_scene_package(root)
    assert package.camera_validation.path == paths["camera_validation"]


def test_scene_package_rejects_path_escape(tmp_path: Path) -> None:
    root, _paths = _package(tmp_path)
    manifest_path = root / "scene_package.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["scene"]["path"] = "../scene.blend"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="stay inside"):
        load_scene_package(root)


@pytest.mark.parametrize(
    "timeline",
    [
        (1, 4, 3, 30.0),
        (4, 1, -2, 30.0),
        (1, 4, 4, 0.0),
    ],
)
def test_timeline_rejects_inconsistent_ranges(timeline) -> None:
    with pytest.raises(ValueError):
        Timeline(*timeline)
