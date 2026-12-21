from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from perpetua.pipelines.shared.contracts.render_package import (
    load_render_package,
)
from perpetua.pipelines.shared.contracts.scene_package import (
    Timeline,
    file_sha256,
    load_scene_package,
)
from perpetua.pipelines.shared.scene.package import (
    ScenePackageSources,
    publish_scene_package,
)


def _json(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    return path


def _packages(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    scene = source / "scene.blend"
    scene.write_bytes(b"scene")
    package_root = publish_scene_package(
        tmp_path / "scene-package",
        ScenePackageSources(
            pipeline="indoor",
            request_digest="c" * 64,
            seeds={"scene": 1, "actor": 2, "camera": 3},
            identity={},
            timeline=Timeline(1, 2, 2, 30.0),
            scene=scene,
            environment={
                "layout": _json(source / "layout.json", {"schema_version": 1})
            },
            actor_recipe=_json(source / "actor_recipe.json", {"output": {}}),
            actor_validation=_json(
                source / "actor_validation.json", {"valid": True}
            ),
            camera_recipe=_json(source / "camera_recipe.json", {"output": {}}),
            camera_validation=_json(
                source / "camera_validation.json", {"valid": True}
            ),
            camera_names=("Camera_View0",),
        ),
    )
    package = load_scene_package(package_root)
    render = tmp_path / "renders"
    (render / "Camera_View0").mkdir(parents=True)
    config = {
        "scene_package": {
            "path": str(package.manifest_path),
            "sha256": file_sha256(package.manifest_path),
        },
        "scene_path": str(package.scene.path),
        "scene_sha256": package.scene.sha256,
        "camera_names": list(package.camera_names),
        "start_frame": 1,
        "end_frame": 2,
        "fps": 30,
    }
    _json(
        render / "render_manifest.json",
        {
            "schema_version": 2,
            "status": "complete",
            "config": config,
            "completed_chunks": ["000001-000002"],
            "finalized_cameras": ["Camera_View0"],
            "actor_surfaces": None,
        },
    )
    return package, render


def test_render_package_is_tied_to_scene_identity(tmp_path: Path) -> None:
    scene, render_root = _packages(tmp_path)
    package = load_render_package(render_root, scene)
    assert package.camera_names == scene.camera_names
    assert package.root == render_root
    assert package.actor_surfaces is None


def test_render_package_accepts_scene_manifest_metadata_change(tmp_path: Path) -> None:
    scene, render_root = _packages(tmp_path)
    scene.manifest_path.write_text(scene.manifest_path.read_text() + "\n")

    package = load_render_package(render_root, scene)

    assert package.scene_package is scene


def test_render_package_rejects_different_scene_path(tmp_path: Path) -> None:
    scene, render_root = _packages(tmp_path)
    manifest_path = render_root / "render_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["config"]["scene_path"] = str(tmp_path / "different.blend")
    _json(manifest_path, manifest)

    with pytest.raises(ValueError, match="scene path"):
        load_render_package(render_root, scene)


def test_render_package_loads_typed_actor_surface_chunks(tmp_path: Path, monkeypatch) -> None:
    scene, render_root = _packages(tmp_path)
    chunk_root = render_root / ".render-chunks/000001-000002/actor_surfaces"
    chunk_root.mkdir(parents=True)
    vertices = chunk_root / "actor_0000_vertices_world.npy"
    triangles = chunk_root / "actor_0000_triangles.npy"
    np.save(vertices, np.zeros((2, 3, 3), dtype=np.float32), allow_pickle=False)
    np.save(triangles, np.asarray(((0, 1, 2),), dtype=np.int32), allow_pickle=False)
    child = _json(
        chunk_root / "manifest.json",
        {
            "schema_version": 1,
            "start_frame": 1,
            "end_frame": 2,
            "frame_count": 2,
            "actors": [
                {
                    "actor_index": 0,
                    "object_name": "ActorMesh",
                    "vertex_count": 3,
                    "triangle_count": 1,
                    "topology_sha256": "a" * 64,
                    "vertices": vertices.name,
                    "triangles": triangles.name,
                    "vertices_sha256": file_sha256(vertices),
                    "triangles_sha256": file_sha256(triangles),
                }
            ],
        },
    )
    top = _json(
        render_root / "actor_surfaces/manifest.json",
        {
            "schema_version": 1,
            "start_frame": 1,
            "end_frame": 2,
            "frame_count": 2,
            "actor_names": ["ActorMesh"],
            "static_mesh_names": ["Wall", "Floor"],
            "chunks": [
                {
                    "start_frame": 1,
                    "end_frame": 2,
                    "manifest": str(child.relative_to(render_root)),
                    "sha256": file_sha256(child),
                }
            ],
        },
    )
    manifest_path = render_root / "render_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["actor_surfaces"] = {
        "path": str(top.relative_to(render_root)),
        "sha256": file_sha256(top),
    }
    _json(manifest_path, manifest)

    package = load_render_package(render_root, scene)
    assert package.actor_surfaces is not None
    actor = package.actor_surfaces.by_object_name["ActorMesh"]
    assert actor.actor_index == 0
    assert package.actor_surfaces.static_mesh_names == ("Wall", "Floor")
    assert actor.chunks[0].vertices_world.shape == (2, 3, 3)
    assert actor.chunks[0].vertices_world.path == vertices

    from perpetua.pipelines.shared.contracts import render_package

    def unexpected_hash(_path):
        raise AssertionError("trusted render inputs must not be rehashed")

    monkeypatch.setattr(render_package, "file_sha256", unexpected_hash)
    trusted = load_render_package(render_root, scene, verify_artifacts=False)
    assert trusted.actor_surfaces.by_object_name["ActorMesh"].chunks[0].vertices_world.path == vertices

    vertices.unlink()
    deferred = load_render_package(render_root, scene, verify_artifacts=False, defer_actor_arrays=True)
    assert deferred.actor_surfaces.by_object_name["ActorMesh"].chunks[0].vertices_world.path == vertices
