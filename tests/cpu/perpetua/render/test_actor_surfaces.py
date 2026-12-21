from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from perpetua.pipelines.shared.render.actor_surfaces import (
    ActorSurfaceChunkWriter,
    EvaluatedActorSurface,
    assemble_actor_surface_manifest,
    load_chunk_surface_manifest,
)
from perpetua.pipelines.shared.render.config import RenderConfig
from perpetua.pipelines.shared.render.metadata import chunk_config


def _config(tmp_path: Path, **overrides: object) -> RenderConfig:
    scene = tmp_path / "scene.blend"
    scene.touch()
    recipe = tmp_path / "actor_recipe.json"
    validation = tmp_path / "actor_validation.json"
    recipe.write_text("{}\n", encoding="utf-8")
    validation.write_text("{}\n", encoding="utf-8")
    values = {
        "scene_path": scene,
        "output_root": tmp_path / "render",
        "camera_names": ("Camera_View0",),
        "start_frame": 1,
        "end_frame": 4,
        "fps": 30,
        "width": 520,
        "height": 520,
        "samples": 1,
        "exr_reader_python": None,
        "output_passes": ("rgb",),
        "chunk_size": 2,
        "actor_recipe_path": recipe,
        "actor_validation_path": validation,
        "capture_actor_surfaces": True,
    }
    values.update(overrides)
    return RenderConfig(**values)


def _surface(frame: int, *, include_triangles: bool) -> EvaluatedActorSurface:
    vertices = np.asarray(
        ((frame, 0, 0), (frame, 1, 0), (frame, 0, 1)), dtype=np.float32
    )
    triangles = np.asarray(((0, 1, 2),), dtype=np.int32) if include_triangles else None
    return EvaluatedActorSurface(vertices, triangles)


def test_chunk_writer_records_contiguous_world_surfaces(tmp_path: Path) -> None:
    config = _config(tmp_path, end_frame=2, chunk_size=None)
    config.output_root.mkdir(parents=True)
    calls = []

    def evaluate(name: str, *, include_triangles: bool) -> EvaluatedActorSurface:
        calls.append((name, include_triangles))
        return _surface(len(calls), include_triangles=include_triangles)

    writer = ActorSurfaceChunkWriter(config, ((0, "ActorMesh"),), evaluator=evaluate)
    writer.capture(1)
    writer.capture(2)
    manifest = writer.finalize()

    document = load_chunk_surface_manifest(config)
    vertices = np.load(manifest.parent / document["actors"][0]["vertices"])
    assert vertices.shape == (2, 3, 3)
    assert vertices.dtype == np.float32
    assert vertices[:, 0, 0].tolist() == [1.0, 2.0]
    assert calls == [("ActorMesh", True), ("ActorMesh", False)]


def test_chunk_writer_rejects_noncontiguous_frames(tmp_path: Path) -> None:
    config = _config(tmp_path, end_frame=2, chunk_size=None)
    config.output_root.mkdir(parents=True)
    writer = ActorSurfaceChunkWriter(
        config,
        ((0, "ActorMesh"),),
        evaluator=lambda _name, *, include_triangles: _surface(
            1, include_triangles=include_triangles
        ),
    )
    with pytest.raises(ValueError, match="expected 1, got 2"):
        writer.capture(2)
    writer.abort()


def test_assembled_manifest_indexes_chunk_surfaces(tmp_path: Path) -> None:
    config = _config(tmp_path)
    for start, end in config.chunks:
        chunk = chunk_config(config, start, end)
        chunk.output_root.mkdir(parents=True)
        writer = ActorSurfaceChunkWriter(
            chunk,
            ((0, "ActorMesh"),),
            evaluator=lambda _name, *, include_triangles, start=start: _surface(
                start, include_triangles=include_triangles
            ),
        )
        for frame in range(start, end + 1):
            writer.capture(frame)
        writer.finalize()

    manifest = assemble_actor_surface_manifest(
        config, static_mesh_names=("Wall", "Floor")
    )
    document = json.loads(manifest.read_text(encoding="utf-8"))
    assert document["actor_names"] == ["ActorMesh"]
    assert document["static_mesh_names"] == ["Wall", "Floor"]
    assert [(chunk["start_frame"], chunk["end_frame"]) for chunk in document["chunks"]] == [
        (1, 2),
        (3, 4),
    ]
