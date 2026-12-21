"""Capture exact evaluated actor surfaces while Cycles already owns the frame."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

if TYPE_CHECKING:
    from .config import RenderConfig

SURFACE_DIRECTORY = "actor_surfaces"
SURFACE_MANIFEST = "manifest.json"
SURFACE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EvaluatedActorSurface:
    vertices_world: np.ndarray
    triangles: np.ndarray | None = None


def evaluate_actor_surface(
    object_name: str, *, include_triangles: bool
) -> EvaluatedActorSurface:
    """Read one actor's current evaluated mesh without changing scene time."""

    import bpy

    obj = bpy.data.objects.get(object_name)
    if obj is None or obj.type != "MESH":
        raise ValueError(f"scene is missing actor mesh object {object_name!r}")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
    if mesh is None or not len(mesh.vertices):
        raise ValueError(f"actor mesh object {object_name!r} evaluated empty")
    try:
        local = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get("co", local.reshape(-1))
        matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
        world = local.astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
        triangles = None
        if include_triangles:
            mesh.calc_loop_triangles()
            triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", triangles.reshape(-1))
            if not len(triangles):
                raise ValueError(f"actor mesh object {object_name!r} has no triangles")
        return EvaluatedActorSurface(
            vertices_world=np.asarray(world, dtype=np.float32),
            triangles=triangles,
        )
    finally:
        evaluated.to_mesh_clear()


def _topology_digest(triangles: np.ndarray) -> str:
    values = np.ascontiguousarray(triangles, dtype=np.int32)
    digest = hashlib.sha256()
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


class ActorSurfaceChunkWriter:
    """Transactionally record one render chunk's actor surfaces frame by frame."""

    def __init__(
        self,
        config: RenderConfig,
        actor_meshes: Sequence[tuple[int, str]],
        *,
        evaluator: Callable[..., EvaluatedActorSurface] = evaluate_actor_surface,
    ) -> None:
        self.config = config
        self.actor_meshes = tuple(actor_meshes)
        self.actor_mesh_names = tuple(name for _, name in self.actor_meshes)
        if any(
            not isinstance(actor_index, int)
            or isinstance(actor_index, bool)
            or actor_index < 0
            or not isinstance(name, str)
            or not name
            for actor_index, name in self.actor_meshes
        ):
            raise ValueError("actor meshes must contain nonnegative indices and names")
        if len(set(self.actor_mesh_names)) != len(self.actor_mesh_names):
            raise ValueError("actor mesh names must be unique")
        self.evaluator = evaluator
        self.output_root = config.output_root / SURFACE_DIRECTORY
        self.staging_root = config.output_root / f".{SURFACE_DIRECTORY}.staging"
        if self.output_root.exists() or self.staging_root.exists():
            raise FileExistsError(self.output_root if self.output_root.exists() else self.staging_root)
        self.staging_root.mkdir(parents=True)
        self._next_frame = config.start_frame
        self._vertices: list[np.memmap] = []
        self._actors: list[dict[str, Any]] = []
        self._closed = False

    def capture(self, frame: int) -> None:
        if self._closed:
            raise RuntimeError("actor surface writer is closed")
        if frame != self._next_frame:
            raise ValueError(
                f"actor surface frames must be contiguous; expected {self._next_frame}, got {frame}"
            )
        first = frame == self.config.start_frame
        surfaces = [
            self.evaluator(name, include_triangles=first)
            for name in self.actor_mesh_names
        ]
        frame_index = frame - self.config.start_frame
        if first:
            for (actor_index, name), surface in zip(
                self.actor_meshes, surfaces, strict=True
            ):
                vertices = np.asarray(surface.vertices_world)
                triangles = np.asarray(surface.triangles)
                if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype != np.float32:
                    raise ValueError("evaluated actor vertices must be float32 (V, 3)")
                if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype != np.int32:
                    raise ValueError("evaluated actor triangles must be int32 (T, 3)")
                if np.any(triangles < 0) or np.any(triangles >= len(vertices)):
                    raise ValueError(f"actor mesh {name!r} contains an invalid triangle")
                vertex_name = f"actor_{actor_index:04d}_vertices_world.npy"
                triangle_name = f"actor_{actor_index:04d}_triangles.npy"
                vertex_array = np.lib.format.open_memmap(
                    self.staging_root / vertex_name,
                    mode="w+",
                    dtype=np.float32,
                    shape=(self.config.frame_count, len(vertices), 3),
                )
                np.save(self.staging_root / triangle_name, triangles, allow_pickle=False)
                self._vertices.append(vertex_array)
                self._actors.append(
                    {
                        "actor_index": actor_index,
                        "object_name": name,
                        "vertex_count": len(vertices),
                        "triangle_count": len(triangles),
                        "topology_sha256": _topology_digest(triangles),
                        "vertices": vertex_name,
                        "triangles": triangle_name,
                    }
                )
        for record, output, surface in zip(
            self._actors, self._vertices, surfaces, strict=True
        ):
            vertices = np.asarray(surface.vertices_world)
            expected = (record["vertex_count"], 3)
            if vertices.dtype != np.float32 or vertices.shape != expected:
                raise ValueError(
                    f"actor mesh {record['object_name']!r} vertices changed from {expected} "
                    f"float32 to {vertices.shape} {vertices.dtype}"
                )
            if not np.all(np.isfinite(vertices)):
                raise ValueError(f"actor mesh {record['object_name']!r} contains non-finite vertices")
            output[frame_index] = vertices
        self._next_frame += 1

    def finalize(self) -> Path:
        from .metadata import atomic_write_json, file_sha256

        if self._closed:
            raise RuntimeError("actor surface writer is closed")
        if self._next_frame != self.config.end_frame + 1:
            raise RuntimeError(
                f"captured through frame {self._next_frame - 1}; expected {self.config.end_frame}"
            )
        for output in self._vertices:
            output.flush()
        self._vertices.clear()
        for record in self._actors:
            record["vertices_sha256"] = file_sha256(self.staging_root / record["vertices"])
            record["triangles_sha256"] = file_sha256(self.staging_root / record["triangles"])
        atomic_write_json(
            self.staging_root / SURFACE_MANIFEST,
            {
                "schema_version": SURFACE_SCHEMA_VERSION,
                "start_frame": self.config.start_frame,
                "end_frame": self.config.end_frame,
                "frame_count": self.config.frame_count,
                "actors": self._actors,
            },
        )
        os.replace(self.staging_root, self.output_root)
        self._closed = True
        return self.output_root / SURFACE_MANIFEST

    def abort(self) -> None:
        if not self._closed:
            self._vertices.clear()
            shutil.rmtree(self.staging_root, ignore_errors=True)
            self._closed = True


def load_chunk_surface_manifest(config: RenderConfig) -> dict[str, Any]:
    from .metadata import file_sha256

    path = config.output_root / SURFACE_DIRECTORY / SURFACE_MANIFEST
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid actor surface manifest at {path}: {exc}") from exc
    if set(document) != {"schema_version", "start_frame", "end_frame", "frame_count", "actors"}:
        raise ValueError(f"actor surface manifest has unexpected keys: {path}")
    if (
        document["schema_version"] != SURFACE_SCHEMA_VERSION
        or document["start_frame"] != config.start_frame
        or document["end_frame"] != config.end_frame
        or document["frame_count"] != config.frame_count
        or not isinstance(document["actors"], list)
    ):
        raise ValueError(f"actor surface manifest does not match render chunk: {path}")
    expected_actor_keys = {
        "actor_index", "object_name", "vertex_count", "triangle_count",
        "topology_sha256", "vertices", "triangles", "vertices_sha256",
        "triangles_sha256",
    }
    object_names: set[str] = set()
    for index, actor in enumerate(document["actors"]):
        if not isinstance(actor, dict) or set(actor) != expected_actor_keys:
            raise ValueError(f"actor surface record {index} is malformed")
        if (
            not isinstance(actor["actor_index"], int)
            or isinstance(actor["actor_index"], bool)
            or actor["actor_index"] < 0
            or not isinstance(actor["object_name"], str)
            or not actor["object_name"]
            or actor["object_name"] in object_names
        ):
            raise ValueError(f"actor surface record {index} has invalid identity")
        object_names.add(actor["object_name"])
        vertices_path = path.parent / actor["vertices"]
        triangles_path = path.parent / actor["triangles"]
        vertices = np.load(vertices_path, mmap_mode="r", allow_pickle=False)
        triangles = np.load(triangles_path, mmap_mode="r", allow_pickle=False)
        if vertices.shape != (config.frame_count, actor["vertex_count"], 3) or vertices.dtype != np.float32:
            raise ValueError(f"actor surface vertices have invalid shape or dtype: {vertices_path}")
        if triangles.shape != (actor["triangle_count"], 3) or triangles.dtype != np.int32:
            raise ValueError(f"actor surface triangles have invalid shape or dtype: {triangles_path}")
        if file_sha256(vertices_path) != actor["vertices_sha256"]:
            raise ValueError(f"actor surface vertices digest mismatch: {vertices_path}")
        if file_sha256(triangles_path) != actor["triangles_sha256"]:
            raise ValueError(f"actor surface triangles digest mismatch: {triangles_path}")
        if _topology_digest(triangles) != actor["topology_sha256"]:
            raise ValueError(f"actor surface topology digest mismatch: {triangles_path}")
    return document


def assemble_actor_surface_manifest(
    config: RenderConfig, *, static_mesh_names: Sequence[str]
) -> Path:
    """Publish one top-level index over validated chunk-local surface arrays."""
    from .metadata import atomic_write_json, chunk_config, file_sha256

    chunks = []
    reference: list[tuple[int, str, int, int, str]] | None = None
    for start_frame, end_frame in config.chunks:
        chunk = chunk_config(config, start_frame, end_frame)
        document = load_chunk_surface_manifest(chunk)
        identity = [
            (
                actor["actor_index"], actor["object_name"], actor["vertex_count"],
                actor["triangle_count"], actor["topology_sha256"],
            )
            for actor in document["actors"]
        ]
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError("actor surface topology changed between render chunks")
        manifest_path = chunk.output_root / SURFACE_DIRECTORY / SURFACE_MANIFEST
        chunks.append(
            {
                "start_frame": start_frame,
                "end_frame": end_frame,
                "manifest": str(manifest_path.relative_to(config.output_root)),
                "sha256": file_sha256(manifest_path),
            }
        )
    root = config.output_root / SURFACE_DIRECTORY
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    path = root / SURFACE_MANIFEST
    atomic_write_json(
        path,
        {
            "schema_version": SURFACE_SCHEMA_VERSION,
            "start_frame": config.start_frame,
            "end_frame": config.end_frame,
            "frame_count": config.frame_count,
            "actor_names": [] if reference is None else [item[1] for item in reference],
            "static_mesh_names": list(static_mesh_names),
            "chunks": chunks,
        },
    )
    return path


__all__ = [
    "ActorSurfaceChunkWriter",
    "EvaluatedActorSurface",
    "SURFACE_DIRECTORY",
    "SURFACE_MANIFEST",
    "assemble_actor_surface_manifest",
    "evaluate_actor_surface",
    "load_chunk_surface_manifest",
]
