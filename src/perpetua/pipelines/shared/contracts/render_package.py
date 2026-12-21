"""Strict reader for a completed render package tied to a scene package."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .scene_package import ScenePackage, file_sha256, load_scene_package

SCHEMA_VERSION = 2
MANIFEST_NAME = "render_manifest.json"


@dataclass(frozen=True)
class ActorSurfaceArray:
    path: Path
    sha256: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class ActorSurfaceChunk:
    start_frame: int
    end_frame: int
    vertices_world: ActorSurfaceArray
    triangles: ActorSurfaceArray


@dataclass(frozen=True)
class ActorSurfaceActor:
    actor_index: int
    object_name: str
    vertex_count: int
    triangle_count: int
    topology_sha256: str
    chunks: tuple[ActorSurfaceChunk, ...]


@dataclass(frozen=True)
class ActorSurfacePackage:
    manifest_path: Path
    actors: tuple[ActorSurfaceActor, ...]
    static_mesh_names: tuple[str, ...]

    @property
    def by_object_name(self) -> Mapping[str, ActorSurfaceActor]:
        return {actor.object_name: actor for actor in self.actors}


@dataclass(frozen=True)
class RenderPackage:
    root: Path
    manifest_path: Path
    scene_package: ScenePackage
    camera_names: tuple[str, ...]
    config: Mapping[str, Any]
    document: Mapping[str, Any]
    actor_surfaces: ActorSurfacePackage | None


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _relative_file(root: Path, value: object, label: str, *, require_exists: bool = True) -> Path:
    if not isinstance(value, str):
        raise ValueError(f"{label} path must be a string")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} path must stay inside the render package")
    resolved_root = root.resolve()
    path = (resolved_root / relative).resolve()
    try:
        path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"{label} path must stay inside the render package") from exc
    if require_exists and not path.is_file():
        raise FileNotFoundError(path)
    return path


def _digest(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a SHA-256 digest")
    return value


def _load_actor_surfaces(
    render_root: Path,
    reference: object,
    *,
    start_frame: int,
    end_frame: int,
    verify_artifacts: bool = True,
    defer_actor_arrays: bool = False,
) -> ActorSurfacePackage | None:
    if reference is None:
        return None
    record = _object(reference, "render actor_surfaces")
    if set(record) != {"path", "sha256"}:
        raise ValueError("render actor_surfaces reference is malformed")
    manifest_path = _relative_file(render_root, record["path"], "actor surfaces")
    if verify_artifacts and file_sha256(manifest_path) != _digest(record["sha256"], "actor surfaces digest"):
        raise ValueError("actor surfaces manifest digest mismatch")
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "schema_version",
        "start_frame",
        "end_frame",
        "frame_count",
        "actor_names",
        "static_mesh_names",
        "chunks",
    }
    if not isinstance(document, dict) or set(document) != expected:
        raise ValueError("actor surfaces manifest is malformed")
    if (
        document["schema_version"] != 1
        or document["start_frame"] != start_frame
        or document["end_frame"] != end_frame
        or document["frame_count"] != end_frame - start_frame + 1
        or not isinstance(document["actor_names"], list)
        or not isinstance(document["static_mesh_names"], list)
        or not isinstance(document["chunks"], list)
    ):
        raise ValueError("actor surfaces timeline does not match the render package")
    actor_names = document["actor_names"]
    if (
        any(not isinstance(name, str) or not name for name in actor_names)
        or len(set(actor_names)) != len(actor_names)
    ):
        raise ValueError("actor surface names must be unique non-empty strings")
    static_mesh_names = tuple(document["static_mesh_names"])
    if (
        any(not isinstance(name, str) or not name for name in static_mesh_names)
        or len(set(static_mesh_names)) != len(static_mesh_names)
        or set(static_mesh_names) & set(actor_names)
    ):
        raise ValueError("static mesh names must be unique and distinct from actors")

    per_actor: list[list[ActorSurfaceChunk]] = [
        [] for _ in actor_names
    ]
    identities: list[tuple[int, str, int, int, str]] | None = None
    next_frame = start_frame
    for chunk_index, chunk_value in enumerate(document["chunks"]):
        chunk = _object(chunk_value, f"actor surfaces chunk {chunk_index}")
        if set(chunk) != {"start_frame", "end_frame", "manifest", "sha256"}:
            raise ValueError(f"actor surfaces chunk {chunk_index} is malformed")
        chunk_start = chunk["start_frame"]
        chunk_end = chunk["end_frame"]
        if (
            chunk_start != next_frame
            or not isinstance(chunk_end, int)
            or chunk_end < chunk_start
        ):
            raise ValueError("actor surface chunks are not contiguous")
        next_frame = chunk_end + 1
        child_path = _relative_file(render_root, chunk["manifest"], "actor surface chunk")
        if verify_artifacts and file_sha256(child_path) != _digest(
            chunk["sha256"], "actor surface chunk digest"
        ):
            raise ValueError(f"actor surface chunk {chunk_index} digest mismatch")
        child = json.loads(child_path.read_text(encoding="utf-8"))
        if (
            not isinstance(child, dict)
            or child.get("schema_version") != 1
            or child.get("start_frame") != chunk_start
            or child.get("end_frame") != chunk_end
            or child.get("frame_count") != chunk_end - chunk_start + 1
            or not isinstance(child.get("actors"), list)
        ):
            raise ValueError(f"actor surface chunk {chunk_index} manifest is malformed")
        if len(child["actors"]) != len(per_actor):
            raise ValueError(f"actor surface chunk {chunk_index} has the wrong actor count")
        current_identities = []
        for actor_index, actor_value in enumerate(child["actors"]):
            actor = _object(actor_value, f"actor surface actor {actor_index}")
            required = {
                "actor_index", "object_name", "vertex_count", "triangle_count",
                "topology_sha256", "vertices", "triangles", "vertices_sha256",
                "triangles_sha256",
            }
            if set(actor) != required:
                raise ValueError(f"actor surface actor {actor_index} is malformed")
            vertex_count = actor["vertex_count"]
            triangle_count = actor["triangle_count"]
            if (
                not isinstance(actor["object_name"], str)
                or not actor["object_name"]
                or not isinstance(actor["actor_index"], int)
                or isinstance(actor["actor_index"], bool)
                or actor["actor_index"] < 0
                or not isinstance(vertex_count, int)
                or isinstance(vertex_count, bool)
                or vertex_count <= 0
                or not isinstance(triangle_count, int)
                or isinstance(triangle_count, bool)
                or triangle_count <= 0
            ):
                raise ValueError(f"actor surface actor {actor_index} is malformed")
            identity = (
                actor["actor_index"],
                actor["object_name"],
                vertex_count,
                triangle_count,
                _digest(actor["topology_sha256"], "actor topology digest"),
            )
            current_identities.append(identity)
            vertices = _relative_file(
                child_path.parent, actor["vertices"], "actor vertices", require_exists=not defer_actor_arrays
            )
            triangles = _relative_file(
                child_path.parent, actor["triangles"], "actor triangles", require_exists=not defer_actor_arrays
            )
            vertex_digest = _digest(actor["vertices_sha256"], "actor vertices digest")
            triangle_digest = _digest(actor["triangles_sha256"], "actor triangles digest")
            if verify_artifacts and not defer_actor_arrays and (
                file_sha256(vertices) != vertex_digest
                or file_sha256(triangles) != triangle_digest
            ):
                raise ValueError(f"actor surface actor {actor_index} array digest mismatch")
            if not defer_actor_arrays:
                vertex_array = np.load(vertices, mmap_mode="r", allow_pickle=False)
                triangle_array = np.load(triangles, mmap_mode="r", allow_pickle=False)
                expected_frames = chunk_end - chunk_start + 1
                if (
                    vertex_array.shape != (expected_frames, vertex_count, 3)
                    or vertex_array.dtype != np.float32
                    or triangle_array.shape != (triangle_count, 3)
                    or triangle_array.dtype != np.int32
                ):
                    raise ValueError(
                        f"actor surface actor {actor_index} array shape or dtype mismatch"
                    )
            per_actor[actor_index].append(
                ActorSurfaceChunk(
                    start_frame=chunk_start,
                    end_frame=chunk_end,
                    vertices_world=ActorSurfaceArray(
                        vertices,
                        vertex_digest,
                        (chunk_end - chunk_start + 1, vertex_count, 3),
                        "float32",
                    ),
                    triangles=ActorSurfaceArray(
                        triangles,
                        triangle_digest,
                        (triangle_count, 3),
                        "int32",
                    ),
                )
            )
        if identities is None:
            identities = current_identities
        elif current_identities != identities:
            raise ValueError("actor surface identity changed between chunks")
    if next_frame != end_frame + 1:
        raise ValueError("actor surface chunks do not cover the render timeline")
    identities = [] if identities is None else identities
    if [identity[1] for identity in identities] != actor_names:
        raise ValueError("actor surface names do not match chunk actors")
    return ActorSurfacePackage(
        manifest_path=manifest_path,
        actors=tuple(
            ActorSurfaceActor(*identity, chunks=tuple(per_actor[position]))
            for position, identity in enumerate(identities)
        ),
        static_mesh_names=static_mesh_names,
    )


def load_render_package(
    root: str | Path,
    scene_package: ScenePackage | str | Path,
    *,
    verify_artifacts: bool = True,
    defer_actor_arrays: bool = False,
) -> RenderPackage:
    """Authenticate render metadata against its complete scene-package input."""

    render_root = Path(root).expanduser().resolve(strict=True)
    scene = (
        scene_package
        if isinstance(scene_package, ScenePackage)
        else load_scene_package(scene_package, verify_artifacts=verify_artifacts)
    )
    manifest_path = render_root / MANIFEST_NAME
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"render manifest is not valid UTF-8 JSON: {manifest_path}") from exc
    expected_keys = {
        "schema_version",
        "status",
        "config",
        "completed_chunks",
        "finalized_cameras",
        "actor_surfaces",
    }
    if not isinstance(document, dict) or set(document) != expected_keys:
        raise ValueError("render manifest keys do not match schema version 2")
    if document["schema_version"] != SCHEMA_VERSION or isinstance(
        document["schema_version"], bool
    ):
        raise ValueError(f"render manifest must use schema version {SCHEMA_VERSION}")
    if document["status"] != "complete":
        raise ValueError("render package is not complete")
    config = _object(document["config"], "render config")
    scene_record = _object(config.get("scene_package"), "render scene_package")
    scene_package_path = Path(str(scene_record.get("path", ""))).expanduser().resolve()
    if scene_package_path != scene.manifest_path:
        raise ValueError("render package belongs to a different scene package")
    rendered_scene_path = Path(str(config.get("scene_path", ""))).expanduser().resolve()
    if rendered_scene_path != scene.scene.path:
        raise ValueError("rendered scene path does not match the scene package")
    camera_names = tuple(config.get("camera_names", ()))
    if camera_names != scene.camera_names:
        raise ValueError("render cameras do not match the scene package")
    if (
        config.get("start_frame") != scene.timeline.start_frame
        or config.get("end_frame") != scene.timeline.end_frame
        or float(config.get("fps", -1)) != scene.timeline.fps
    ):
        raise ValueError("render timeline does not match the scene package")
    finalized = document["finalized_cameras"]
    if not isinstance(finalized, list) or set(finalized) != set(camera_names):
        raise ValueError("render manifest does not finalize every package camera")
    for camera_name in camera_names:
        if not (render_root / camera_name).is_dir():
            raise FileNotFoundError(render_root / camera_name)
    actor_surfaces = _load_actor_surfaces(
        render_root,
        document["actor_surfaces"],
        start_frame=int(config["start_frame"]),
        end_frame=int(config["end_frame"]),
        verify_artifacts=verify_artifacts,
        defer_actor_arrays=defer_actor_arrays,
    )
    return RenderPackage(
        root=render_root,
        manifest_path=manifest_path,
        scene_package=scene,
        camera_names=camera_names,
        config=config,
        document=document,
        actor_surfaces=actor_surfaces,
    )


__all__ = [
    "MANIFEST_NAME",
    "ActorSurfaceActor",
    "ActorSurfaceArray",
    "ActorSurfaceChunk",
    "ActorSurfacePackage",
    "RenderPackage",
    "load_render_package",
]
