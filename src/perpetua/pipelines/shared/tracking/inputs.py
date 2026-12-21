"""Portable tracking inputs prepared once from a completed local render."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from perpetua.pipelines.shared.contracts.render_package import (
    ActorSurfaceActor,
    ActorSurfaceArray,
    ActorSurfaceChunk,
    ActorSurfacePackage,
)

MANIFEST_NAME = "tracking_inputs.json"
ProgressCallback = Callable[[dict], None]


@dataclass(frozen=True)
class TrackingInputs:
    root: Path
    start_frame: int
    end_frame: int
    fps: float
    camera_names: tuple[str, ...]
    actor_surfaces: ActorSurfacePackage | None
    actor_mesh_names: tuple[str, ...]
    actor_render_only_names: tuple[str, ...]
    window_path: Path | None
    source: dict


def _progress(callback: ProgressCallback | None, phase: str, **values) -> None:
    event = {"kind": "tracking", "phase": phase, **values}
    print(json.dumps(event), flush=True)
    if callback is not None:
        callback(event)


def _actor_records(render_root: Path, reference: dict | None, files: list) -> dict | None:
    if reference is None:
        return None
    manifest = json.loads((render_root / reference["path"]).read_text())
    actors: dict[str, dict] = {}
    for chunk in manifest["chunks"]:
        chunk_path = render_root / chunk["manifest"]
        child = json.loads(chunk_path.read_text())
        for actor in child["actors"]:
            record = actors.setdefault(actor["object_name"], {
                key: actor[key]
                for key in ("actor_index", "object_name", "vertex_count", "triangle_count")
            })
            arrays = {}
            for key in ("vertices", "triangles"):
                source = chunk_path.parent / actor[key]
                relative = source.relative_to(render_root)
                arrays[key] = str(relative)
                files.append((source, relative, True))
            record.setdefault("chunks", []).append({
                "start_frame": chunk["start_frame"],
                "end_frame": chunk["end_frame"],
                **arrays,
            })
    return {"actors": list(actors.values()), "static_mesh_names": manifest["static_mesh_names"]}


def prepare_tracking_inputs(
    scene_root: str | Path,
    render_root: str | Path,
    output_root: str | Path,
    *,
    copy_files: bool = True,
    copy_file: Callable[[Path, Path], None] | None = None,
    workers: int = 8,
    capture_actor_surfaces: bool = False,
    visibility_method: str = "depth",
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Copy legacy inputs to scratch, or hardlink an already local fresh render.

    Legacy surface capture is explicit; ordinary preparation copies only existing
    tracking arrays. A caller can supply its storage transport through copy_file.
    Validation reports and RGB images are never read.
    """
    scene_root, render_root, root = map(Path, (scene_root, render_root, output_root))
    root.mkdir(parents=True, exist_ok=False)
    scene = json.loads((scene_root / "scene_package.json").read_text())
    render = json.loads((render_root / "render_manifest.json").read_text())
    config = render["config"]
    camera_names = config["camera_names"]
    start, end = config["start_frame"], config["end_frame"]
    files: list[tuple[Path, Path, bool]] = []
    sampling_frames = range(start, end + 1)
    if visibility_method == "raycast":
        from .candidates import minute_anchor_frames
        from .types import TrackingConfig

        sampling_frames = minute_anchor_frames(
            start, end + 1, config["fps"], TrackingConfig.anchor_interval_seconds,
        )
        files.extend([
            (scene_root / scene["scene"]["path"], Path("scene.blend"), False),
            (render_root / "render_preprocess.json", Path("render_preprocess.json"), False),
        ])
    for camera in camera_names:
        for filename in ("camera.npz", "object-index-table.json"):
            relative = Path(camera) / filename
            files.append((render_root / relative, relative, False))
        for frame in sampling_frames:
            for prefix in ("depth", "object"):
                relative = Path(camera) / f"{prefix}_{frame:04d}.npy"
                files.append((render_root / relative, relative, False))
    actor_surfaces = None if capture_actor_surfaces else _actor_records(
        render_root, render.get("actor_surfaces"), files,
    )
    recipe = json.loads((scene_root / scene["actor"]["recipe"]["path"]).read_text())
    actor_records = recipe["actors"] if "actors" in recipe else [recipe]
    actor_mesh_names = [name for record in actor_records for name in record["actor"]["mesh_objects"]]
    render_only = [name for record in actor_records for name in record["actor"].get("render_only_objects", [])]

    def transfer(item: tuple[Path, Path, bool]) -> None:
        source, relative, actor_array = item
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            if copy_files:
                if copy_file is not None:
                    copy_file(source, destination)
                else:
                    with source.open("rb") as reader, destination.open("wb") as writer:
                        shutil.copyfileobj(reader, writer)
            else:
                os.link(source, destination)
        except FileNotFoundError:
            if not actor_array:
                raise
            # Keep its missing path in the manifest; evaluation drops affected
            # tracks just as it does for unavailable original actor geometry.
            _progress(progress_callback, "unavailable actor array", path=str(relative))

    _progress(progress_callback, "preparing inputs", completed_files=0, total_files=len(files))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(transfer, item) for item in files}
        completed = 0
        while pending:
            done, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            completed += len(done)
            if not done or completed % 64 < len(done) or not pending:
                _progress(progress_callback, "preparing inputs", completed_files=completed, total_files=len(files))

    window_path = None
    layout = scene["environment"]["artifacts"].get("layout")
    if layout is not None:
        from .windows import _load_openings

        geometry = _load_openings(scene_root / layout["path"])
        window_path = "window_openings.npz"
        np.savez(root / window_path, **dict(zip(
            ("corners", "edges", "bounds_min", "bounds_max"), geometry, strict=True
        )))
    document = {
        "schema_version": 1,
        "start_frame": start,
        "end_frame": end,
        "fps": config["fps"],
        "camera_names": camera_names,
        "actor_surfaces": actor_surfaces,
        "actor_mesh_names": actor_mesh_names,
        "actor_render_only_names": render_only,
        "window_path": window_path,
        "source": {"scene_root": str(scene_root), "render_root": str(render_root)},
    }
    (root / MANIFEST_NAME).write_text(json.dumps(document, indent=2) + "\n")
    if capture_actor_surfaces:
        prepare_actor_inputs(scene_root, render_root, root, progress_callback=progress_callback)
    _progress(progress_callback, "prepared inputs", completed_files=len(files), total_files=len(files))
    return root


def prepare_actor_inputs(
    scene_root: str | Path,
    render_root: str | Path,
    inputs_root: str | Path,
    *,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Add legacy actor geometry to already local tracking inputs."""
    from .actor_surface_preparation import prepare_actor_surfaces

    scene_root, render_root, root = map(Path, (scene_root, render_root, inputs_root))
    document = json.loads((root / MANIFEST_NAME).read_text())
    scene = json.loads((scene_root / "scene_package.json").read_text())
    recipe = json.loads((scene_root / scene["actor"]["recipe"]["path"]).read_text())
    actor_records = recipe["actors"] if "actors" in recipe else [recipe]
    preprocess = json.loads((render_root / "render_preprocess.json").read_text())
    document["actor_surfaces"] = prepare_actor_surfaces(
        scene_root / scene["scene"]["path"], root,
        [(index, name) for index, record in enumerate(actor_records)
         for name in record["actor"]["mesh_objects"]],
        [record["name"] for record in preprocess["static_meshes"]],
        document["start_frame"], document["end_frame"],
        progress=lambda phase, **fields: _progress(progress_callback, phase, **fields),
    )
    (root / MANIFEST_NAME).write_text(json.dumps(document, indent=2) + "\n")
    _progress(progress_callback, "prepared actor inputs", actors=len(document["actor_surfaces"]["actors"]))
    return root


def load_tracking_inputs(root: str | Path) -> TrackingInputs:
    """Resolve prepared paths without opening arrays or revisiting source files."""
    root = Path(root).expanduser().resolve()
    path = root / MANIFEST_NAME
    document = json.loads(path.read_text())
    surfaces = document["actor_surfaces"]
    package = None
    if surfaces is not None:
        actors = []
        for actor in surfaces["actors"]:
            chunks = tuple(ActorSurfaceChunk(
                start_frame=chunk["start_frame"], end_frame=chunk["end_frame"],
                vertices_world=ActorSurfaceArray(
                    root / chunk["vertices"], "",
                    (chunk["end_frame"] - chunk["start_frame"] + 1, actor["vertex_count"], 3), "float32",
                ),
                triangles=ActorSurfaceArray(
                    root / chunk["triangles"], "", (actor["triangle_count"], 3), "int32",
                ),
            ) for chunk in actor["chunks"])
            # These existing types also serve the authenticated render contract.
            # Prepared tracking inputs intentionally carry no digest fields.
            actors.append(ActorSurfaceActor(
                actor_index=actor["actor_index"], object_name=actor["object_name"],
                vertex_count=actor["vertex_count"], triangle_count=actor["triangle_count"],
                topology_sha256="", chunks=chunks,
            ))
        package = ActorSurfacePackage(path, tuple(actors), tuple(surfaces["static_mesh_names"]))
    return TrackingInputs(
        root=root,
        start_frame=document["start_frame"], end_frame=document["end_frame"], fps=document["fps"],
        camera_names=tuple(document["camera_names"]), actor_surfaces=package,
        actor_mesh_names=tuple(document["actor_mesh_names"]),
        actor_render_only_names=tuple(document["actor_render_only_names"]),
        window_path=None if document["window_path"] is None else root / document["window_path"],
        source=document["source"],
    )


def archive_tracking_inputs(
    root: str | Path,
    archive_path: str | Path,
    *,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Pack local inputs once; the caller transfers this single durable object."""
    root, archive_path = Path(root), Path(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    _progress(progress_callback, "packing tracking inputs")
    with tarfile.open(archive_path, "w", dereference=True) as archive:
        for index, path in enumerate(root.rglob("*"), start=1):
            archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
            if index % 64 == 0:
                _progress(progress_callback, "packing tracking inputs", completed_files=index)
    _progress(progress_callback, "packed tracking inputs", archive=str(archive_path))
    return archive_path
