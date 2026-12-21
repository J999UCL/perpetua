"""Orchestration for resumable saved-scene rendering."""

from __future__ import annotations

import logging
import math
import shutil
from collections.abc import Callable, Mapping
from typing import Any

from .actor_surfaces import (
    assemble_actor_surface_manifest,
    load_chunk_surface_manifest,
)
from .blender_scene import (
    configure_scene,
    get_camera,
    open_scene,
)
from .config import RenderConfig, RenderResult
from .metadata import (
    CHUNK_MANIFEST_NAME,
    chunk_config,
    chunk_marker,
    chunk_name,
    config_record,
    file_sha256,
    prepare_manifest,
    read_json,
    record_digest,
    update_manifest,
)
from .metadata import (
    SCHEMA_VERSION as RENDER_SCHEMA_VERSION,
)
from .output import assemble_camera, validate_camera_output
from .preprocess import preprocess_scene
from .video import VideoProgressCallback
from .worker import render_chunk

logger = logging.getLogger(__name__)
RenderProgressCallback = Callable[[Mapping[str, Any]], None]


def _validate_completed_chunk(
    config: RenderConfig,
    config_digest: str,
) -> None:
    marker_path = config.output_root / CHUNK_MANIFEST_NAME
    marker = read_json(marker_path)
    surface_manifest = None
    if config.capture_actor_surfaces:
        load_chunk_surface_manifest(config)
        surface_manifest = config.output_root / "actor_surfaces" / "manifest.json"
    expected = chunk_marker(
        config,
        config_digest,
        actor_surfaces_sha256=(
            None if surface_manifest is None else file_sha256(surface_manifest)
        ),
    )
    if marker != expected:
        raise ValueError(
            f"completed chunk metadata mismatch at {marker_path}; "
            f"expected {expected}, got {marker}"
        )
    for camera_name in config.camera_names:
        validate_camera_output(config, camera_name)


def _validate_completed_chunk_marker(
    config: RenderConfig,
    config_digest: str,
) -> None:
    marker_path = config.output_root / CHUNK_MANIFEST_NAME
    marker = read_json(marker_path)
    expected = {
        "schema_version": RENDER_SCHEMA_VERSION,
        "status": "complete",
        "config_digest": config_digest,
        "start_frame": config.start_frame,
        "end_frame": config.end_frame,
        "camera_names": list(config.camera_names),
    }
    if not isinstance(marker, dict) or any(
        marker.get(key) != value for key, value in expected.items()
    ):
        raise ValueError(f"completed chunk metadata mismatch at {marker_path}")


def render_saved_scene(
    config: RenderConfig,
    *,
    video_progress_callback: VideoProgressCallback | None = None,
    progress_callback: RenderProgressCallback | None = None,
) -> RenderResult:
    """Render a saved scene into validated resumable chunks and a flat layout."""

    request = config_record(config, include_provenance=not config.resume)
    manifest = prepare_manifest(config, request)
    stored_config = manifest["config"]
    if not isinstance(stored_config, dict):
        raise ValueError("render manifest config must be an object")
    config_digest = record_digest(stored_config)
    if manifest["status"] == "complete":
        for start_frame, end_frame in config.chunks:
            _validate_completed_chunk_marker(
                chunk_config(config, start_frame, end_frame),
                config_digest,
            )
        for camera_name in config.camera_names:
            if not (config.output_root / camera_name).is_dir():
                raise FileNotFoundError(config.output_root / camera_name)
        if config.capture_actor_surfaces:
            actor_surfaces = manifest.get("actor_surfaces")
            if not isinstance(actor_surfaces, dict):
                raise ValueError("completed render is missing actor surfaces metadata")
            relative_path = actor_surfaces.get("path")
            if not isinstance(relative_path, str) or not (
                config.output_root / relative_path
            ).is_file():
                raise FileNotFoundError(config.output_root / str(relative_path))
        return RenderResult(
            output_root=config.output_root,
            camera_names=config.camera_names,
            frame_count=config.frame_count,
        )
    if progress_callback is not None:
        progress_callback({"kind": "render", "phase": "loading scene"})
    open_scene(config.scene_path)
    configure_scene(config)
    preprocessor = preprocess_scene(config)
    cameras = tuple(get_camera(name) for name in config.camera_names)
    clip_ends = {
        camera.item().name: float(camera.item().data.clip_end) for camera in cameras
    }
    if any(not math.isfinite(value) or value <= 0.0 for value in clip_ends.values()):
        raise ValueError("camera clip_end values must be finite and positive")

    completed = set(manifest.get("completed_chunks", []))
    rendered_units = 0
    total_units = config.frame_count
    with preprocessor.global_culling():
        for start_frame, end_frame in config.chunks:
            name = chunk_name(start_frame, end_frame)
            chunk = chunk_config(config, start_frame, end_frame)
            marker_path = chunk.output_root / CHUNK_MANIFEST_NAME
            if marker_path.exists():
                _validate_completed_chunk(chunk, config_digest)
                if name not in completed:
                    completed.add(name)
                    manifest["completed_chunks"] = sorted(completed)
                    update_manifest(config, manifest)
                logger.info("Validated and skipped completed chunk %s", name)
            else:
                if name in completed:
                    raise ValueError(
                        f"manifest marks chunk {name} complete but {marker_path} is missing"
                    )
                if chunk.output_root.exists():
                    logger.info("Removing incomplete chunk %s before rerender", name)
                    shutil.rmtree(chunk.output_root)
                chunk.output_root.mkdir(parents=True)
                logger.info(
                    "Rendering chunk %d..%d for %s at %dx%d",
                    chunk.start_frame,
                    chunk.end_frame,
                    ", ".join(chunk.camera_names),
                    chunk.width,
                    chunk.height,
                )
                render_chunk(
                    chunk,
                    cameras,
                    clip_ends,
                    config_digest,
                    progress_callback=progress_callback,
                    completed_offset=rendered_units,
                    total_units=total_units,
                    actor_meshes=preprocessor.actor_meshes,
                )
                completed.add(name)
                manifest["completed_chunks"] = sorted(completed)
                update_manifest(config, manifest)
            rendered_units += chunk.frame_count

    finalized = set(manifest.get("finalized_cameras", []))
    for camera_index, camera_name in enumerate(config.camera_names):
        destination = config.output_root / camera_name
        if camera_name in finalized and not destination.is_dir():
            raise ValueError(
                f"manifest marks {camera_name} finalized but {destination} is missing"
            )
        assemble_camera(config, camera_name, video_progress_callback)
        finalized.add(camera_name)
        manifest["finalized_cameras"] = sorted(finalized)
        update_manifest(config, manifest)
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "render",
                    "phase": "assembling cameras",
                    "completed": camera_index + 1,
                    "total": len(config.camera_names),
                }
            )
    if config.capture_actor_surfaces:
        surface_manifest = assemble_actor_surface_manifest(
            config, static_mesh_names=preprocessor.static_mesh_names
        )
        manifest["actor_surfaces"] = {
            "path": str(surface_manifest.relative_to(config.output_root)),
            "sha256": file_sha256(surface_manifest),
        }
    manifest["status"] = "complete"
    update_manifest(config, manifest)
    configure_scene(config)

    return RenderResult(
        output_root=config.output_root,
        camera_names=config.camera_names,
        frame_count=config.frame_count,
    )


__all__ = [
    "RenderConfig",
    "RenderProgressCallback",
    "RenderResult",
    "render_saved_scene",
]
