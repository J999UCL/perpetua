"""Execution of one validated render chunk and its EXR postprocessing."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import procfunc as pf
from infinigen.core.rendering.render import render_rgbd_multiview_sequence

from .actor_surfaces import ActorSurfaceChunkWriter
from .config import RenderConfig
from .metadata import (
    CHUNK_MANIFEST_NAME,
    atomic_write_json,
    chunk_marker,
    file_sha256,
)
from .output import validate_camera_output
from .postprocess_protocol import SCHEMA_VERSION as POSTPROCESS_SCHEMA_VERSION

RenderProgressCallback = Callable[[Mapping[str, Any]], None]


def render_multiview(
    config: RenderConfig,
    cameras: tuple[pf.CameraObject, ...],
    *,
    progress_callback: RenderProgressCallback | None = None,
    completed_offset: int,
    total_units: int,
    frame_complete_callback: Callable[[int], None] | None = None,
) -> None:
    def on_frame_complete(frame: int, _outputs: Mapping[str, Any]) -> None:
        if frame_complete_callback is not None:
            frame_complete_callback(frame)
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "render",
                    "phase": "Cycles native multiview RGB-D render",
                    "completed": completed_offset + frame - config.start_frame + 1,
                    "total": total_units,
                    "frame": frame,
                }
            )

    render_rgbd_multiview_sequence(
        cameras=tuple(camera.item() for camera in cameras),
        output_root=config.output_root,
        frame_start=config.start_frame,
        frame_end=config.end_frame,
        resolution=(config.width, config.height),
        samples=config.samples,
        min_samples=config.min_samples,
        device=config.device_type,
        denoise=config.denoise_mode.name,
        displacement=config.displacement_mode.value,
        output_passes=config.output_passes,
        persistent_data=config.persistent_data,
        on_frame_complete=on_frame_complete,
    )


def _install_object_index_table(config: RenderConfig) -> None:
    if "object_index" not in config.output_passes:
        return
    source = config.output_root / "object-index-table.json"
    if not source.is_file():
        raise FileNotFoundError(source)
    for camera_name in config.camera_names:
        os.link(source, config.output_root / camera_name / source.name)


def _postprocess_request(
    config: RenderConfig,
    clip_ends: dict[str, float],
) -> Path:
    request_path = config.output_root / ".postprocess-request.json"
    atomic_write_json(
        request_path,
        {
            "schema_version": POSTPROCESS_SCHEMA_VERSION,
            "chunk_root": str(config.output_root),
            "camera_names": list(config.camera_names),
            "start_frame": config.start_frame,
            "end_frame": config.end_frame,
            "width": config.width,
            "height": config.height,
            "clip_ends": clip_ends,
            "output_passes": [
                name
                for name in config.output_passes
                if name in {"depth", "object_index"}
            ],
        },
    )
    return request_path


def run_external_postprocessing(
    config: RenderConfig,
    clip_ends: dict[str, float],
) -> None:
    request_path = _postprocess_request(config, clip_ends)
    script_path = Path(__file__).with_name("postprocess.py")
    completed = subprocess.run(
        [
            str(config.exr_reader_python),
            str(script_path),
            "--request",
            str(request_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "external EXR postprocessing failed with exit code "
            f"{completed.returncode}\nstdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    request_path.unlink()


def render_chunk(
    config: RenderConfig,
    cameras: tuple[pf.CameraObject, ...],
    clip_ends: dict[str, float],
    config_digest: str,
    *,
    progress_callback: RenderProgressCallback | None = None,
    completed_offset: int = 0,
    total_units: int | None = None,
    actor_meshes: tuple[tuple[int, str], ...] = (),
) -> None:
    total = config.frame_count if total_units is None else total_units
    if config.capture_actor_surfaces:
        import bpy

        from .geometry_settings import use_render_geometry

        use_render_geometry(bpy.data.objects[name] for _, name in actor_meshes)
    surface_writer = (
        ActorSurfaceChunkWriter(config, actor_meshes)
        if config.capture_actor_surfaces
        else None
    )
    try:
        render_multiview(
            config,
            cameras,
            progress_callback=progress_callback,
            completed_offset=completed_offset,
            total_units=total,
            frame_complete_callback=(
                None if surface_writer is None else surface_writer.capture
            ),
        )
        surface_manifest = (
            None if surface_writer is None else surface_writer.finalize()
        )
    except BaseException:
        if surface_writer is not None:
            surface_writer.abort()
        raise
    _install_object_index_table(config)
    if config.has_ground_truth:
        if progress_callback is not None:
            progress_callback({"kind": "render", "phase": "postprocessing EXR"})
        run_external_postprocessing(config, clip_ends)
    for camera_name in config.camera_names:
        if progress_callback is not None:
            progress_callback(
                {
                    "kind": "render",
                    "phase": "validating camera output",
                    "camera": camera_name,
                }
            )
        validate_camera_output(config, camera_name)
    atomic_write_json(
        config.output_root / CHUNK_MANIFEST_NAME,
        chunk_marker(
            config,
            config_digest,
            actor_surfaces_sha256=(
                None if surface_manifest is None else file_sha256(surface_manifest)
            ),
        ),
    )


__all__ = ["render_chunk", "render_multiview", "run_external_postprocessing"]
