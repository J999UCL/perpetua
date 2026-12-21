# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Evaluate descriptor positions and visibility for one tracking frame shard."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from perpetua.pipelines.shared.tracking.geometry import (
    c2w_to_w2c,
)
from perpetua.pipelines.shared.tracking.manifest import (
    SHARD_SCHEMA_VERSION,
    _load_candidate_context,
    _write_json,
)
from perpetua.pipelines.shared.tracking.render_data import (
    RenderSequence,
)
from perpetua.pipelines.shared.tracking.visibility import (
    evaluate_visibility,
    project_visibility_points,
)

TrackingProgressCallback = Callable[[Mapping[str, Any]], None]

__all__ = ["evaluate_shard"]


def _exported_projection_inputs(
    world: np.ndarray, intrinsics: np.ndarray, camera_to_world: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match the precision of the arrays published in the TAPVid package."""

    return (
        np.asarray(world, dtype=np.float32),
        np.asarray(intrinsics, dtype=np.float32),
        np.asarray(c2w_to_w2c(camera_to_world), dtype=np.float32),
    )


def _frame_shard(
    frames: tuple[int, ...], shard_index: int, shard_count: int
) -> tuple[int, ...]:
    if shard_count <= 0 or shard_index < 0 or shard_index >= shard_count:
        raise ValueError("invalid shard index/count")
    indices = np.array_split(np.arange(len(frames)), shard_count)[shard_index]
    if not len(indices):
        raise ValueError("shard_count exceeds the number of frames")
    return tuple(frames[int(index)] for index in indices)


def evaluate_shard(
    work_root: str | Path,
    shard_index: int,
    shard_count: int,
    *,
    overwrite: bool = False,
    scene_already_open: bool = False,
    progress_callback: TrackingProgressCallback | None = None,
    actor_surfaces: Any = None,
    render: RenderSequence | None = None,
    surface_sequence: Any = None,
    telemetry: Any = None,
    ray_scene: Any = None,
    ray_backend: Any = None,
) -> Path:
    """Evaluate local tracking inputs without reading or producing RGB/media."""
    timings = {}

    @contextmanager
    def timed(phase):
        started = perf_counter()
        context = nullcontext() if telemetry is None else telemetry.span("track", phase)
        with context:
            yield
        timings[phase] = timings.get(phase, 0.0) + perf_counter() - started

    if progress_callback is not None:
        progress_callback({"kind": "tracking", "phase": "loading shard inputs"})
    with timed("evaluation_setup"):
        root, table, metadata, config, layout = _load_candidate_context(work_root)
        frames = _frame_shard(config.frames, shard_index, shard_count)
        output = root / "shards" / f"{shard_index:04d}"
        if output.exists():
            if not overwrite:
                raise FileExistsError(output)
            shutil.rmtree(output)
        output.mkdir(parents=True)
        if render is None:
            render = RenderSequence.load(
                metadata["paths"]["render_root"], config.camera_names, config.frames, layout
            )
        inputs_root = metadata["paths"].get("inputs_root")
        if inputs_root is not None:
            from .actor_surfaces import ActorSurfaceSequence
            from .inputs import load_tracking_inputs

            if surface_sequence is None:
                package = load_tracking_inputs(inputs_root)
                surface_sequence = ActorSurfaceSequence(package.actor_surfaces)
            evaluate_descriptors = surface_sequence.evaluate
            surface_sequence.prepare(table)
        elif config.backend == "numpy":
            from .scene import assert_open_scene, evaluate_descriptors, open_scene

            scene_path = Path(metadata["paths"]["scene"])
            if scene_already_open:
                assert_open_scene(scene_path)
            else:
                open_scene(scene_path)
        else:
            raise ValueError("Warp tracking requires prepared tracking inputs")

        windows = ray_backend.windows if ray_backend is not None else None
        window_path = metadata["paths"].get("window_openings")
        if windows is None and window_path is not None:
            from .windows import WarpWindowOcclusion, WindowOcclusion

            windows = (
                WarpWindowOcclusion(window_path, device=config.device)
                if config.backend == "warp" else WindowOcclusion(window_path)
            )
        window_rejections = 0
        invalid_tracks = np.zeros(len(table), dtype=bool)
        tracks = np.lib.format.open_memmap(
            output / "tracks_xyz.npy", mode="w+", dtype=np.float32,
            shape=(len(frames), len(table), 3),
        )
        visibilities = [
            np.lib.format.open_memmap(
                output / f"visibility_{view_index}.npy", mode="w+", dtype=bool,
                shape=(len(frames), len(table)),
            ) for view_index in range(len(render.views))
        ]
        if config.visibility_method == "raycast":
            from .ray_scene import RayScene
            from .ray_visibility import WarpRayVisibility

            # Materialize positions once for the framewise ray pass.
            for index, frame in enumerate(frames):
                with timed("actor_positions"):
                    world, names = evaluate_descriptors(table, frame)
                    tracks[index] = world
                    invalid_tracks |= names != table.object_names
                    invalid_tracks |= ~np.isfinite(tracks[index]).all(axis=1)
                if progress_callback is not None and (index % 20 == 0 or index == len(frames) - 1):
                    progress_callback({"kind": "tracking", "phase": "evaluating point positions",
                                       "completed": index + 1, "total": len(frames)})
            intrinsics = np.asarray([
                [view.intrinsics[0, 0], view.intrinsics[1, 1],
                 view.intrinsics[0, 2], view.intrinsics[1, 2]]
                for view in render.views
            ], dtype=np.float32)
            world_to_camera = np.stack([
                np.stack([c2w_to_w2c(view.camera_to_world[index]) for view in render.views])
                for index in range(config.frame_count)
            ])
            if ray_backend is None:
                origins = np.stack([view.camera_to_world[:, :3, 3] for view in render.views])
                lower, upper = origins.min(axis=(0, 1)), origins.max(axis=(0, 1))
                for world in tracks:
                    valid_world = world[~invalid_tracks]
                    if len(valid_world):
                        lower = np.minimum(lower, valid_world.min(axis=0))
                        upper = np.maximum(upper, valid_world.max(axis=0))
                if progress_callback is not None:
                    progress_callback({"kind": "tracking", "phase": "building ray scene"})
                with timed("ray_scene_setup"):
                    preprocess = json.loads((Path(metadata["paths"]["render_root"]) / "render_preprocess.json").read_text())
                    ray_scene = RayScene(metadata["paths"]["scene"], preprocess, frames[0], lower - 1e-4, upper + 1e-4,
                                         surface_sequence=surface_sequence)
                    ray_backend = WarpRayVisibility(
                        ray_scene.static_meshes, ray_scene.dynamic_vertices, ray_scene.dynamic_triangles,
                        device=config.device, windows=windows,
                    )
                    # BVHs own their uploaded copies; retain only dynamic vertex staging.
                    ray_scene.static_meshes.clear()

        object_ids = []
        for view in (() if ray_backend is not None else render.views):
            name_to_id = dict(zip(view.object_names, range(len(view.object_names))))
            object_ids.append(np.asarray(
                [name_to_id.get(str(name), 0) for name in table.object_names], dtype=np.uint32
            ))
        backend = None
        batch_frames = 1
        if config.backend == "warp" and ray_backend is None:
            from .warp_visibility import WarpTrackingVisibility

            intrinsics = np.stack([view.intrinsics for view in render.views])
            world_to_camera = np.stack([
                np.stack([c2w_to_w2c(view.camera_to_world[index]) for view in render.views])
                for index in range(config.frame_count)
            ])
            origins = np.stack([view.camera_to_world[:, :3, 3] for view in render.views], axis=1)
            height, width = render.views[0].image_hw
            frame_bytes = 8 * len(render.views) * height * width
            batch_frames = min(config.visibility_batch_frames, max(1, (256 * 1024**2) // frame_bytes), len(frames))
            backend = WarpTrackingVisibility(
                intrinsics, world_to_camera, np.stack(object_ids), (height, width),
                camera_origins=origins, windows=windows, batch_capacity=batch_frames,
                device=config.device,
            )
            world_buffer = backend.host_positions
        else:
            world_buffer = np.empty((1, len(table), 3), dtype=np.float32)

    try:
        for batch_start in range(0, len(frames), batch_frames):
            batch_stop = min(batch_start + batch_frames, len(frames))
            count = batch_stop - batch_start
            for offset, shard_frame_index in enumerate(range(batch_start, batch_stop)):
                frame = frames[shard_frame_index]
                if ray_backend is not None:
                    world_buffer[offset] = tracks[shard_frame_index]
                    continue
                if surface_sequence is not None:
                    with timed("actor_input_read"):
                        loaded = surface_sequence.load_frame(table, frame)
                    with timed("actor_positions"):
                        world, expected_names = surface_sequence.evaluate(table, frame, loaded=loaded)
                else:
                    with timed("actor_positions"):
                        world, expected_names = evaluate_descriptors(table, frame)
                with timed("annotation_write"):
                    invalid_tracks |= expected_names != table.object_names
                    invalid_tracks |= ~np.isfinite(world).all(axis=1)
                    world_buffer[offset] = world
                    invalid_tracks |= ~np.isfinite(world_buffer[offset]).all(axis=1)
                    tracks[shard_frame_index] = world_buffer[offset]

            if ray_backend is not None:
                frame = frames[batch_start]
                with timed("animated_geometry"):
                    dynamic_vertices = ray_scene.update(frame)
                with timed("ray_visibility"):
                    visible = ray_backend.evaluate(
                        world_buffer[0], world_to_camera[frame - config.start_frame], intrinsics,
                        render.views[0].image_hw, dynamic_vertices,
                        dynamic_triangles=ray_scene.dynamic_triangles,
                    )
                for name, seconds in ray_backend.last_timings.items():
                    timings[name] = timings.get(name, 0.0) + seconds
                window_rejections += ray_backend.last_window_rejections
                for view_index in range(len(render.views)):
                    visibilities[view_index][batch_start] = visible[view_index] & ~invalid_tracks
            elif backend is None:
                frame = frames[batch_start]
                exported_world = world_buffer[0]
                full_frame_index = frame - config.start_frame
                for view_index, view in enumerate(render.views):
                    with timed("render_input_read"):
                        depth = np.array(view.load_depth(frame), copy=True)
                        objects = np.array(view.load_object_ids(frame), copy=True)
                    with timed("cpu_visibility"):
                        world, intrinsics, w2c = _exported_projection_inputs(
                            np.where(np.isfinite(exported_world).all(axis=1)[:, None], exported_world, 0),
                            view.intrinsics, view.camera_to_world[full_frame_index],
                        )
                        pixels_xy, predicted_depth = project_visibility_points(world, intrinsics, w2c)
                        visible, valid = evaluate_visibility(
                            pixels_xy, predicted_depth, object_ids[view_index], depth, objects,
                            depth_absolute_tolerance=config.visibility_depth_abs_m,
                            depth_relative_tolerance=config.visibility_depth_relative,
                        )
                        invalid_tracks |= ~valid
                        if windows is not None:
                            active = np.flatnonzero(visible)
                            blocked = windows.blocked(
                                exported_world[active], view.camera_to_world[full_frame_index, :3, 3]
                            )
                            window_rejections += int(np.count_nonzero(blocked))
                            visible[active[blocked]] = False
                    with timed("annotation_write"):
                        visibilities[view_index][batch_start] = visible
            else:
                with timed("render_input_read"):
                    for offset, frame in enumerate(frames[batch_start:batch_stop]):
                        for view_index, view in enumerate(render.views):
                            # Assignment faults mmap pages into reusable pinned host memory here.
                            backend.host_depth[offset, view_index] = view.load_depth(frame)
                            backend.host_objects[offset, view_index] = view.load_object_ids(frame)
                with timed("gpu_batch"):
                    visibility_batch, valid_batch = backend.evaluate(
                        world_buffer[:count], backend.host_depth[:count], backend.host_objects[:count],
                        frame_offset=frames[batch_start] - config.start_frame,
                        depth_absolute_tolerance=config.visibility_depth_abs_m,
                        depth_relative_tolerance=config.visibility_depth_relative,
                    )
                for name, seconds in backend.last_timings.items():
                    timings[name] = timings.get(name, 0.0) + seconds
                if telemetry is not None:
                    telemetry.event("track", "gpu_batch_timings", **backend.last_timings)
                window_rejections += backend.window_rejections
                with timed("annotation_write"):
                    invalid_tracks |= np.any(~valid_batch, axis=(0, 1))
                    for view_index in range(len(render.views)):
                        visibilities[view_index][batch_start:batch_stop] = visibility_batch[:, view_index]

            if progress_callback is not None:
                progress_callback({
                    "kind": "tracking", "phase": "evaluating tracking frames",
                    "completed": batch_stop, "total": len(frames), "frame": frames[batch_stop - 1],
                    "shard": shard_index, "invalid_tracks": int(invalid_tracks.sum()),
                    "window_rejections": window_rejections, "timings_seconds": dict(timings),
                })
        with timed("annotation_write"):
            tracks.flush()
            for visibility in visibilities:
                visibility.flush()
    finally:
        if backend is not None:
            backend.close()
        del tracks
        visibilities.clear()

    np.save(output / "invalid_tracks.npy", invalid_tracks, allow_pickle=False)
    manifest = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "shard_index": shard_index, "shard_count": shard_count, "frames": list(frames),
        "candidate_id": metadata["candidate_id"],
        "point_count": len(table), "view_count": len(render.views),
        "window_rejections": window_rejections, "invalid_tracks": int(invalid_tracks.sum()),
        "visibility_method": metadata.get("visibility_method"),
        "timings_seconds": timings, "batch_frames": batch_frames,
    }
    if ray_scene is not None:
        manifest["ray_geometry"] = {
            "endpoint_margin_m": ray_backend.endpoint_margin_m,
            "static_objects": ray_backend.static_object_count,
            "static_triangles": ray_backend.static_triangle_count,
            "culled_static_objects": ray_scene.culled_static_objects,
            "dynamic_triangles": len(ray_scene.dynamic_triangles),
            "cached_actor_meshes": ray_scene.actor_names,
            "live_animated_meshes": [obj.name for obj in ray_scene.live_objects],
            "reclassified_static_objects": ray_scene.reclassified_static_objects,
            "omitted_hair_objects": ray_scene.omitted_hair_objects,
        }
    if progress_callback is not None:
        progress_callback({"kind": "tracking", "phase": "writing shard output"})
    _write_json(output / "manifest.json", manifest)
    return output
