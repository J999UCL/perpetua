# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Public tracking-stage facade and thin end-to-end orchestrator."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from perpetua.pipelines.shared.tracking.candidate_generation import (
    generate_candidates,
)
from perpetua.pipelines.shared.tracking.manifest import (
    TrackingPipelinePaths,
)
from perpetua.pipelines.shared.tracking.merge_package import (
    merge_and_package,
)
from perpetua.pipelines.shared.tracking.render_data import RenderLayout, RenderSequence
from perpetua.pipelines.shared.tracking.shard_evaluation import (
    evaluate_shard,
)
from perpetua.pipelines.shared.tracking.types import TrackingConfig

__all__ = [
    "TrackingPipelinePaths",
    "evaluate_shard",
    "generate_candidates",
    "merge_and_package",
    "run_tracking_pipeline",
]

TrackingProgressCallback = Callable[[Mapping[str, Any]], None]


def run_tracking_pipeline(
    paths: TrackingPipelinePaths,
    config: TrackingConfig,
    *,
    layout: RenderLayout | None = None,
    ignored_object_names: Sequence[str] = (),
    shard_count: int = 1,
    overwrite_work: bool = False,
    cleanup_work_arrays: bool = True,
    scene_already_open: bool = False,
    telemetry: Any = None,
    progress_callback: TrackingProgressCallback | None = None,
) -> Path:
    """Run all stages sequentially; remote jobs may call the stages separately."""

    if paths.output_root is None:
        raise ValueError("output_root is required for a complete pipeline run")
    if config.backend == "numpy" and paths.inputs_root is None:
        from perpetua.pipelines.shared.tracking.scene import (
            assert_open_scene,
            open_scene,
        )

        if scene_already_open:
            assert_open_scene(paths.scene_path)
        else:
            open_scene(paths.scene_path)
    elif scene_already_open:
        raise ValueError("scene_already_open is invalid for Warp tracking")

    def span(phase: str, **metrics: Any):
        return (
            nullcontext()
            if telemetry is None
            else telemetry.span("track", phase, **metrics)
        )

    render = RenderSequence.load(paths.render_root, config.camera_names, config.frames, layout)
    surface_sequence = None
    if paths.inputs_root is not None:
        from .actor_surfaces import ActorSurfaceSequence
        from .inputs import load_tracking_inputs
        inputs = paths.inputs if paths.inputs is not None else load_tracking_inputs(paths.inputs_root)
        surface_sequence = ActorSurfaceSequence(inputs.actor_surfaces)

    static_placement = None
    ray_scene = ray_backend = None
    if config.visibility_method == "raycast":
        from .static_placement import WarpStaticPlacement

        if progress_callback is not None:
            progress_callback({"kind": "tracking", "phase": "building sampling and visibility geometry"})
        with span("ray_scene_setup"):
            static_placement = WarpStaticPlacement.from_paths(paths, config, surface_sequence=surface_sequence)
            ray_scene = static_placement.ray_scene
            ray_backend = static_placement.ray_visibility

    with span("candidate_generation"):
        if progress_callback is not None:
            progress_callback({"kind": "tracking", "phase": "generating candidates"})
        generate_candidates(
            paths,
            config,
            layout=layout,
            ignored_object_names=ignored_object_names,
            overwrite=overwrite_work,
            scene_already_open=config.backend == "numpy" and paths.inputs_root is None,
            progress_callback=progress_callback,
            render=render, surface_sequence=surface_sequence,
            static_placement=static_placement,
        )
    if static_placement is not None:
        # Placement needs CPU triangles; visibility only needs the uploaded BVHs.
        ray_scene.static_meshes.clear()
        static_placement = None
    processed_frames = 0
    frames_per_shard, extra_frames = divmod(config.frame_count, shard_count)
    for shard_index in range(shard_count):
        shard_frames = frames_per_shard + int(shard_index < extra_frames)

        def shard_progress(payload: Mapping[str, Any]) -> None:
            if progress_callback is None:
                return
            update = dict(payload)
            if "completed" in update and "total" in update:
                update["completed"] = processed_frames + int(update["completed"])
                update["total"] = config.frame_count
            progress_callback(update)

        with span(
            "evaluate_shard",
            shard_index=shard_index,
            shard_count=shard_count,
        ):
            evaluate_shard(
                paths.work_root,
                shard_index,
                shard_count,
                scene_already_open=config.backend == "numpy" and paths.inputs_root is None,
                progress_callback=shard_progress,
                actor_surfaces=paths.actor_surfaces,
                render=render, surface_sequence=surface_sequence, telemetry=telemetry,
                ray_scene=ray_scene, ray_backend=ray_backend,
            )
        processed_frames += shard_frames
    with span("merge_and_package"):
        return merge_and_package(
            paths.work_root,
            paths.output_root,
            cleanup_work_arrays=cleanup_work_arrays,
            progress_callback=progress_callback,
            render=render,
        )
