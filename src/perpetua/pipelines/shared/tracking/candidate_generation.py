# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Generate source-consistent environment and actor tracking candidates."""

from __future__ import annotations

import math
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from perpetua.pipelines.shared.tracking.candidates import (
    metric_deduplication_indices,
    minute_anchor_frames,
    stable_valid_pixel_mask,
    stratified_sample_pixels,
)
from perpetua.pipelines.shared.tracking.geometry import (
    c2w_to_w2c,
    unproject_pixels,
)
from perpetua.pipelines.shared.tracking.manifest import (
    CANDIDATE_SCHEMA_VERSION,
    TrackingPipelinePaths,
    _config_document,
    _layout_document,
    _write_json,
)
from perpetua.pipelines.shared.tracking.render_data import (
    RenderLayout,
    RenderSequence,
)
from perpetua.pipelines.shared.tracking.types import (
    DescriptorKind,
    DescriptorTable,
    PointCategory,
    TrackingConfig,
)
from perpetua.pipelines.shared.tracking.visibility import (
    depth_consistent_visibility,
    project_visibility_points,
)

TrackingProgressCallback = Callable[[Mapping[str, Any]], None]

__all__ = ["generate_candidates"]


def _derived_seed(seed: int, *components: int) -> int:
    sequence = np.random.SeedSequence([seed, *components])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _split_quota(total: int, buckets: int) -> tuple[int, ...]:
    if total < 0 or buckets <= 0:
        raise ValueError("quota and bucket count must be valid")
    quotient, remainder = divmod(total, buckets)
    return tuple(quotient + (index < remainder) for index in range(buckets))


def _concatenate_tables(tables: Sequence[DescriptorTable]) -> DescriptorTable:
    tables = tuple(table for table in tables if len(table))
    if not tables:
        return DescriptorTable(
            kinds=np.empty(0, dtype=np.uint8),
            categories=np.empty(0, dtype=np.uint8),
            object_names=np.empty(0, dtype=np.str_),
            positions=np.empty((0, 3), dtype=np.float64),
            face_indices=np.empty(0, dtype=np.int64),
            triangle_vertices=np.empty((0, 3), dtype=np.int64),
            barycentric=np.empty((0, 3), dtype=np.float64),
            source_views=np.empty(0, dtype=np.int32),
            source_frames=np.empty(0, dtype=np.int32),
            source_pixels_xy=np.empty((0, 2), dtype=np.float64),
        )
    return DescriptorTable(
        **{
            name: np.concatenate([getattr(table, name) for table in tables], axis=0)
            for name in DescriptorTable.__dataclass_fields__
        }
    )


def _world_descriptors(
    points: np.ndarray,
    names: Sequence[str],
    source_view: int,
    source_frame: int,
    pixels_xy: np.ndarray,
    static_mesh_names: frozenset[str],
) -> DescriptorTable:
    supported = np.asarray([name in static_mesh_names for name in names], dtype=bool)
    points = points[supported]
    pixels_xy = pixels_xy[supported]
    names = np.asarray(names)[supported]
    count = len(points)
    return DescriptorTable(
        kinds=np.full(count, DescriptorKind.WORLD, dtype=np.uint8),
        categories=np.full(count, PointCategory.SCENE, dtype=np.uint8),
        object_names=np.asarray(names, dtype=np.str_),
        positions=np.asarray(points, dtype=np.float64),
        face_indices=np.full(count, -1, dtype=np.int64),
        triangle_vertices=np.full((count, 3), -1, dtype=np.int64),
        barycentric=np.zeros((count, 3), dtype=np.float64),
        source_views=np.full(count, source_view, dtype=np.int32),
        source_frames=np.full(count, source_frame, dtype=np.int32),
        source_pixels_xy=np.asarray(pixels_xy, dtype=np.float64),
    )


def _descriptor_deduplication_indices(
    table: DescriptorTable,
    canonical_world: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Deduplicate material points within each attachment owner and kind."""

    groups: dict[tuple[int, str, int], list[int]] = {}
    for index, (kind, object_name, face_index) in enumerate(
        zip(table.kinds, table.object_names, table.face_indices, strict=True)
    ):
        # Static attachments retain triangle provenance but still deduplicate
        # spatially across adjacent triangles of the same object.
        key = (int(kind), str(object_name), -1 if kind == DescriptorKind.WORLD else int(face_index))
        groups.setdefault(key, []).append(index)

    retained: list[int] = []
    for indices in groups.values():
        group = np.asarray(indices, dtype=np.int64)
        local = metric_deduplication_indices(canonical_world[group], radius)
        retained.extend(group[local].tolist())
    return np.asarray(sorted(retained), dtype=np.int64)


def _source_consistent_descriptors(
    table: DescriptorTable,
    world: np.ndarray,
    view,
    frame: int,
    config: TrackingConfig,
    windows: Any = None,
    depth: np.ndarray | None = None,
    object_ids: np.ndarray | None = None,
) -> DescriptorTable:
    """Keep attachments that reproduce the exact rendered source observation."""

    if not len(table):
        return table
    finite = np.isfinite(world).all(axis=1)
    table, world = table.take(np.flatnonzero(finite)), world[finite]
    if not len(table):
        return table
    frame_index = view.frame_index(frame)
    pixels_xy, predicted_depth = project_visibility_points(
        world,
        view.intrinsics,
        c2w_to_w2c(view.camera_to_world[frame_index]),
    )
    if config.visibility_method == "raycast":
        # Geometry establishes visibility during frame evaluation. Neighboring
        # rendered depths must not reject a point placed on its actual surface.
        visible = np.isfinite(pixels_xy).all(axis=1) & (predicted_depth > 0)
    else:
        name_to_id = dict(zip(view.object_names, range(len(view.object_names))))
        point_object_ids = np.asarray([name_to_id.get(str(name), 0) for name in table.object_names])
        visible = depth_consistent_visibility(
            pixels_xy,
            predicted_depth,
            point_object_ids,
            view.load_depth(frame) if depth is None else depth,
            view.load_object_ids(frame) if object_ids is None else object_ids,
            depth_absolute_tolerance=config.visibility_depth_abs_m,
            depth_relative_tolerance=config.visibility_depth_relative,
        )
    source_error = np.max(np.abs(pixels_xy - table.source_pixels_xy), axis=1)
    if windows is not None:
        visible &= ~windows.blocked(world, view.camera_to_world[frame_index, :3, 3])
    return table.take(visible & (source_error <= config.source_projection_tolerance_px))


def generate_candidates(
    paths: TrackingPipelinePaths,
    config: TrackingConfig,
    *,
    layout: RenderLayout | None = None,
    ignored_object_names: Sequence[str] = (),
    overwrite: bool = False,
    scene_already_open: bool = False,
    progress_callback: TrackingProgressCallback | None = None,
    render: RenderSequence | None = None,
    surface_sequence: Any = None,
    static_placement: Any = None,
) -> Path:
    """Discover global environment candidates and direct actor surface samples."""

    prepared = paths.inputs
    if prepared is None and paths.inputs_root is not None:
        from .inputs import load_tracking_inputs
        prepared = load_tracking_inputs(paths.inputs_root)
    native_scene = prepared is None
    if native_scene:
        if config.backend != "numpy":
            raise ValueError("Warp tracking requires prepared inputs")
        from .scene import (
            assert_open_scene,
            attach_rendered_points,
            evaluate_descriptors,
            load_actor_mesh_names,
            load_actor_render_only_object_names,
            open_scene,
            sample_actor_descriptors,
        )
    else:
        from .actor_surfaces import ActorSurfaceSequence
        surfaces = surface_sequence if surface_sequence is not None else ActorSurfaceSequence(prepared.actor_surfaces)
        actor_names = prepared.actor_mesh_names
        render_only_names = prepared.actor_render_only_names
        attach_rendered_points = None
        evaluate_descriptors = surfaces.evaluate
        sample_actor_descriptors = lambda _names, frame, count, seed: surfaces.sample(frame, count, seed)

    if paths.candidates_path.exists() and not overwrite:
        raise FileExistsError(paths.candidates_path)
    if overwrite and paths.work_root.exists():
        shutil.rmtree(paths.work_root)
    paths.work_root.mkdir(parents=True, exist_ok=True)
    resolved_layout = RenderLayout() if layout is None else layout
    if progress_callback is not None:
        progress_callback({"kind": "tracking", "phase": "loading render inputs"})
    if render is None:
        render = RenderSequence.load(paths.render_root, config.camera_names, config.frames, resolved_layout)
    if progress_callback is not None:
        progress_callback({"kind": "tracking", "phase": "opening source scene"})
    if native_scene:
        if scene_already_open:
            assert_open_scene(paths.scene_path)
        else:
            open_scene(paths.scene_path)
        actor_names = load_actor_mesh_names(paths.actor_recipe_path)
        render_only_names = load_actor_render_only_object_names(paths.actor_recipe_path)
    elif scene_already_open:
        raise ValueError("scene_already_open is invalid for Warp tracking")
    ignored = frozenset(ignored_object_names)
    windows = static_placement.ray_visibility.windows if static_placement is not None else None
    if windows is None and paths.scene_layout_path is not None:
        from .windows import WarpWindowOcclusion, WindowOcclusion

        windows = (
            WarpWindowOcclusion(paths.scene_layout_path, device=config.device)
            if config.backend == "warp"
            else WindowOcclusion(paths.scene_layout_path)
        )
    if config.visibility_method == "raycast" and static_placement is None:
        from .static_placement import WarpStaticPlacement

        static_placement = WarpStaticPlacement.from_paths(
            paths, config, windows, surface_sequence=None if native_scene else surfaces,
        )
    anchors = minute_anchor_frames(
        config.start_frame,
        config.end_frame + 1,
        config.fps,
        config.anchor_interval_seconds,
    )
    if not len(anchors):
        raise RuntimeError("candidate schedule contains no anchor frames")

    environment_tables: list[DescriptorTable] = []
    per_view_counts: list[int] = []
    per_anchor_counts: dict[str, dict[str, int]] = {}
    quota = config.scene_points_per_view
    total_samples = len(render.views) * len(anchors)
    for view_index, view in enumerate(render.views):
        requested_by_anchor = _split_quota(quota, len(anchors))
        view_counts: dict[str, int] = {}
        for anchor_index, (frame_value, base_request) in enumerate(
            zip(anchors, requested_by_anchor, strict=True)
        ):
            frame = int(frame_value)
            depth = view.load_depth(frame)
            object_ids = view.load_object_ids(frame)
            valid = stable_valid_pixel_mask(
                depth,
                object_ids,
                border=config.stable_border_pixels,
            )
            excluded_ids = [
                object_id
                for object_id, name in enumerate(view.object_names)
                if name in ignored or name in actor_names or name in render_only_names
            ]
            if excluded_ids:
                valid &= ~np.isin(object_ids, excluded_ids)
            available = valid.copy()
            accepted_tables: list[DescriptorTable] = []
            accepted = 0
            attempt = 0
            while accepted < base_request and np.any(available):
                needed = base_request - accepted
                batch_size = min(int(np.count_nonzero(available)), max(64, 2 * needed))
                pixels_rc = stratified_sample_pixels(
                    available,
                    batch_size,
                    seed=_derived_seed(config.seed, view_index, anchor_index, attempt),
                )
                available[pixels_rc[:, 0], pixels_rc[:, 1]] = False
                pixels_xy = pixels_rc[:, ::-1].astype(np.float64)
                frame_index = view.frame_index(frame)
                names = tuple(
                    view.object_names[int(value)]
                    for value in object_ids[pixels_rc[:, 0], pixels_rc[:, 1]]
                )
                if config.visibility_method == "raycast":
                    attached = static_placement.sample(
                        pixels_xy, names, view.camera_to_world[frame_index],
                        view.intrinsics, view_index, frame, view.image_hw,
                    )
                else:
                    source_depth = np.asarray(depth[pixels_rc[:, 0], pixels_rc[:, 1]])
                    source_world = unproject_pixels(
                        pixels_xy, source_depth, view.intrinsics,
                        view.camera_to_world[frame_index],
                    )
                    attached = (
                        attach_rendered_points(
                            source_world,
                            names,
                            view_index,
                            frame,
                            pixels_xy,
                            actor_names,
                            reference_frame=config.start_frame,
                        )
                        if native_scene
                        else _world_descriptors(
                            source_world,
                            names,
                            view_index,
                            frame,
                            pixels_xy,
                            surfaces.static_mesh_names,
                        )
                    )
                if len(attached):
                    attached_world, _ = evaluate_descriptors(attached, frame)
                    attached = _source_consistent_descriptors(
                        attached, attached_world, view, frame, config, windows=windows, depth=depth, object_ids=object_ids
                    )
                    attached = attached.take(np.arange(min(needed, len(attached))))
                    if len(attached):
                        accepted_tables.append(attached)
                        accepted += len(attached)
                attempt += 1
            environment_tables.extend(accepted_tables)
            view_counts[str(frame)] = accepted
            if progress_callback is not None:
                progress_callback(
                    {
                        "kind": "tracking",
                        "phase": "sampling source anchors",
                        "completed": view_index * len(anchors) + anchor_index + 1,
                        "total": total_samples,
                        "camera": view.name,
                        "frame": frame,
                        "valid_candidates": accepted,
                    }
                )
        per_view_counts.append(sum(view_counts.values()))
        per_anchor_counts[view.name] = view_counts

    if progress_callback is not None:
        progress_callback({"kind": "tracking", "phase": "deduplicating candidates"})
    environment = _concatenate_tables(environment_tables)
    if len(environment):
        canonical_world, _ = evaluate_descriptors(environment, config.start_frame)
        keep_environment = _descriptor_deduplication_indices(
            environment, canonical_world, config.deduplication_radius_m
        )
        environment = environment.take(keep_environment)
    environment_count = len(environment)
    maximum_actor = config.maximum_point_count - environment_count
    actor_target = min(
        maximum_actor,
        int(
            round(
                environment_count * config.actor_fraction / (1 - config.actor_fraction)
            )
        ),
    )
    actor_sample_count = int(math.ceil(actor_target * config.actor_oversample_factor))
    if progress_callback is not None:
        progress_callback({"kind": "tracking", "phase": "sampling actor anchors"})
    actor = (
        sample_actor_descriptors(
            actor_names,
            config.start_frame,
            actor_sample_count,
            _derived_seed(config.seed, 0xA7C0),
        )
        if actor_sample_count
        else _concatenate_tables(())
    )
    descriptors = _concatenate_tables((environment, actor))
    metadata = {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "candidate_id": str(uuid.uuid4()),
        "config": _config_document(config),
        "visibility_method": ("mesh-ray-v1" if config.visibility_method == "raycast"
                              else "four-neighbor-matched-depth-v1"),
        "static_placement_method": ("mesh-ray-v1" if config.visibility_method == "raycast"
                                    else "rendered-depth-v1"),
        "layout": _layout_document(resolved_layout),
        "source": {} if prepared is None else prepared.source,
        "paths": {
            "scene": None if paths.scene_path is None else str(paths.scene_path),
            "actor_recipe": None if paths.actor_recipe_path is None else str(paths.actor_recipe_path),
            "render_root": str(paths.render_root),
            "inputs_root": None if paths.inputs_root is None else str(paths.inputs_root),
            "window_openings": None if paths.scene_layout_path is None else str(paths.scene_layout_path),
        },
        "actor_mesh_names": list(actor_names),
        "actor_render_only_names": list(render_only_names),
        "ignored_object_names": sorted(ignored),
        "anchors": anchors.tolist(),
        "environment_raw_counts_per_view": per_view_counts,
        "environment_counts_per_anchor": per_anchor_counts,
        "environment_deduplicated_count": environment_count,
        "actor_target_count": actor_target,
        "actor_oversampled_count": len(actor),
    }
    if progress_callback is not None:
        progress_callback({"kind": "tracking", "phase": "writing candidates"})
    descriptors.save(paths.candidates_path, metadata)
    _write_json(paths.audit_root / "candidate_generation.json", metadata)
    return paths.candidates_path
