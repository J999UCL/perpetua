# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Blender assembly for generated Kimodo actors."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import queue
import shutil
import sys
import threading
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from perpetua.pipelines.indoor.adam_contract import (
    AdamActorRoute,
    AdamActorRoutes,
)
from perpetua.pipelines.indoor.config import RouteConfig
from perpetua.pipelines.indoor.layout_contract import load_scene_layout
from perpetua.pipelines.indoor.seeds import derive_seed
from perpetua.pipelines.shared.appearance import (
    BEDLAM_MATERIAL_NAME,
    OutfitLayer,
    apply_bedlam_appearance,
    bedlam_eye_texture_path,
    load_bedlam_wardrobe_catalog,
    select_bedlam_appearance,
    validate_bedlam_texture_paths,
)
from perpetua.pipelines.shared.kimodo.envelope import (
    AUDITED_SMPLX_ENVELOPE,
)
from perpetua.pipelines.shared.kimodo.model import (
    MODEL_ID,
    UPSTREAM_COMMIT,
)
from perpetua.pipelines.shared.kimodo.smplx import (
    SMPLXAssemblyConfig,
    SMPLXImportedActor,
    assemble_smplx_animation,
    file_sha256,
    import_smplx_animation_clip,
)
from perpetua.pipelines.shared.kimodo.validation import (
    load_smplx_collision_proxy_definition,
)

from .appearance import (
    ActorAppearanceAssignment,
    HairMaterialPreset,
    allocate_bedlam_actor_appearances,
    attach_bedlam_groom,
)
from .config import ActorPipelineConfig
from .prompt_bank import prompt_for
from .runtime_io import (
    GenerationBlock,
    GenerationSegment,
    RuntimeCandidate,
    _json_dump,
    _submit_batch_runtime,
    _wait_batch_runtime_result,
    block_candidate_seed,
    concatenate_amass_npz,
    concatenate_runtime_motion_npz,
    generation_motion_blocks,
    read_runtime_manifest,
    replace_amass_npz,
    replace_runtime_motion_npz,
    slice_amass_range_npz,
    slice_runtime_motion_range_npz,
    write_block_generation_request,
)

PIPELINE_SCHEMA_VERSION = 3
NVIDIA_PROVIDER = "NVIDIA"

__all__ = [
    "ActorSceneResult",
    "prepare_actor_scene",
]


def _absolute_executable_path(value: str | Path) -> Path:
    """Make an executable path absolute without resolving virtualenv symlinks."""

    return Path(os.path.abspath(Path(value).expanduser()))


def _canonical_document_sha256(document: Mapping[str, Any]) -> str:
    payload = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ActorSceneResult:
    output_scene: Path
    recipe_path: Path
    validation_path: Path
    request_path: Path
    runtime_manifest_path: Path
    selected_candidate: RuntimeCandidate
    valid: bool


@dataclass(frozen=True)
class _SequenceAttempt:
    candidate: RuntimeCandidate
    raw_motion: Path
    raw_amass: Path
    placed_amass: Path
    repair_start: int
    retry_level: int
    prompts: tuple[str, ...]
    request_path: Path
    runtime_manifest: Path
    sections: tuple[Mapping[str, Any], ...]
    route_revision: int


def _report_progress(
    progress_callback: Callable[[Mapping[str, Any]], None] | None,
    phase: str,
    **details: Any,
) -> None:
    if progress_callback is not None:
        progress_callback({"kind": "actor", "phase": phase, **details})


def _preserve_imported_amass(source: Path, destination: Path) -> dict[str, str]:
    """Persist the exact AMASS file passed to Blender with its identity."""

    source_hash = file_sha256(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        shutil.copyfile(source, temporary)
        if file_sha256(temporary) != source_hash:
            raise RuntimeError("preserved AMASS file does not match its import input")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": str(destination), "sha256": source_hash}


def _extract_addon(addon_zip: Path, destination: Path) -> tuple[Path, Path]:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(addon_zip) as archive:
        archive.extractall(destination)
    package = destination / "smplx_blender_addon"
    model = package / "data" / "smplx_model_lh_20230302.blend"
    if not (package / "__init__.py").is_file() or not model.is_file():
        raise FileNotFoundError("SMPL-X add-on archive lacks its package or model")
    return package, model


def _register_addon(package: Path) -> Any:
    parent = str(package.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    module = importlib.import_module("smplx_blender_addon")
    bpy = importlib.import_module("bpy")
    if not hasattr(bpy.types, "OBJECT_OT_smplx_add_animation"):
        module.register()
    return module


def _open_source_scene(source_scene: Path, config: ActorPipelineConfig) -> Any:
    bpy = importlib.import_module("bpy")
    result = bpy.ops.wm.open_mainfile(filepath=str(source_scene), load_ui=False)
    if result != {"FINISHED"}:
        raise RuntimeError(f"Blender could not open {source_scene}: {sorted(result)}")
    scene = bpy.context.scene
    scene.frame_start = config.start_frame
    scene.frame_end = config.end_frame
    scene.frame_set(config.start_frame)
    scene.render.fps = config.fps
    scene.render.fps_base = 1.0
    scene.render.frame_map_old = 100
    scene.render.frame_map_new = 100
    scene.frame_step = 1
    return bpy


def _copy_layout_manifest(source: Path, destination: Path) -> dict[str, Any]:
    """Copy the required layout sidecar byte-for-byte and return its identity."""

    source_hash = file_sha256(source)
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        shutil.copyfile(source, temporary)
        if file_sha256(temporary) != source_hash:
            raise RuntimeError("copied scene layout does not match its source")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(destination),
        "sha256": source_hash,
        "source": str(source),
        "preserved": True,
    }


def _section_prompts(
    segments: Sequence[GenerationSegment],
    retry_levels: Sequence[int],
    *,
    seed: int,
    actor_index: int = 0,
) -> tuple[str, ...]:
    if len(segments) != len(retry_levels):
        raise ValueError("prompt sections and retry levels must have equal length")
    prompts = []
    for segment, retry_level in zip(segments, retry_levels, strict=True):
        prompts.append(
            prompt_for(
                segment.section,
                motion_mode=segment.motion_mode,
                seed=seed,
                block_index=segment.index,
                retry_index=retry_level,
                actor_index=actor_index,
            )
        )
    return tuple(prompts)


@dataclass(frozen=True)
class _ActorGenerationContext:
    """Everything needed to assemble one actor once its motion is ready.

    Building this needs no ``bpy`` for the Adam-route path (the only path
    :func:`prepare_actor_scene` uses): the route comes from an
    already-computed route plan file, and request-building is pure data.
    So every actor's context and Kimodo request can be built immediately,
    independent of the others, and batched -- only assembling the result
    back into the shared scene needs the real (chained) scene file, one
    actor at a time, in order.
    """

    config: ActorPipelineConfig
    actor_index: int
    route_config: RouteConfig
    output_dir: Path
    output_scene: Path
    recipe_path: Path
    validation_path: Path
    output_layout: Path
    source_layout: Path
    work_root: Path
    addon_zip: Path
    route: AdamActorRoute
    scene_layout: Any
    sequence: GenerationBlock
    sections: tuple[GenerationSegment, ...]
    route_world: np.ndarray
    prompts: tuple[str, ...]
    attempt_root: Path
    request_path: Path


def _segment_generation_blocks(
    segments: Sequence[GenerationSegment],
) -> tuple[GenerationBlock, ...]:
    """Expose Adam's sampled spans as independent Kimodo requests."""

    return tuple(
        GenerationBlock(
            index=segment.index,
            start_frame=segment.start_frame,
            frames=segment.frames,
            segments=(segment,),
        )
        for segment in segments
    )


@dataclass(frozen=True)
class _ActorSegmentJob:
    actor_index: int
    block: GenerationBlock
    manifest: Path
    candidate: RuntimeCandidate


@dataclass(frozen=True)
class _ActorSegmentFailure:
    error: BaseException


_ACTOR_SEGMENTS_COMPLETE = object()


def _write_actor_segment_request(
    context: _ActorGenerationContext,
    block: GenerationBlock,
    continuation_motion_path: Path | None,
) -> Path:
    segment_root = context.attempt_root / f"segment_{block.index:02d}"
    return write_block_generation_request(
        segment_root / "generation_request.json",
        context.config,
        context.route,
        block,
        segment_root / "runtime",
        prompts=(context.prompts[block.index],),
        candidate_seed=block_candidate_seed(context.config.seed, block.index, 0, 0),
        continuation_motion_path=continuation_motion_path,
        successor_motion_path=None,
        global_root_heading=None,
    )


def _put_actor_segment_message(
    messages: queue.Queue[Any], message: Any, cancelled: threading.Event
) -> None:
    while not cancelled.is_set():
        try:
            messages.put(message, timeout=0.1)
            return
        except queue.Full:
            continue


def _produce_actor_segments(
    contexts: Sequence[_ActorGenerationContext],
    batch_seed_root: int,
    chunks: Sequence[tuple[int, ...]],
    kimodo_python: Path,
    root: Path,
    messages: queue.Queue[Any],
    cancelled: threading.Event,
    progress_callback: Callable[[Mapping[str, Any]], None] | None,
) -> None:
    """Run Kimodo segment-major and feed completed actor clips to Blender."""

    continuations: list[Path | None] = [None] * len(contexts)
    pending: list[_ActorSegmentJob | None] = [None] * len(contexts)
    blocks_by_actor = tuple(
        _segment_generation_blocks(context.sections) for context in contexts
    )

    def submit(segment_index: int) -> None:
        request_paths = [
            _write_actor_segment_request(
                context,
                blocks_by_actor[actor_index][segment_index],
                continuations[actor_index],
            )
            for actor_index, context in enumerate(contexts)
        ]
        for chunk in chunks:
            batch_seed = derive_seed(
                batch_seed_root,
                "kimodo",
                "segment",
                segment_index,
                "actors",
                chunk[0],
                chunk[-1],
            )
            _submit_batch_runtime(
                kimodo_python,
                [request_paths[actor_index] for actor_index in chunk],
                root
                / (
                    f"segment_{segment_index:02d}_"
                    f"actors_{chunk[0]:02d}_{chunk[-1]:02d}.batch.json"
                ),
                root / "kimodo_runtime.log",
                seed=batch_seed,
                numpy_seed=derive_seed(batch_seed, "numpy", bits=32),
                progress_callback=progress_callback,
                progress_details={
                    "segment_index": segment_index,
                    "chunk_start": chunk[0],
                    "chunk_end": chunk[-1],
                },
            )

    try:
        if not blocks_by_actor or not blocks_by_actor[0]:
            raise ValueError("Adam actors must have a sampled segment schedule")
        if len({len(blocks) for blocks in blocks_by_actor}) != 1:
            raise ValueError("Adam actors must share one sampled segment schedule")
        submit(0)
        for segment_index in range(len(blocks_by_actor[0])):
            jobs: list[_ActorSegmentJob] = []
            for chunk in chunks:
                manifests = _wait_batch_runtime_result(kimodo_python)
                if len(manifests) != len(chunk):
                    raise RuntimeError("Kimodo batch result count does not match its actors")
                for actor_index, manifest in zip(chunk, manifests, strict=True):
                    valid = tuple(
                        candidate
                        for candidate in read_runtime_manifest(manifest)
                        if candidate.valid
                    )
                    if len(valid) != 1:
                        raise RuntimeError(
                            "Kimodo segment did not produce one valid motion"
                        )
                    jobs.append(
                        _ActorSegmentJob(
                            actor_index,
                            blocks_by_actor[actor_index][segment_index],
                            manifest,
                            valid[0],
                        )
                    )
            ready: list[_ActorSegmentJob] = []
            for job in jobs:
                actor_index = job.actor_index
                previous = pending[actor_index]
                if previous is None:
                    current = job
                else:
                    overlap_frames = contexts[actor_index].config.num_transition_frames
                    raw_frames = job.block.frames + overlap_frames
                    artifact_root = job.candidate.motion_path.parent
                    overlap_motion = slice_runtime_motion_range_npz(
                        job.candidate.motion_path,
                        artifact_root / "transition_overlap.motion.npz",
                        frame_count=raw_frames,
                        start_frame=0,
                        end_frame=overlap_frames,
                    )
                    overlap_amass = slice_amass_range_npz(
                        job.candidate.amass_path,
                        artifact_root / "transition_overlap.amass.npz",
                        raw_frames,
                        0,
                        overlap_frames,
                    )
                    finalized_motion = replace_runtime_motion_npz(
                        previous.candidate.motion_path,
                        overlap_motion,
                        artifact_root / "finalized_predecessor.motion.npz",
                        frame_count=previous.block.frames,
                        start_frame=previous.block.frames - overlap_frames,
                        end_frame=previous.block.frames,
                    )
                    finalized_amass = replace_amass_npz(
                        previous.candidate.amass_path,
                        overlap_amass,
                        artifact_root / "finalized_predecessor.amass.npz",
                        frame_count=previous.block.frames,
                        start_frame=previous.block.frames - overlap_frames,
                        end_frame=previous.block.frames,
                    )
                    current_motion = slice_runtime_motion_range_npz(
                        job.candidate.motion_path,
                        artifact_root / "content.motion.npz",
                        frame_count=raw_frames,
                        start_frame=overlap_frames,
                        end_frame=raw_frames,
                    )
                    current_amass = slice_amass_range_npz(
                        job.candidate.amass_path,
                        artifact_root / "content.amass.npz",
                        raw_frames,
                        overlap_frames,
                        raw_frames,
                    )
                    ready.append(
                        replace(
                            previous,
                            candidate=replace(
                                previous.candidate,
                                motion_path=finalized_motion,
                                amass_path=finalized_amass,
                            ),
                        )
                    )
                    current = replace(
                        job,
                        candidate=replace(
                            job.candidate,
                            motion_path=current_motion,
                            amass_path=current_amass,
                        ),
                    )
                pending[actor_index] = current
                continuations[actor_index] = current.candidate.motion_path

            if segment_index + 1 < len(blocks_by_actor[0]):
                # Submission precedes queue writes: inference can run while the
                # main thread imports every clip from the completed segment.
                submit(segment_index + 1)
            for job in ready:
                _put_actor_segment_message(messages, job, cancelled)
        for job in pending:
            if job is not None:
                _put_actor_segment_message(messages, job, cancelled)
        _put_actor_segment_message(messages, _ACTOR_SEGMENTS_COMPLETE, cancelled)
    except BaseException as error:
        _put_actor_segment_message(messages, _ActorSegmentFailure(error), cancelled)


def _build_actor_generation_request(
    static_scene_dir: str | Path,
    output_scene_dir: str | Path,
    config: ActorPipelineConfig,
    *,
    route_config: RouteConfig,
    routes: AdamActorRoutes,
    actor_index: int,
    prompt_seed: int,
    smplx_addon_zip: str | Path,
    work_dir: str | Path | None = None,
) -> _ActorGenerationContext:
    """Build one actor's Kimodo request from its dense Adam route.

    ``static_scene_dir`` must be a scene whose static content (tags, solve
    state, layout) matches every actor -- for a chained multi-actor run this
    should be the *original*, unchained source, not any specific actor's
    growing output, since route planning never needs other actors' rigs
    (only :func:`_assemble_actor_from_manifest` does, and it takes the real
    per-actor scene directory separately).
    """

    if not isinstance(config, ActorPipelineConfig):
        raise TypeError("config must be a ActorPipelineConfig")
    if config.bedlam_body_texture is None:
        raise ValueError("actor appearance allocation did not set a body texture")
    if config.bedlam_wardrobe_catalog is None:
        if config.bedlam_clothing_overlay is None:
            raise ValueError("actor appearance allocation did not set clothing")
        validate_bedlam_texture_paths(config.bedlam_body_texture, config.bedlam_clothing_overlay)
    else:
        bedlam_eye_texture_path(config.bedlam_body_texture)
    for value, label in (
        (config.bedlam_shoe_texture, "shoe texture"),
        (config.bedlam_groom_path, "groom"),
    ):
        if value is None or not Path(value).is_file():
            raise FileNotFoundError(f"BEDLAM {label} is missing: {value}")
    input_dir = Path(static_scene_dir).expanduser().resolve()
    output_dir = Path(output_scene_dir).expanduser().resolve()
    source_scene = input_dir / config.scene_filename
    tags_path = input_dir / config.semantic_metadata_filename
    solve_state_path = input_dir / config.solve_state_filename
    source_layout = input_dir / config.scene_layout_filename
    addon_zip = Path(smplx_addon_zip).expanduser().resolve()
    for path in (source_scene, tags_path, addon_zip):
        if not path.is_file():
            raise FileNotFoundError(path)
    output_scene = output_dir / "scene.blend"
    recipe_path = output_dir / "actor_recipe.json"
    validation_path = output_dir / "actor_validation.json"
    output_layout = output_dir / config.scene_layout_filename
    if not config.overwrite:
        existing = [
            path
            for path in (output_scene, recipe_path, validation_path, output_layout)
            if path.exists()
        ]
        if existing:
            raise FileExistsError(", ".join(str(path) for path in existing))
    output_dir.mkdir(parents=True, exist_ok=True)
    work_root = (
        Path(work_dir).expanduser().resolve()
        if work_dir is not None
        else output_dir / "_work"
    )
    work_root.mkdir(parents=True, exist_ok=True)
    if not solve_state_path.is_file():
        raise FileNotFoundError(solve_state_path)
    if not source_layout.is_file():
        raise FileNotFoundError(
            f"indoor actor generation requires procedural layout {source_layout}"
        )
    scene_layout = load_scene_layout(source_layout)

    route = routes.actor_route(actor_index)

    _json_dump(work_root / "route_plan.json", route.to_document())
    blocks = generation_motion_blocks(config, route)
    if len(blocks) != 1:
        raise RuntimeError("Kimodo generation must use one complete multi-prompt schedule")
    sequence = blocks[0]
    sections = sequence.segments
    route_world = np.asarray(route.positions_world, dtype=np.float64)
    prompts = _section_prompts(
        sections,
        tuple(0 for _ in sections),
        seed=prompt_seed,
        actor_index=actor_index,
    )
    attempt_root = work_root / "generation"
    request_path = write_block_generation_request(
        attempt_root / "generation_request.json",
        config,
        route,
        sequence,
        attempt_root / "runtime",
        prompts=prompts,
        candidate_seed=block_candidate_seed(config.seed, 0, 0, 0),
        continuation_motion_path=None,
        successor_motion_path=None,
        global_root_heading=None,
    )
    return _ActorGenerationContext(
        config=config,
        actor_index=actor_index,
        route_config=route_config,
        output_dir=output_dir,
        output_scene=output_scene,
        recipe_path=recipe_path,
        validation_path=validation_path,
        output_layout=output_layout,
        source_layout=source_layout,
        work_root=work_root,
        addon_zip=addon_zip,
        route=route,
        scene_layout=scene_layout,
        sequence=sequence,
        sections=sections,
        route_world=route_world,
        prompts=prompts,
        attempt_root=attempt_root,
        request_path=request_path,
    )


def _assemble_actor_from_manifest(
    context: _ActorGenerationContext,
    input_scene_dir: str | Path,
    manifest: Path | Sequence[Path],
    *,
    imported_actor: SMPLXImportedActor,
    finalized_candidates: Sequence[RuntimeCandidate],
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> ActorSceneResult:
    """Add one generated actor to the currently open Blender scene."""

    config = context.config
    route = context.route
    sections = context.sections
    sequence = context.sequence
    route_world = context.route_world
    output_scene = context.output_scene
    output_dir = context.output_dir
    recipe_path = context.recipe_path
    validation_path = context.validation_path
    output_layout = context.output_layout
    source_layout = context.source_layout

    input_dir = Path(input_scene_dir).expanduser().resolve()
    source_scene = input_dir / config.scene_filename
    if not source_scene.is_file():
        raise FileNotFoundError(source_scene)
    source_hash = file_sha256(source_scene)

    bpy = importlib.import_module("bpy")
    addon_package, model_file = _extract_addon(
        context.addon_zip,
        context.work_root / "smplx_addon",
    )
    _register_addon(addon_package)

    try:
        _report_progress(
            progress_callback,
            "kimodo_motion_complete",
            attempt=1,
            retry_level=0,
        )
        manifests = (
            (manifest,)
            if isinstance(manifest, Path)
            else tuple(Path(path) for path in manifest)
        )
        candidates = tuple(finalized_candidates)
        if len(candidates) != len(sections) or not all(candidate.valid for candidate in candidates):
            raise RuntimeError("finalized Kimodo candidates must match the sampled segments")
        candidate = candidates[-1]
        raw_motion = (
            candidate.motion_path
            if len(candidates) == 1
            else concatenate_runtime_motion_npz(
                tuple(
                    (item.motion_path, section.frames)
                    for item, section in zip(candidates, sections, strict=True)
                ),
                context.attempt_root / "sequence_motion.npz",
            )
        )
        raw_amass = candidate.amass_path
        placed_amass = concatenate_amass_npz(
            tuple(item.amass_path for item in candidates),
            context.attempt_root / "placed_amass.npz",
            world_xy=route_world[0, :2],
            expected_frames=config.target_frames,
        )
        temporary_scene = context.attempt_root / "sequence.blend"
        _report_progress(
            progress_callback,
            "smplx_import",
            frames=config.target_frames,
            start_frame=0,
            end_frame=config.target_frames,
        )
        assembly = assemble_smplx_animation(
            SMPLXAssemblyConfig(
                source_scene=source_scene,
                output_scene=temporary_scene,
                animation_npz=placed_amass,
                model_file=model_file,
                expected_frame_count=config.target_frames,
                foot_vertex_indices=None,
                support_height=route.support_height,
                fps=config.fps,
                start_frame=config.start_frame,
                overwrite_output=True,
                save_scene=False,
                evaluate_frame_profiles=False,
            ),
            imported_actor=imported_actor,
            bpy_module=bpy,
        )
        section_records = [
            {
                "index": segment.index,
                "frame_interval": [segment.start_frame, segment.end_frame],
                "blender_frame_interval": [
                    config.start_frame + segment.start_frame,
                    config.start_frame + segment.end_frame - 1,
                ],
                "prompt": prompt,
            }
            for segment, prompt in zip(sections, context.prompts, strict=True)
        ]
        attempt = _SequenceAttempt(
            candidate=candidate,
            raw_motion=raw_motion,
            raw_amass=raw_amass,
            placed_amass=placed_amass,
            repair_start=0,
            retry_level=0,
            prompts=context.prompts,
            request_path=(
                context.request_path
                if imported_actor is None
                else context.attempt_root
                / f"segment_{len(manifests) - 1:02d}"
                / "generation_request.json"
            ),
            runtime_manifest=manifests[-1],
            sections=tuple(section_records),
            route_revision=0,
        )
    except Exception as error:
        _json_dump(
            context.validation_path,
            {
                "schema_version": PIPELINE_SCHEMA_VERSION,
                "valid": False,
                "failed_frame_interval": [0, config.target_frames],
                "attempt_failures": [
                    {
                        "repair_frame_interval": [0, config.target_frames],
                        "retry_level": 0,
                        "reason": type(error).__name__,
                        "message": str(error),
                    }
                ],
            },
        )
        raise

    current = attempt
    attempts = [attempt]
    failures: list[dict[str, Any]] = []
    selected_assembly = assembly
    final_amass = current.placed_amass
    assert config.bedlam_body_texture is not None
    assert config.bedlam_shoe_texture is not None
    assert config.bedlam_groom_path is not None
    assert config.bedlam_hair_preset is not None
    assert config.bedlam_hair_melanin is not None
    assert config.bedlam_hair_redness is not None
    shoe_layer = OutfitLayer(Path(config.bedlam_shoe_texture), "footwear", 1.0)
    material_name = f"{BEDLAM_MATERIAL_NAME}_actor_{context.actor_index:02d}"
    if config.bedlam_wardrobe_catalog is None:
        assert config.bedlam_clothing_overlay is not None
        appearance_record = apply_bedlam_appearance(
            selected_assembly.mesh,
            config.bedlam_body_texture,
            clothing_overlays=(
                OutfitLayer(Path(config.bedlam_clothing_overlay), "legacy", 1.0),
                shoe_layer,
            ),
            material_name=material_name,
            bpy_module=bpy,
        )
    else:
        catalog_path = Path(config.bedlam_wardrobe_catalog)
        catalog = load_bedlam_wardrobe_catalog(catalog_path)
        appearance = select_bedlam_appearance(
            body_texture=config.bedlam_body_texture,
            seed=config.seed,
            wardrobe_catalog=catalog,
            clothing_overlays=config.bedlam_clothing_overlays,
        )
        appearance_record = apply_bedlam_appearance(
            selected_assembly.mesh,
            appearance.body_texture,
            clothing_overlays=tuple(
                layer for layer in appearance.layers if layer.category != "footwear"
            )
            + (shoe_layer,),
            wardrobe_catalog=catalog,
            material_name=material_name,
            bpy_module=bpy,
        )
    groom_assignment = ActorAppearanceAssignment(
        body_texture=Path(config.bedlam_body_texture),
        clothing_overlay=Path(appearance_record["clothing_overlays"][0]["path"]),
        shoe_texture=Path(config.bedlam_shoe_texture),
        groom_path=Path(config.bedlam_groom_path),
        hair_material=HairMaterialPreset(
            config.bedlam_hair_preset,
            config.bedlam_hair_melanin,
            config.bedlam_hair_redness,
        ),
    )
    groom_objects = attach_bedlam_groom(
        selected_assembly.armature,
        groom_assignment,
        actor_index=context.actor_index,
        bpy_module=bpy,
    )
    appearance_record["hair"] = {
        "type": "bedlam_rigid_groom",
        "path": str(groom_assignment.groom_path),
        "sha256": file_sha256(groom_assignment.groom_path),
        "objects": [obj.name for obj in groom_objects],
        "parent_bone": "head",
        "scale": 0.01,
        "material_preset": {
            "name": groom_assignment.hair_material.name,
            "melanin": groom_assignment.hair_material.melanin,
            "redness": groom_assignment.hair_material.redness,
        },
    }

    layout_record = _copy_layout_manifest(source_layout, output_layout)

    assembly_recipe = dict(selected_assembly.recipe)
    assembly_recipe["output"] = {
        "scene": str(output_scene),
        "saved": False,
        "sha256": None,
    }
    imported_amass = _preserve_imported_amass(
        final_amass,
        output_dir / "actor_amass.npz",
    )
    proxy_definition = load_smplx_collision_proxy_definition()
    proxy_record = {
        "id": proxy_definition.proxy_id,
        "root_joint": proxy_definition.root_joint,
        "parts": [asdict(part) for part in proxy_definition.parts],
    }
    assembly_recipe["assets"] = {
        **assembly_recipe["assets"],
        "animation_npz": imported_amass["path"],
        "animation_npz_sha256": imported_amass["sha256"],
    }

    output_record = {
        "saved": False,
        "scene": output_scene.name,
        "sha256": None,
    }
    recipe = {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "generator": {
            "provider": NVIDIA_PROVIDER,
            "model_id": MODEL_ID,
            "upstream_commit": UPSTREAM_COMMIT,
            "runtime_manifests": [
                {
                    "path": str(path),
                    "sha256": file_sha256(path),
                }
                for path in manifests
            ],
        },
        "source": {
            "scene": str(source_scene),
            "sha256": source_hash,
            "preserved": True,
        },
        "layout": layout_record,
        "output": output_record,
        "timeline": {
            "start_frame": config.start_frame,
            "end_frame": config.end_frame,
            "frame_count": config.target_frames,
            "fps": config.fps,
        },
        "actor": {
            "armature": str(selected_assembly.armature.name),
            "mesh_objects": [str(selected_assembly.mesh.name)],
            "render_only_objects": [obj.name for obj in groom_objects],
            "camera_target": selected_assembly.camera_target.to_dict(),
            "collision_proxy": proxy_record,
        },
        "config": {
            **asdict(config),
            "bedlam_body_texture": str(config.bedlam_body_texture),
            "bedlam_clothing_overlay": str(config.bedlam_clothing_overlay),
            "bedlam_wardrobe_catalog": config.bedlam_wardrobe_catalog,
            "bedlam_clothing_overlays": config.bedlam_clothing_overlays,
            "bedlam_shoe_texture": config.bedlam_shoe_texture,
            "bedlam_groom_path": config.bedlam_groom_path,
            "bedlam_hair_preset": config.bedlam_hair_preset,
            "bedlam_hair_melanin": config.bedlam_hair_melanin,
            "bedlam_hair_redness": config.bedlam_hair_redness,
        },
        "appearance": appearance_record,
        "motion": {
            "requested_segments": [asdict(segment) for segment in config.segments],
            "sections": list(current.sections),
            "section_attempts": [
                {
                    "repair_start": attempt.repair_start,
                    "retry_level": attempt.retry_level,
                    "route_revision": attempt.route_revision,
                    "seed": attempt.candidate.seed,
                    "prompts": list(attempt.prompts),
                    "runtime_motion": str(attempt.raw_motion),
                    "runtime_amass": str(attempt.raw_amass),
                    "sections": list(attempt.sections),
                }
                for attempt in attempts
            ],
            "imported_amass": imported_amass,
        },
        "navigation": {
            "envelope": AUDITED_SMPLX_ENVELOPE.to_dict(),
            "route": route.to_document(),
            "corridor_contract": None,
        },
        "assembly": assembly_recipe,
        "section_attempt_failures": failures,
    }
    _json_dump(recipe_path, recipe)
    validation_document = {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "valid": True,
    }
    _json_dump(validation_path, validation_document)
    _report_progress(progress_callback, "complete", frames=config.target_frames)
    return ActorSceneResult(
        output_scene=output_scene,
        recipe_path=recipe_path,
        validation_path=validation_path,
        request_path=current.request_path,
        runtime_manifest_path=current.runtime_manifest,
        selected_candidate=current.candidate,
        valid=True,
    )


def prepare_actor_scene(
    input_scene_dir: str | Path,
    output_scene_dir: str | Path,
    config: ActorPipelineConfig,
    *,
    kimodo_python: str | Path,
    smplx_addon_zip: str | Path,
    route_plan_path: str | Path,
    route_config: RouteConfig,
    work_dir: str | Path | None = None,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> ActorSceneResult:
    """Run segment-major Kimodo generation beside FIFO Blender assembly."""
    source_dir = Path(input_scene_dir).expanduser().resolve()
    output_dir = Path(output_scene_dir).expanduser().resolve()
    routes = AdamActorRoutes.load(route_plan_path)
    root = Path(work_dir).expanduser().resolve() if work_dir else output_dir / "_work"
    root.mkdir(parents=True, exist_ok=True)
    actor_count = int(routes.trajectories_world.shape[0])
    if actor_count == 0:
        raise ValueError("Adam route plan contains no actors")
    kimodo_python = _absolute_executable_path(kimodo_python)

    explicit_appearance = any(
        value is not None
        for value in (
            config.bedlam_body_texture,
            config.bedlam_clothing_overlay,
            config.bedlam_wardrobe_catalog,
            config.bedlam_clothing_overlays,
        )
    )
    if actor_count > 1 and explicit_appearance:
        raise ValueError(
            "multi-actor generation requires automatic unique BEDLAM appearances"
        )
    appearance_assignments = allocate_bedlam_actor_appearances(
        actor_count=actor_count,
        seed=config.seed,
    )
    actor_configs = []
    for actor_index, assignment in enumerate(appearance_assignments):
        preserve_explicit = actor_count == 1 and explicit_appearance
        actor_configs.append(
            replace(
                config,
                seed=derive_seed(config.seed, "actor", actor_index),
                bedlam_body_texture=(
                    config.bedlam_body_texture
                    if preserve_explicit and config.bedlam_body_texture is not None
                    else assignment.body_texture
                ),
                bedlam_clothing_overlay=(
                    config.bedlam_clothing_overlay
                    if preserve_explicit and config.bedlam_clothing_overlay is not None
                    else (
                        None
                        if preserve_explicit and config.bedlam_wardrobe_catalog is not None
                        else assignment.clothing_overlay
                    )
                ),
                bedlam_wardrobe_catalog=(
                    config.bedlam_wardrobe_catalog if preserve_explicit else None
                ),
                bedlam_clothing_overlays=(
                    config.bedlam_clothing_overlays if preserve_explicit else None
                ),
                bedlam_shoe_texture=assignment.shoe_texture,
                bedlam_groom_path=assignment.groom_path,
                bedlam_hair_preset=assignment.hair_material.name,
                bedlam_hair_melanin=assignment.hair_material.melanin,
                bedlam_hair_redness=assignment.hair_material.redness,
            )
        )

    contexts = [
        _build_actor_generation_request(
            source_dir,
            root / f"actor_{actor_index:02d}" / "output",
            actor_configs[actor_index],
            route_config=route_config,
            routes=routes,
            actor_index=actor_index,
            prompt_seed=config.seed,
            smplx_addon_zip=smplx_addon_zip,
            work_dir=root / f"actor_{actor_index:02d}" / "work",
        )
        for actor_index in range(actor_count)
    ]

    microbatch_size = config.kimodo_microbatch_size or actor_count
    chunks = [
        tuple(range(start, min(start + microbatch_size, actor_count)))
        for start in range(0, actor_count, microbatch_size)
    ]
    _open_source_scene(source_dir / config.scene_filename, config)
    addon_package, _model_file = _extract_addon(
        contexts[0].addon_zip, root / "smplx_addon"
    )
    _register_addon(addon_package)

    messages: queue.Queue[Any] = queue.Queue(maxsize=actor_count)
    cancelled = threading.Event()
    producer = threading.Thread(
        target=_produce_actor_segments,
        args=(
            contexts,
            config.seed,
            chunks,
            kimodo_python,
            root,
            messages,
            cancelled,
            progress_callback,
        ),
        name="kimodo-actor-segment-producer",
        daemon=True,
    )
    producer.start()

    imported_actors: list[SMPLXImportedActor | None] = [None] * actor_count
    actor_manifests: list[list[Path]] = [[] for _ in range(actor_count)]
    actor_candidates: list[list[RuntimeCandidate]] = [[] for _ in range(actor_count)]
    records: list[dict[str, Any]] = []
    last: ActorSceneResult | None = None
    try:
        while True:
            message = messages.get()
            if message is _ACTOR_SEGMENTS_COMPLETE:
                break
            if isinstance(message, _ActorSegmentFailure):
                raise message.error
            if not isinstance(message, _ActorSegmentJob):
                raise TypeError("unexpected actor segment queue message")

            actor_index = message.actor_index
            imported_actors[actor_index] = import_smplx_animation_clip(
                message.candidate.amass_path,
                expected_frame_count=message.block.frames,
                frame_offset=message.block.start_frame,
                actor=imported_actors[actor_index],
            )
            actor_manifests[actor_index].append(message.manifest)
            actor_candidates[actor_index].append(message.candidate)
            if message.block.index + 1 != len(contexts[actor_index].sections):
                continue

            if progress_callback is not None:
                progress_callback(
                    {
                        "kind": "actor",
                        "phase": "actor",
                        "completed": actor_index,
                        "total": actor_count,
                        "actor_index": actor_index,
                    }
                )
            last = _assemble_actor_from_manifest(
                contexts[actor_index],
                source_dir,
                tuple(actor_manifests[actor_index]),
                imported_actor=imported_actors[actor_index],
                finalized_candidates=tuple(actor_candidates[actor_index]),
                progress_callback=progress_callback,
            )
            recipe = json.loads(last.recipe_path.read_text(encoding="utf-8"))
            actor = dict(recipe["actor"])
            actor["index"] = actor_index
            bpy = importlib.import_module("bpy")
            actor_collection = bpy.data.collections.new(
                f"PPT_ACTORS_actor_{actor_index:02d}"
            )
            bpy.context.scene.collection.children.link(actor_collection)
            for name in (
                actor["armature"],
                *actor["mesh_objects"],
                *actor.get("render_only_objects", ()),
            ):
                obj = bpy.data.objects.get(name)
                if obj is None:
                    raise RuntimeError(f"assembled actor object is missing: {name}")
                for collection in tuple(obj.users_collection):
                    collection.objects.unlink(obj)
                actor_collection.objects.link(obj)
            actor["collection"] = actor_collection.name
            records.append(
                {
                    "actor": actor,
                    "motion": recipe["motion"],
                    "appearance": recipe["appearance"],
                    "navigation": recipe["navigation"],
                }
            )
    finally:
        cancelled.set()
        producer.join(timeout=1.0)

    assert last is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    output_scene = output_dir / config.scene_filename
    bpy = importlib.import_module("bpy")
    save_result = bpy.ops.wm.save_as_mainfile(
        filepath=str(output_scene), check_existing=False
    )
    if save_result != {"FINISHED"} or not output_scene.is_file():
        raise RuntimeError(f"failed to save actor scene: {sorted(save_result)}")
    output_hash = file_sha256(output_scene)
    output_record = {
        "saved": True,
        "scene": output_scene.name,
        "sha256": output_hash,
    }
    layout_record = _copy_layout_manifest(
        contexts[0].source_layout,
        output_dir / config.scene_layout_filename,
    )
    final_recipe = json.loads(last.recipe_path.read_text(encoding="utf-8"))
    final_recipe.pop("actor", None)
    final_recipe.pop("navigation", None)
    final_recipe["layout"] = layout_record
    final_recipe["output"] = output_record
    final_recipe["assembly"]["output"] = {
        "scene": str(output_scene),
        "saved": True,
        "sha256": output_hash,
    }
    final_recipe["actors"] = records
    final_recipe["motion"]["route_plan"] = str(Path(route_plan_path).resolve())
    final_recipe["motion"]["actor_count"] = len(records)
    _json_dump(output_dir / "actor_recipe.json", final_recipe)
    _json_dump(
        output_dir / "actor_validation.json",
        {
            "schema_version": PIPELINE_SCHEMA_VERSION,
            "valid": True,
            "actor_count": len(records),
        },
    )
    if progress_callback is not None:
        progress_callback({"kind": "actor", "phase": "complete", "completed": len(records), "total": len(records)})
    return ActorSceneResult(
        output_scene=output_scene,
        recipe_path=output_dir / "actor_recipe.json",
        validation_path=output_dir / "actor_validation.json",
        request_path=last.request_path,
        runtime_manifest_path=last.runtime_manifest_path,
        selected_candidate=last.selected_candidate,
        valid=True,
    )
