"""Deterministic per-actor BEDLAM appearance and rigid groom assembly."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from perpetua.pipelines.shared.appearance import (
    BEDLAM_BODY_DIRECTORY,
    BEDLAM_CLOTHING_DIRECTORY,
    bedlam_eye_texture_path,
    bedlam_texture_root,
)

APPROVED_GROOM_FILENAMES = (
    "vinefx_groom_01-1_curly-M.abc",
    "vinefx_groom_02-2_afro-MF.abc",
    "vinefx_groom_03-1_short-casual-MF.abc",
    "vinefx_groom_04-1_pixie-MF.abc",
    "vinefx_groom_05-1_straight-hair-M.abc",
    "vinefx_groom_06-1_slicked-back-M.abc",
    "vinefx_groom_07-1_medium-layered-bob-MF.abc",
    "vinefx_groom_10-1_bun-F.abc",
    "vinefx_groom_13-1_curtained-M.abc",
    "vinefx_groom_16-1_straight-top-M.abc",
    "vinefx_groom_17-1_square-M.abc",
    "vinefx_groom_18-1_short-bob-F.abc",
)


@dataclass(frozen=True)
class HairMaterialPreset:
    name: str
    melanin: float
    redness: float


HAIR_MATERIAL_PRESETS = (
    HairMaterialPreset("black", 0.95, 0.05),
    HairMaterialPreset("soft_black", 0.85, 0.08),
    HairMaterialPreset("dark_brown", 0.72, 0.12),
    HairMaterialPreset("brown", 0.58, 0.18),
    HairMaterialPreset("light_brown", 0.43, 0.20),
    HairMaterialPreset("dark_blond", 0.31, 0.12),
    HairMaterialPreset("blond", 0.20, 0.08),
    HairMaterialPreset("auburn", 0.50, 0.72),
    HairMaterialPreset("strawberry_blond", 0.25, 0.58),
)


@dataclass(frozen=True)
class ActorAppearanceAssignment:
    body_texture: Path
    clothing_overlay: Path
    shoe_texture: Path
    groom_path: Path
    hair_material: HairMaterialPreset


def _sample_unique(
    chooser: random.Random, paths: list[Path], count: int, label: str
) -> list[Path]:
    if len(paths) < count:
        raise ValueError(
            f"BEDLAM {label} pool has {len(paths)} assets for {count} actors"
        )
    return chooser.sample(paths, count)


def allocate_bedlam_actor_appearances(
    *,
    actor_count: int,
    seed: int,
    texture_root: str | Path | None = None,
) -> tuple[ActorAppearanceAssignment, ...]:
    """Assign distinct texture, shoe, and groom assets to every actor."""

    if isinstance(actor_count, bool) or not isinstance(actor_count, int) or actor_count < 1:
        raise ValueError("actor_count must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("appearance seed must be an integer")
    root = Path(texture_root or bedlam_texture_root()).expanduser().resolve()
    bodies = sorted(
        path
        for path in (
            root
            / BEDLAM_BODY_DIRECTORY
            / "smpl"
            / "MC_texture_skintones"
        ).glob("*/skin/*.png")
        if path.is_file()
    )
    clothing = sorted(
        path
        for path in (
            root
            / BEDLAM_CLOTHING_DIRECTORY
            / "smplx_textures_clothing_2048_20220905a"
        ).glob("*.png")
        if path.is_file() and path.name != "rp_jessica_posed_009_texture_01.png"
    )
    shoes = sorted(
        path
        for path in (
            root / "bedlam_accessories" / "shoes" / "texture_maps"
        ).glob("*/color_map.png")
        if path.is_file()
    )
    groom_root = root / "bedlam_accessories" / "grooms"
    grooms = [groom_root / name for name in APPROVED_GROOM_FILENAMES]
    missing_grooms = [path.name for path in grooms if not path.is_file()]
    if missing_grooms:
        raise FileNotFoundError(
            "approved BEDLAM grooms are missing: " + ", ".join(missing_grooms)
        )

    chooser = random.Random(seed)
    selected_bodies = _sample_unique(chooser, bodies, actor_count, "body texture")
    selected_clothing = _sample_unique(
        chooser, clothing, actor_count, "clothing overlay"
    )
    selected_shoes = _sample_unique(chooser, shoes, actor_count, "shoe texture")
    selected_grooms = _sample_unique(chooser, grooms, actor_count, "groom")
    preset_offset = chooser.randrange(len(HAIR_MATERIAL_PRESETS))
    assignments = []
    for index in range(actor_count):
        bedlam_eye_texture_path(selected_bodies[index])
        assignments.append(
            ActorAppearanceAssignment(
                body_texture=selected_bodies[index],
                clothing_overlay=selected_clothing[index],
                shoe_texture=selected_shoes[index],
                groom_path=selected_grooms[index],
                hair_material=HAIR_MATERIAL_PRESETS[
                    (preset_offset + index) % len(HAIR_MATERIAL_PRESETS)
                ],
            )
        )
    return tuple(assignments)


def _hair_material(
    *, actor_index: int, preset: HairMaterialPreset, bpy_module: Any
) -> Any:
    name = f"PPT_BEDLAM_HAIR_actor_{actor_index:02d}"
    material = bpy_module.data.materials.get(name)
    if material is None:
        material = bpy_module.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.new("ShaderNodeBsdfHairPrincipled")
    shader.parametrization = "MELANIN"
    shader.inputs["Melanin"].default_value = preset.melanin
    shader.inputs["Melanin Redness"].default_value = preset.redness
    shader.inputs["Roughness"].default_value = 0.30
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    return material


def attach_bedlam_groom(
    armature: Any,
    assignment: ActorAppearanceAssignment,
    *,
    actor_index: int,
    bpy_module: Any,
) -> tuple[Any, ...]:
    """Import one static groom and rigidly attach it to the SMPL-X head bone."""

    head = armature.data.bones.get("head")
    if head is None:
        raise ValueError("SMPL-X armature has no head bone")
    before = {obj.as_pointer() for obj in bpy_module.data.objects}
    result = bpy_module.ops.wm.alembic_import(
        filepath=str(assignment.groom_path),
        scale=0.01,
        set_frame_range=False,
        is_sequence=False,
    )
    if result != {"FINISHED"}:
        raise RuntimeError(f"failed to import BEDLAM groom: {sorted(result)}")
    created = tuple(
        obj for obj in bpy_module.data.objects if obj.as_pointer() not in before
    )
    if not created or any(obj.type != "CURVES" for obj in created):
        raise RuntimeError("BEDLAM groom import must create only CURVES objects")
    material = _hair_material(
        actor_index=actor_index,
        preset=assignment.hair_material,
        bpy_module=bpy_module,
    )
    from mathutils import Matrix

    bone_parent_inverse = (
        Matrix.Translation((0.0, -head.length, 0.0))
        @ head.matrix_local.inverted()
    )
    for part_index, obj in enumerate(created):
        groom_model_matrix = obj.matrix_world.copy()
        obj.name = f"PPT_HAIR_actor_{actor_index:02d}_{part_index:02d}"
        obj.data.name = f"{obj.name}_curves"
        obj.parent = armature
        obj.parent_type = "BONE"
        obj.parent_bone = "head"
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = bone_parent_inverse @ groom_model_matrix
        obj.data.materials.clear()
        obj.data.materials.append(material)
    return created


__all__ = [
    "APPROVED_GROOM_FILENAMES",
    "ActorAppearanceAssignment",
    "HairMaterialPreset",
    "allocate_bedlam_actor_appearances",
    "attach_bedlam_groom",
]
