from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

from perpetua.pipelines.shared.appearance import (
    BEDLAM_BODY_DIRECTORY,
    BEDLAM_CLOTHING_DIRECTORY,
)


def _asset_tree(root: Path, count: int) -> None:
    body_root = (
        root
        / BEDLAM_BODY_DIRECTORY
        / "smpl"
        / "MC_texture_skintones"
        / "neutral"
        / "skin"
    )
    clothing_root = (
        root
        / BEDLAM_CLOTHING_DIRECTORY
        / "smplx_textures_clothing_2048_20220905a"
    )
    shoe_root = root / "bedlam_accessories" / "shoes" / "texture_maps"
    groom_root = root / "bedlam_accessories" / "grooms"
    for directory in (body_root, clothing_root, shoe_root, groom_root):
        directory.mkdir(parents=True, exist_ok=True)
    eye = root / BEDLAM_BODY_DIRECTORY / "eye" / "SMPLX_eye.png"
    eye.parent.mkdir(parents=True, exist_ok=True)
    eye.write_bytes(b"eye")
    for index in range(count):
        (body_root / f"skin_{index:02d}.png").write_bytes(b"skin")
        (clothing_root / f"clothing_{index:02d}.png").write_bytes(b"clothing")
        shoe = shoe_root / f"shoe_{index:02d}"
        shoe.mkdir()
        (shoe / "color_map.png").write_bytes(b"shoe")
    groom_names = (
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
    for name in groom_names:
        (groom_root / name).write_bytes(b"groom")


def test_population_appearance_is_seeded_and_unique(tmp_path: Path) -> None:
    _asset_tree(tmp_path, 4)
    module_name = "perpetua.pipelines.indoor.actor.appearance"
    assert importlib.util.find_spec(module_name) is not None
    appearance = importlib.import_module(module_name)
    allocator = getattr(appearance, "allocate_bedlam_actor_appearances", None)
    assert callable(allocator)

    first = allocator(actor_count=4, seed=17, texture_root=tmp_path)
    again = allocator(actor_count=4, seed=17, texture_root=tmp_path)

    assert first == again
    for attribute in (
        "body_texture",
        "clothing_overlay",
        "shoe_texture",
        "groom_path",
    ):
        assert len({getattr(item, attribute) for item in first}) == 4
    assert all(item.shoe_texture.name == "color_map.png" for item in first)
