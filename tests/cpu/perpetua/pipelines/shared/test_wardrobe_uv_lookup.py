"""CPU contracts for static BEDLAM UV lookup caches."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np
import pytest


def _lookup_arrays() -> tuple[np.ndarray, np.ndarray]:
    """A minimal, nonblank front/side/back lookup with masked background."""

    grid = np.zeros((3, 2, 3, 2), dtype=np.float32)
    grid[0, ..., 0] = 0.25
    grid[0, ..., 1] = 0.50
    grid[1, ..., 0] = 0.50
    grid[1, ..., 1] = 0.25
    grid[2, ..., 0] = 0.75
    grid[2, ..., 1] = 0.50
    visible = np.ones((3, 2, 3), dtype=bool)
    visible[:, 0, 0] = False
    # Background values are canonical but must be ignored by consumers.
    grid[~visible] = 0.0
    return grid, visible


def _lookup():
    from perpetua.pipelines.shared.wardrobe_uv_lookup import WardrobeUvLookup

    grid, visible = _lookup_arrays()
    return WardrobeUvLookup(
        version="bedlam-uv-lookup-v1",
        uv_grid=grid,
        visible=visible,
        metadata={
            "source_atlas_sha256": "a" * 64,
            "exporter": "bedlam-uv-export-v1",
            "resolution": [3, 2],
        },
    )


def test_uv_lookup_has_three_normalized_float32_views_and_a_visibility_mask() -> None:
    from perpetua.pipelines.shared.wardrobe_uv_lookup import validate_uv_lookup

    lookup = _lookup()
    validate_uv_lookup(lookup)

    assert lookup.uv_grid.dtype == np.float32
    assert lookup.uv_grid.shape == (3, 2, 3, 2)
    assert lookup.visible.dtype == bool
    assert lookup.visible.shape == (3, 2, 3)
    assert np.all((lookup.uv_grid >= 0.0) & (lookup.uv_grid <= 1.0))
    assert np.any(~lookup.visible)
    assert lookup.version == "bedlam-uv-lookup-v1"


def test_uv_lookup_reader_writer_round_trip_is_canonical_and_preserves_masks(
    tmp_path: Path,
) -> None:
    from perpetua.pipelines.shared.wardrobe_uv_lookup import (
        load_uv_lookup,
        write_uv_lookup,
    )

    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    write_uv_lookup(first, _lookup())
    loaded = load_uv_lookup(first)
    write_uv_lookup(second, loaded)

    np.testing.assert_array_equal(loaded.uv_grid, _lookup().uv_grid)
    np.testing.assert_array_equal(loaded.visible, _lookup().visible)
    assert loaded.version == _lookup().version
    assert loaded.metadata == _lookup().metadata
    assert hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()


@pytest.mark.parametrize(
    ("grid", "visible", "match"),
    [
        (np.zeros((2, 2, 3, 2), dtype=np.float32), np.ones((3, 2, 3), dtype=bool), "three|view|shape"),
        (np.zeros((3, 2, 3, 2), dtype=np.float64), np.ones((3, 2, 3), dtype=bool), "float32|dtype"),
        (np.zeros((3, 2, 3, 2), dtype=np.float32), np.ones((3, 2, 2), dtype=bool), "mask|shape"),
        (np.full((3, 2, 3, 2), np.nan, dtype=np.float32), np.ones((3, 2, 3), dtype=bool), "finite|nan"),
        (np.full((3, 2, 3, 2), 1.01, dtype=np.float32), np.ones((3, 2, 3), dtype=bool), "range|normalized"),
    ],
)
def test_uv_lookup_rejects_bad_grid_shape_dtype_mask_or_coordinates(
    grid: np.ndarray,
    visible: np.ndarray,
    match: str,
) -> None:
    from perpetua.pipelines.shared.wardrobe_uv_lookup import (
        WardrobeUvLookup,
        validate_uv_lookup,
    )

    lookup = WardrobeUvLookup(
        version="bedlam-uv-lookup-v1",
        uv_grid=grid,
        visible=visible,
        metadata={"source_atlas_sha256": "a" * 64},
    )

    with pytest.raises(ValueError, match=match):
        validate_uv_lookup(lookup)


def test_uv_lookup_cache_module_does_not_depend_on_blender_smplx_or_cuda() -> None:
    import perpetua.pipelines.shared.wardrobe_uv_lookup as uv_lookup

    source = inspect.getsource(uv_lookup).lower()

    assert "bpy" not in source
    assert "blender" not in source
    assert "smplx" not in source
    assert "cuda" not in source


def test_orthographic_rasterizer_keeps_nearest_surface_and_interpolates_uvs() -> None:
    from perpetua.pipelines.shared.wardrobe_uv_rasterizer import (
        rasterize_orthographic_uvs,
    )

    vertices = np.array(
        [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=np.float32,
    )
    triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
    uv_corners = np.array(
        [
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        ],
        dtype=np.float32,
    )

    grid, visible = rasterize_orthographic_uvs(
        vertices,
        triangles,
        uv_corners,
        view="front",
        resolution=5,
    )

    assert visible.shape == (5, 5)
    assert visible[2, 2]
    np.testing.assert_allclose(grid[2, 2], [0.5, 0.5], atol=0.25)


def test_lookup_uvs_convert_from_bottom_left_to_grid_sample_coordinates() -> None:
    from perpetua.pipelines.shared.wardrobe_uv_sampling import (
        grid_sample_coordinates,
    )

    uv_grid = np.array([[[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]]], dtype=np.float32)

    coordinates = grid_sample_coordinates(uv_grid)

    np.testing.assert_allclose(
        coordinates,
        np.array([[[[-1.0, 1.0], [0.0, 0.0], [1.0, -1.0]]]], dtype=np.float32),
    )
