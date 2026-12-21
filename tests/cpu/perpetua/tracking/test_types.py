# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.types import (
    DescriptorKind,
    DescriptorTable,
    PointCategory,
    TrackingConfig,
)


def _table() -> DescriptorTable:
    return DescriptorTable(
        kinds=np.array([DescriptorKind.WORLD, DescriptorKind.BARYCENTRIC]),
        categories=np.array([PointCategory.SCENE, PointCategory.ACTOR]),
        object_names=np.array(["floor", "actor"]),
        positions=np.array([[1, 2, 3], [0, 0, 0]], dtype=float),
        face_indices=np.array([-1, 4]),
        triangle_vertices=np.array([[-1, -1, -1], [2, 3, 4]]),
        barycentric=np.array([[0, 0, 0], [0.2, 0.3, 0.5]], dtype=float),
        source_views=np.array([0, -1]),
        source_frames=np.array([1, 1]),
        source_pixels_xy=np.array([[12, 8], [-1, -1]], dtype=float),
    )


@pytest.mark.parametrize("camera_names", [("a",), ("a", "b"), ("a", "b", "c", "d")])
def test_tracking_config_scales_view_budget(camera_names: tuple[str, ...]) -> None:
    config = TrackingConfig(1, 18000, 30, camera_names)
    assert config.scene_points_per_view == 3584
    assert config.view_count == len(camera_names)
    assert config.maximum_point_count == 5120 * len(camera_names)
    assert config.frame_count == 18000


def test_tracking_config_rejects_empty_camera_list() -> None:
    with pytest.raises(ValueError, match="at least one"):
        TrackingConfig(1, 2, 30, ())


def test_tracking_config_rejects_duplicate_cameras() -> None:
    with pytest.raises(ValueError, match="unique"):
        TrackingConfig(1, 2, 30, ("a", "a"))


def test_tracking_config_requires_explicit_cuda_warp_backend() -> None:
    config = TrackingConfig(1, 2, 30, ("a",), backend="warp")
    assert config.device == "cuda:0"
    assert config.visibility_batch_frames == 32

    with pytest.raises(ValueError, match="CUDA"):
        TrackingConfig(1, 2, 30, ("a",), backend="warp", device="cpu")


def test_descriptor_round_trip(tmp_path) -> None:
    original = _table()
    path = tmp_path / "descriptors.npz"
    original.save(path, {"seed": 7})
    loaded, metadata = DescriptorTable.load(path)
    assert metadata == {"seed": 7}
    assert np.array_equal(loaded.object_names, original.object_names)
    assert np.allclose(loaded.barycentric, original.barycentric)


def test_descriptor_take_preserves_contract() -> None:
    selected = _table().take([1])
    assert len(selected) == 1
    assert selected.object_names.tolist() == ["actor"]
