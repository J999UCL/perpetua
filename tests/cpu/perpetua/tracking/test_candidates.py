# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

import perpetua.pipelines.shared.tracking.candidates as candidates_module
from perpetua.pipelines.shared.tracking.candidates import (
    deduplicate_metric_points,
    metric_deduplication_indices,
    minute_anchor_frames,
    sample_triangle_surface,
    stable_valid_pixel_mask,
    stratified_sample_pixels,
)


def test_minute_anchor_frames_use_the_start_and_respect_the_half_open_stop() -> None:
    assert minute_anchor_frames(7, 3_607, fps=30.0).tolist() == [7, 1_807]
    assert minute_anchor_frames(7, 7, fps=30).shape == (0,)
    with pytest.raises(ValueError, match="fps must be positive"):
        minute_anchor_frames(7, 8, fps=0)


def test_anchor_interval_is_configurable() -> None:
    assert minute_anchor_frames(1, 302, fps=10, interval_seconds=10).tolist() == [
        1,
        101,
        201,
        301,
    ]


def test_fractional_fps_anchors_round_each_timestamp_without_drift() -> None:
    anchors = minute_anchor_frames(1, 5_400, fps=29.97, interval_seconds=10)

    assert anchors[:5].tolist() == [1, 301, 600, 900, 1200]


def test_stable_valid_pixel_mask_enforces_labels_neighborhoods_and_border() -> (
    None
):
    depth = np.full((7, 8), 4.0)
    labels = np.ones((7, 8), dtype=np.int64)
    depth[3, 4] = 4.6
    labels[2, 2] = 2
    depth[1, 6] = np.inf

    mask = stable_valid_pixel_mask(
        depth,
        labels,
        border=1,
    )

    expected = np.ones_like(mask)
    expected[[0, -1], :] = False
    expected[:, [0, -1]] = False
    expected[1:4, 1:4] = False
    expected[1:3, 5:7] = False
    assert np.array_equal(mask, expected)


@pytest.mark.parametrize("invalid_depth", [0.0, -1.0, np.nan, np.inf])
def test_stable_valid_pixel_mask_requires_positive_finite_camera_depth(
    invalid_depth,
) -> None:
    depth = np.ones((5, 5))
    labels = np.ones((5, 5), dtype=np.int64)
    depth[2, 2] = invalid_depth

    mask = stable_valid_pixel_mask(depth, labels)

    assert not mask.any()


@pytest.mark.parametrize("invalid_label", [0, -1])
def test_stable_valid_pixel_mask_requires_positive_labels(invalid_label: int) -> None:
    depth = np.ones((5, 5))
    labels = np.ones((5, 5), dtype=np.int64)
    labels[2, 2] = invalid_label

    mask = stable_valid_pixel_mask(depth, labels)

    assert not mask.any()


def test_stable_valid_pixel_mask_accepts_depth_gradients_on_one_object() -> None:
    rows, columns = np.mgrid[:5, :5]
    depth = 1.0 + 3.0 * rows + 2.0 * columns
    labels = np.ones((5, 5), dtype=np.int64)

    mask = stable_valid_pixel_mask(depth, labels)

    expected = np.ones_like(mask)
    expected[[0, -1], :] = False
    expected[:, [0, -1]] = False
    assert np.array_equal(mask, expected)


def test_stratified_pixel_sampling_is_seeded_valid_unique_and_spatial() -> None:
    mask = np.ones((8, 12), dtype=bool)
    mask[:2, :3] = False

    first = stratified_sample_pixels(mask, 6, seed=41)
    second = stratified_sample_pixels(mask, 6, seed=41)

    assert np.array_equal(first, second)
    assert len(np.unique(first, axis=0)) == 6
    assert np.all(mask[first[:, 0], first[:, 1]])
    assert set(first[:, 0] // 4) == {0, 1}
    assert set(first[:, 1] // 4) == {0, 1, 2}


def test_stratified_pixel_sampling_returns_all_valid_pixels_without_duplicates() -> (
    None
):
    mask = np.array([[False, True], [True, False]])

    pixels = stratified_sample_pixels(mask, 10, seed=3)

    assert pixels.tolist() == [[0, 1], [1, 0]]


def test_stratified_pixel_sampling_inspects_each_image_region_once(monkeypatch) -> None:
    mask = np.ones((64, 64), dtype=bool)
    inspected_elements = 0
    original_flatnonzero = np.flatnonzero

    def counted_flatnonzero(values):
        nonlocal inspected_elements
        inspected_elements += np.asarray(values).size
        return original_flatnonzero(values)

    monkeypatch.setattr(candidates_module.np, "flatnonzero", counted_flatnonzero)

    pixels = candidates_module.stratified_sample_pixels(mask, 256, seed=17)

    assert len(pixels) == 256
    assert inspected_elements <= 2 * mask.size


def test_triangle_surface_sampling_is_deterministic_area_weighted_and_barycentric() -> (
    None
):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
        ]
    )
    triangles = np.array([[0, 1, 2], [0, 3, 4]])

    first_faces, first_barycentric = sample_triangle_surface(
        vertices,
        triangles,
        4_000,
        seed=9,
    )
    second_faces, second_barycentric = sample_triangle_surface(
        vertices,
        triangles,
        4_000,
        seed=9,
    )

    assert np.array_equal(first_faces, second_faces)
    assert np.array_equal(first_barycentric, second_barycentric)
    assert np.mean(first_faces == 1) == pytest.approx(16 / 17, abs=0.02)
    assert np.all(first_barycentric >= 0.0)
    assert np.allclose(first_barycentric.sum(axis=1), 1.0)


def test_triangle_surface_sampling_never_selects_degenerate_faces() -> None:
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    triangles = np.array([[0, 0, 0], [0, 1, 2]])

    faces, _ = sample_triangle_surface(vertices, triangles, 100, seed=2)

    assert np.array_equal(np.unique(faces), [1])


def test_metric_deduplication_is_greedy_nontransitive_and_first_wins() -> None:
    points = np.array([[0.0, 0.0], [0.6, 0.0], [1.2, 0.0], [0.0, 0.0]])
    provenance = ["first", "bridge", "far", "late duplicate"]

    deduplicated, retained_provenance = deduplicate_metric_points(
        points,
        provenance,
        radius=0.7,
    )

    assert np.array_equal(deduplicated, points[[0, 2]])
    assert retained_provenance == ("first", "far")
    assert metric_deduplication_indices(points, radius=0.7).tolist() == [0, 2]


def test_metric_deduplication_radius_zero_removes_only_exact_duplicates() -> None:
    points = np.array([[1.0], [1.0], [np.nextafter(1.0, 2.0)]])

    indices = metric_deduplication_indices(points, radius=0.0)

    assert indices.tolist() == [0, 2]
