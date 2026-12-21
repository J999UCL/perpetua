import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.visibility import (
    evaluate_visibility,
    project_visibility_points,
)
from perpetua.pipelines.shared.tracking.warp_visibility import (
    WarpTrackingVisibility,
)


@pytest.fixture(scope='module')
def warp_cuda():
    wp = pytest.importorskip('warp')
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip('NVIDIA Warp CUDA is unavailable')
    return wp


def _reference(points, k, w2c, expected_ids, depth, objects, abs_tol, rel_tol):
    result = np.zeros((*depth.shape[:2], points.shape[1]), dtype=bool)
    validity = np.zeros_like(result)
    for batch in range(len(points)):
        for view in range(len(k)):
            pixels, point_depth = project_visibility_points(points[batch], k[view], w2c[batch, view])
            result[batch, view], validity[batch, view] = evaluate_visibility(
                pixels, point_depth, expected_ids[view], depth[batch, view],
                objects[batch, view], depth_absolute_tolerance=abs_tol,
                depth_relative_tolerance=rel_tol,
            )
            validity[batch, view] &= np.isfinite(points[batch]).all(axis=1)
    return result, validity


def _evaluate(points, k, w2c, expected_ids, depth, objects, abs_tol=.005, rel_tol=.001):
    backend = WarpTrackingVisibility(k, w2c, expected_ids, depth.shape[-2:])
    try:
        visible, valid = backend.evaluate(
            points, depth, objects, frame_offset=0,
            depth_absolute_tolerance=abs_tol, depth_relative_tolerance=rel_tol,
        )
    finally:
        backend.close()
    reference, reference_valid = _reference(
        points, k, w2c, expected_ids, depth, objects, abs_tol, rel_tol,
    )
    np.testing.assert_array_equal(visible, reference)
    np.testing.assert_array_equal(valid, reference_valid)
    return visible, valid


def test_warp_visibility_matches_float32_reference_at_tolerance_boundary(warp_cuda):
    k = np.asarray([[[2, 0, 2], [0, 2, 2], [0, 0, 1]]], dtype=np.float32)
    w2c = np.eye(4, dtype=np.float32)[None, None]
    tolerance = np.float32(.007)
    limit = np.float32(2) + tolerance
    points = np.asarray([[[0, 0, np.nextafter(limit, np.float32(-np.inf))],
                          [0, 0, limit],
                          [0, 0, np.nextafter(limit, np.float32(np.inf))],
                          [0, 0, -1]]], dtype=np.float32)
    visible, valid = _evaluate(points, k, w2c, np.ones((1, 4), dtype=np.uint32),
                               np.full((1, 1, 5, 5), 2, dtype=np.float32),
                               np.ones((1, 1, 5, 5), dtype=np.uint32), tolerance, 0)
    assert visible.tolist() == [[[True, True, False, False]]]
    assert valid.all()


def test_warp_subpixel_surfaces_and_occlusion_in_random_batches(warp_cuda):
    rng = np.random.default_rng(19)
    batch_count, view_count, point_count = 3, 2, 37
    height, width = 9, 11
    rows, columns = np.mgrid[:height, :width]
    plane = (1 / (.1 + .002 * columns - .001 * rows)).astype(np.float32)
    xy = rng.uniform([1.1, 1.1], [width-2.1, height-2.1],
                     size=(batch_count, point_count, 2)).astype(np.float32)
    z = (1 / (.1 + .002 * xy[..., 0] - .001 * xy[..., 1])).astype(np.float32)
    points = np.stack(((xy[..., 0]-5)*z/4, (xy[..., 1]-4)*z/4, z), axis=-1)
    points[:, 1::3] *= np.float32(1.1)  # Behind the same object's surface.
    points[:, 2::3] *= np.float32(.9)   # In front: no depth occlusion.
    k = np.broadcast_to(np.asarray([[4, 0, 5], [0, 4, 4], [0, 0, 1]],
                                  dtype=np.float32), (view_count, 3, 3)).copy()
    w2c = np.broadcast_to(np.eye(4, dtype=np.float32),
                          (batch_count, view_count, 4, 4)).copy()
    depth = np.broadcast_to(plane, (batch_count, view_count, height, width)).copy()
    objects = np.ones(depth.shape, dtype=np.uint32)
    visible, valid = _evaluate(points, k, w2c, np.ones((view_count, point_count), np.uint32),
                               depth, objects)
    assert visible[:, :, ::3].all()
    assert not visible[:, :, 1::3].any()
    assert visible[:, :, 2::3].all()
    assert valid.all()


@pytest.mark.parametrize('surface', ['step', 'mixed_id', 'invalid', 'curved'])
def test_warp_accepts_one_supporting_pixel_without_planar_fit(warp_cuda, surface):
    k = np.asarray([[[2, 0, 2], [0, 2, 2], [0, 0, 1]]], dtype=np.float32)
    w2c = np.eye(4, dtype=np.float32)[None, None]
    points = np.asarray([[[0, 0, 2]]], dtype=np.float32)
    depth = np.full((1, 1, 5, 5), 2, dtype=np.float32)
    objects = np.ones(depth.shape, dtype=np.uint32)
    if surface == 'step':
        depth[..., :3] = 1
    elif surface == 'mixed_id':
        objects[:] = 2
        objects[0, 0, 3, 3] = 1
    elif surface == 'invalid':
        depth[:] = np.nan
        depth[0, 0, 3, 3] = 2
    elif surface == 'curved':
        rows, columns = np.mgrid[-2:3, -2:3]
        depth[0, 0] += .02 * (rows**2 + columns**2)
    visible, valid = _evaluate(points, k, w2c, np.ones((1, 1), np.uint32), depth, objects)
    assert visible.all() and valid.all()


def test_warp_requires_identity_and_depth_from_same_pixel(warp_cuda):
    k = np.eye(3, dtype=np.float32)[None]
    w2c = np.eye(4, dtype=np.float32)[None, None]
    points = np.asarray([[[4.5, 5.5, 2]]], dtype=np.float32)
    depth = np.full((1, 1, 5, 5), 3, dtype=np.float32)
    objects = np.full(depth.shape, 2, dtype=np.uint32)
    depth[0, 0, 2, 2] = 1
    objects[0, 0, 2, 2] = 1
    visible, valid = _evaluate(points, k, w2c, np.ones((1, 1), np.uint32), depth, objects)
    assert not visible.any() and valid.all()


def test_warp_uses_clipped_neighbors_at_image_border(warp_cuda):
    k = np.eye(3, dtype=np.float32)[None]
    w2c = np.eye(4, dtype=np.float32)[None, None]
    points = np.asarray([[[-1, 2, 2], [0, 2, 2], [2, 2, 2], [8, 2, 2],
                          [9, 2, 2]]], dtype=np.float32)
    visible, valid = _evaluate(points, k, w2c, np.ones((1, 5), np.uint32),
                               np.full((1, 1, 5, 5), 2, np.float32),
                               np.ones((1, 1, 5, 5), np.uint32))
    assert visible.tolist() == [[[True, True, True, True, False]]]
    assert valid.all()


def test_warp_reports_invalid_tracks_separately(warp_cuda):
    k = np.eye(3, dtype=np.float32)[None]
    w2c = np.eye(4, dtype=np.float32)[None, None]
    points = np.asarray([[[2, 2, 2], [2, 2, -1], [0, 0, 0],
                          [np.nan, 2, 2], [20, 2, 2], [2, 2, 2]]], dtype=np.float32)
    expected_ids = np.asarray([[1, 1, 1, 1, 1, 0]], dtype=np.uint32)
    visible, valid = _evaluate(points, k, w2c, expected_ids,
                               np.full((1, 1, 5, 5), np.nan, np.float32),
                               np.ones((1, 1, 5, 5), np.uint32))
    assert not visible.any()
    assert valid.tolist() == [[[False, True, True, False, True, False]]]


def test_warp_projection_selects_same_four_pixels_as_numpy_at_integer_boundary(warp_cuda):
    k = np.asarray([[[300, 0, 255.5], [0, 300, 143.5], [0, 0, 1]]], np.float32)
    w2c = np.eye(4, dtype=np.float32)[None, None]
    points = np.asarray([[[12.487302780151367, -1.2704204320907593,
                           18.59151840209961]]], np.float32)
    depth = np.full((1, 1, 288, 512), 20, np.float32)
    objects = np.full(depth.shape, 2, np.uint32)
    objects[0, 0, 122, 457] = 1
    visible, valid = _evaluate(points, k, w2c, np.ones((1, 1), np.uint32), depth, objects)
    assert visible.all() and valid.all()


def test_buffers_are_reused_for_short_final_batch(warp_cuda):
    k = np.eye(3, dtype=np.float32)[None]
    w2c = np.broadcast_to(np.eye(4, dtype=np.float32), (3, 1, 4, 4)).copy()
    backend = WarpTrackingVisibility(k, w2c, np.ones((1, 2), np.uint32), (5, 5), batch_capacity=2)
    buffer_id = backend.positions_device.ptr
    try:
        for offset, count in ((0, 2), (2, 1)):
            backend.host_positions[:count] = [[[2, 2, 2], [2, 2, 4]]]
            backend.host_depth[:count] = 2
            backend.host_objects[:count] = 1
            visible, valid = backend.evaluate(
                backend.host_positions[:count], backend.host_depth[:count], backend.host_objects[:count],
                frame_offset=offset, depth_absolute_tolerance=.005, depth_relative_tolerance=.001,
            )
            np.testing.assert_array_equal(visible, np.tile([True, False], (count, 1, 1)))
            assert valid.all()
            assert backend.positions_device.ptr == buffer_id
            assert set(backend.last_timings) == {"gpu_upload", "gpu_execution", "gpu_readback"}
    finally:
        backend.close()
