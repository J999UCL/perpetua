# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.render_data import (
    RenderLayout,
    RenderSequence,
    RenderView,
)


def _view(
    root,
    name: str,
    *,
    animated_intrinsics: bool = False,
    stacked_cameras: bool = False,
) -> None:
    directory = root / name
    directory.mkdir(parents=True)
    for frame in (1, 2):
        (directory / f"{frame:04d}.jpg").write_bytes(b"jpeg")
        np.save(directory / f"depth_{frame:04d}.npy", np.ones((2, 3), np.float32))
        np.save(directory / f"object_{frame:04d}.npy", np.ones((2, 3), np.uint32))
    k = np.repeat(np.eye(3)[None], 2, axis=0)
    k[:, 0, 2] = 1.5
    k[:, 1, 2] = 1.0
    if animated_intrinsics:
        k[1, 0, 0] = 2
    transforms = np.repeat(np.eye(4)[None], 2, axis=0)
    hw = np.array([[2, 3], [2, 3]])
    if stacked_cameras:
        np.savez(directory / "camera.npz", K=k, T=transforms, HW=hw)
    else:
        for index, frame in enumerate((1, 2)):
            np.savez(
                directory / f"camera_{frame:04d}.npz",
                K=k[index],
                T=transforms[index],
                HW=hw[index],
            )
    (directory / "object-index-table.json").write_text(
        json.dumps(["none", "floor"]), encoding="utf-8"
    )


@pytest.mark.parametrize("camera_names", [("a",), ("a", "b"), ("a", "b", "c", "d")])
def test_load_configured_view_sequence(tmp_path, camera_names: tuple[str, ...]) -> None:
    for name in camera_names:
        _view(tmp_path, name, stacked_cameras=True)
    sequence = RenderSequence.load(tmp_path, camera_names, (1, 2))
    assert len(sequence.views) == len(camera_names)
    assert sequence.views[0].object_id("floor") == 1
    assert sequence.views[0].load_depth(1).dtype == np.float32
    np.testing.assert_array_equal(
        sequence.views[0].intrinsics[:2, 2], np.array([1.0, 0.5])
    )


def test_load_rejects_empty_view_sequence(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        RenderSequence.load(tmp_path, (), (1, 2))


def test_load_explicit_per_frame_camera_sequence(tmp_path) -> None:
    _view(tmp_path, "a")
    view = RenderView.load(
        tmp_path,
        "a",
        (1, 2),
        RenderLayout(camera_mode="per_frame"),
    )
    assert view.camera_to_world.shape == (2, 4, 4)
    np.testing.assert_array_equal(view.intrinsics[:2, 2], np.array([1.0, 0.5]))


def test_stacked_mode_does_not_fall_back_to_per_frame_camera(tmp_path) -> None:
    _view(tmp_path, "a")
    with pytest.raises(FileNotFoundError, match="camera.npz"):
        RenderView.load(tmp_path, "a", (1, 2), RenderLayout())


def test_packaging_mode_does_not_require_object_maps_or_table(tmp_path) -> None:
    _view(tmp_path, "a", stacked_cameras=True)
    for path in (tmp_path / "a").glob("object_*.npy"):
        path.unlink()
    (tmp_path / "a" / "object-index-table.json").unlink()

    view = RenderView.load(
        tmp_path,
        "a",
        (1, 2),
        RenderLayout(),
        require_object_maps=False,
    )

    assert view.object_names == ()


def test_tracking_reader_does_not_require_or_enumerate_rgb(tmp_path) -> None:
    _view(tmp_path, "a", stacked_cameras=True)
    for path in (tmp_path / "a").glob("*.jpg"):
        path.unlink()
    view = RenderView.load(tmp_path, "a", (1, 2), RenderLayout())
    assert view.rgb_paths == ()
    packaged = RenderView.load(tmp_path, "a", (1, 2), RenderLayout(), include_rgb=True)
    assert packaged.rgb_paths == tuple(tmp_path / "a" / f"{frame:04d}.jpg" for frame in (1, 2))


def test_tracking_reader_opens_frame_files_only_when_requested(tmp_path) -> None:
    _view(tmp_path, "a", stacked_cameras=True)
    (tmp_path / "a" / "depth_0002.npy").unlink()
    view = RenderView.load(tmp_path, "a", (1, 2), RenderLayout())
    assert view.load_depth(1).shape == (2, 3)
    with pytest.raises(FileNotFoundError):
        view.load_depth(2)


def test_object_reader_keeps_unmapped_ids_for_per_point_visibility(tmp_path) -> None:
    _view(tmp_path, "a", stacked_cameras=True)
    objects = np.array([[1, 999, 1], [1, 1, 1]], np.uint32)
    np.save(tmp_path / "a" / "object_0001.npy", objects)
    view = RenderView.load(tmp_path, "a", (1, 2), RenderLayout())
    np.testing.assert_array_equal(view.load_object_ids(1), objects)


def test_layout_requires_explicit_frame_template() -> None:
    with pytest.raises(ValueError, match="frame format"):
        RenderLayout(rgb_template="rgb.jpg")
