from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from perpetua.pipelines.shared.render import postprocess, worker
from perpetua.pipelines.shared.render.metadata import (
    SCHEMA_VERSION as RENDER_SCHEMA_VERSION,
)
from perpetua.pipelines.shared.render.postprocess_protocol import (
    SCHEMA_VERSION as POSTPROCESS_SCHEMA_VERSION,
)


def test_postprocess_request_schema_is_independent_of_render_manifest() -> None:
    assert worker.POSTPROCESS_SCHEMA_VERSION == POSTPROCESS_SCHEMA_VERSION == 1
    assert POSTPROCESS_SCHEMA_VERSION != RENDER_SCHEMA_VERSION


def test_process_request_converts_and_removes_raw_exrs(
    monkeypatch,
    tmp_path: Path,
) -> None:
    camera_dir = tmp_path / "camera_0_0"
    camera_dir.mkdir()
    k = np.array([[[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]])
    t = np.eye(4)[None]
    hw = np.array([[2, 2]])
    np.savez(camera_dir / "camera.npz", K=k, T=t, HW=hw)
    depth_path = camera_dir / "depth_0001.exr"
    object_path = camera_dir / "object_0001.exr"
    depth_path.write_bytes(b"depth")
    object_path.write_bytes(b"object")

    def fake_load(path: Path) -> np.ndarray:
        if path.name.startswith("depth"):
            return np.full((2, 2), 2.0, dtype=np.float32)
        return np.array([[0.1, 1.1], [2.1, 3.1]], dtype=np.float32)

    monkeypatch.setattr(postprocess, "_load_single_channel", fake_load)
    request_path = worker._postprocess_request(
        SimpleNamespace(
            output_root=tmp_path,
            camera_names=("camera_0_0",),
            start_frame=1,
            end_frame=1,
            width=2,
            height=2,
            output_passes=("depth", "object_index"),
        ),
        {"camera_0_0": 100.0},
    )

    postprocess.process_request(request_path)

    depth = np.load(camera_dir / "depth_0001.npy")
    objects = np.load(camera_dir / "object_0001.npy")
    assert depth.shape == (2, 2) and depth.dtype == np.float32
    np.testing.assert_array_equal(depth, np.full((2, 2), 2.0, np.float32))
    np.testing.assert_array_equal(objects, np.array([[0, 1], [2, 3]], np.uint32))
    assert not depth_path.exists()
    assert not object_path.exists()
