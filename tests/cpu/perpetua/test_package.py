"""Media assembly stays separate from annotation generation and never decodes RGB."""

import json

import numpy as np
import pytest
from PIL import Image

from perpetua.pipelines.shared.package import package_dataset


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def annotation_package(tmp_path):
    root = tmp_path / "tracking"
    _json(root / "tracking_manifest.json", {
        "annotations": "annotations", "timeline": {"start_frame": 1, "end_frame": 2, "fps": 30},
        "camera_names": ["camera"], "points": 2, "source": {"render_root": "original"},
    })
    annotations = root / "annotations"
    (annotations / "0").mkdir(parents=True)
    np.save(annotations / "tracks_xyz.npy", np.array([[[0, 0, 5], [1, 0, 5]]] * 2, np.float32))
    np.save(annotations / "queries_xytv.npy", np.array([[1, .5, 0, 0], [3, .5, 1, 0]], np.float32))
    np.save(annotations / "0/intrinsics.npy", np.array([10, 10, 1, .5], np.float32))
    np.save(annotations / "0/extrinsics_w2c.npy", np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0))
    np.save(annotations / "0/visibility.npy", np.array([[True, False], [True, True]]))
    return root


@pytest.fixture
def media_inputs(tmp_path):
    inputs, render = tmp_path / "inputs", tmp_path / "render"
    _json(inputs / "tracking_inputs.json", {
        "schema_version": 1, "start_frame": 1, "end_frame": 2, "fps": 30,
        "camera_names": ["camera"], "actor_surfaces": None,
        "actor_mesh_names": ["Actor"], "actor_render_only_names": ["Hair"],
        "window_path": None, "source": {},
    })
    camera = inputs / "camera"
    camera.mkdir()
    (render / "camera").mkdir(parents=True)
    k = np.repeat(np.eye(3)[None], 2, axis=0)
    k[:, 0, 2], k[:, 1, 2] = 1.5, 1
    np.savez(camera / "camera.npz", K=k, T=np.repeat(np.eye(4)[None], 2, axis=0), HW=[[2, 3], [2, 3]])
    _json(camera / "object-index-table.json", ["none", "Wall", "Actor", "Hair"])
    for frame in (1, 2):
        np.save(camera / f"depth_{frame:04d}.npy", np.array([[5, 5, 5], [np.nan, -1, 0]], np.float32))
        np.save(camera / f"object_{frame:04d}.npy", np.array([[1, 2, 3], [0, 1, 2]], np.uint32))
        (render / "camera" / f"{frame:04d}.jpg").write_bytes(b"\xff\xd8" + bytes([frame]) + b"\xff\xd9")
    return inputs, render


def test_fresh_package_reads_each_compressed_jpeg_once_without_decoding(tmp_path, annotation_package, media_inputs, monkeypatch):
    inputs, render = media_inputs
    reads = []
    fromfile = np.fromfile

    def read_bytes(path, **kwargs):
        reads.append(path)
        return fromfile(path, **kwargs)

    monkeypatch.setattr(np, "fromfile", read_bytes)
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("packaging decoded RGB"))
    result = package_dataset(annotation_package, tmp_path / "dataset", inputs_root=inputs, render_root=render)
    assert reads == [render / "camera/0001.jpg", render / "camera/0002.jpg"]
    sequence = result / "sequence"
    payloads = np.load(sequence / "0/images_jpeg_bytes.npy", allow_pickle=True)
    assert [bytes(value) for value in payloads] == [path.read_bytes() for path in reads]
    np.testing.assert_array_equal(np.load(sequence / "0/depth.npy"), [[[5, 5, 5], [0, 0, 0]]] * 2)
    np.testing.assert_array_equal(np.load(sequence / "0/foreground_mask.npy"), [[[False, True, True], [False, False, True]]] * 2)
    for relative in ("tracks_xyz.npy", "queries_xytv.npy", "0/visibility.npy", "0/intrinsics.npy", "0/extrinsics_w2c.npy"):
        source = annotation_package / "annotations" / relative
        assert (sequence / relative).stat().st_ino == source.stat().st_ino
        np.testing.assert_array_equal(np.load(sequence / relative), np.load(source))
    manifest = json.loads((result / "dataset_manifest.json").read_text())
    assert manifest["format"] == "tapvid-3d"
    assert manifest["sequence"] == "sequence"


def test_existing_media_is_linked_without_loading_or_repacking(tmp_path, annotation_package, monkeypatch):
    media = tmp_path / "media"
    (media / "0").mkdir(parents=True)
    media_files = ("images_jpeg_bytes.npy", "depth.npy", "foreground_mask.npy")
    for name in media_files:
        np.save(media / "0" / name, np.ones((2, 2, 3), np.uint8))
    np.save(media / "0/visibility.npy", np.zeros((2, 2), bool))
    with monkeypatch.context() as patch:
        patch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("existing media loaded"))
        patch.setattr(np, "fromfile", lambda *args, **kwargs: pytest.fail("existing media repacked"))
        patch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("existing media decoded"))
        result = package_dataset(annotation_package, tmp_path / "dataset", media_root=media)
    for name in media_files:
        assert (result / "sequence/0" / name).stat().st_ino == (media / "0" / name).stat().st_ino
    np.testing.assert_array_equal(np.load(result / "sequence/0/visibility.npy"), [[True, False], [True, True]])
    with pytest.raises(FileExistsError):
        package_dataset(annotation_package, result, media_root=media)
