import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from perpetua.pipelines.shared.render import actor_surfaces
from perpetua.pipelines.shared.tracking.inputs import (
    archive_tracking_inputs,
    load_tracking_inputs,
    prepare_actor_inputs,
    prepare_tracking_inputs,
)
from perpetua.pipelines.shared.tracking.render_data import RenderSequence


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def legacy(tmp_path):
    scene, render = tmp_path / "scene", tmp_path / "render"
    _json(scene / "scene_package.json", {
        "actor": {"recipe": {"path": "actor_recipe.json"}},
        "environment": {"artifacts": {"layout": {"path": "layout.json"}}},
    })
    _json(scene / "actor_recipe.json", {"actors": [
        {"actor": {"mesh_objects": ["Actor"], "render_only_objects": ["Hair"]}},
    ]})
    _json(scene / "layout.json", {"rooms": [], "portals": []})
    _json(render / "render_manifest.json", {
        "config": {"start_frame": 1, "end_frame": 2, "fps": 30, "camera_names": ["camera"]},
        "actor_surfaces": {"path": "actor_surfaces/manifest.json"},
    })
    _json(render / "actor_surfaces/manifest.json", {
        "static_mesh_names": ["Wall"],
        "chunks": [{"start_frame": 1, "end_frame": 2, "manifest": ".render-chunks/1/manifest.json"}],
    })
    _json(render / ".render-chunks/1/manifest.json", {"actors": [{
        "actor_index": 0, "object_name": "Actor", "vertex_count": 3, "triangle_count": 1,
        "vertices": "vertices.npy", "triangles": "triangles.npy",
    }]})
    np.save(render / ".render-chunks/1/vertices.npy", np.arange(18, dtype=np.float32).reshape(2, 3, 3))
    np.save(render / ".render-chunks/1/triangles.npy", np.array([[0, 1, 2]], np.int32))
    camera = render / "camera"
    camera.mkdir()
    k = np.repeat(np.eye(3)[None], 2, axis=0)
    k[:, 0, 0] = 237.234567890123
    k[:, 0, 2] = 1.5
    k[:, 1, 2] = 1
    np.savez(camera / "camera.npz", K=k, T=np.repeat(np.eye(4)[None], 2, axis=0), HW=[[2, 3], [2, 3]])
    _json(camera / "object-index-table.json", ["none", "Wall", "Actor", "Hair"])
    for frame in (1, 2):
        np.save(camera / f"depth_{frame:04d}.npy", np.ones((2, 3), np.float32))
        np.save(camera / f"object_{frame:04d}.npy", np.ones((2, 3), np.uint32))
        (camera / f"{frame:04d}.jpg").write_bytes(b"unused JPEG")
    return scene, render


@pytest.mark.parametrize("copy_files", [True, False])
def test_prepare_inputs_relocatable_and_only_tracking_data(tmp_path, legacy, copy_files):
    scene, render = legacy
    root = prepare_tracking_inputs(scene, render, tmp_path / "inputs", copy_files=copy_files)
    paths = list(root.rglob("*"))
    assert not any(path.suffix in {".jpg", ".blend"} for path in paths)
    assert not (root / "render_manifest.json").exists()
    assert not (root / "scene_package.json").exists()
    assert "sha256" not in (root / "tracking_inputs.json").read_text()
    source_camera, prepared_camera = render / "camera/camera.npz", root / "camera/camera.npz"
    assert source_camera.read_bytes() == prepared_camera.read_bytes()
    assert (source_camera.stat().st_ino == prepared_camera.stat().st_ino) is (not copy_files)
    archive_path = archive_tracking_inputs(root, tmp_path / "tracking-inputs.tar")
    with tarfile.open(archive_path) as archive:
        archive.extractall(tmp_path / "moved", filter="data")
    shutil.rmtree(scene)
    shutil.rmtree(render)
    shutil.rmtree(root)
    inputs = load_tracking_inputs(tmp_path / "moved")
    assert (inputs.start_frame, inputs.end_frame, inputs.fps) == (1, 2, 30)
    assert inputs.actor_mesh_names == ("Actor",)
    assert inputs.actor_render_only_names == ("Hair",)
    actor = inputs.actor_surfaces.actors[0]
    assert actor.chunks[0].vertices_world.path.is_relative_to(inputs.root)
    assert np.load(actor.chunks[0].vertices_world.path).shape == (2, 3, 3)
    with np.load(inputs.window_path) as windows:
        assert windows["corners"].shape == (0, 3)
    view = RenderSequence.load(inputs.root, inputs.camera_names, (1, 2)).views[0]
    assert view.intrinsics[0, 0] == 237.234567890123
    np.testing.assert_array_equal(view.intrinsics[:2, 2], [1, .5])
    assert view.rgb_paths == ()


def test_missing_actor_array_stays_available_for_track_removal(tmp_path, legacy):
    scene, render = legacy
    (render / ".render-chunks/1/vertices.npy").unlink()
    root = prepare_tracking_inputs(scene, render, tmp_path / "inputs")
    inputs = load_tracking_inputs(root)
    assert not inputs.actor_surfaces.actors[0].chunks[0].vertices_world.path.exists()
    assert (root / "camera/depth_0001.npy").exists()


def test_preparation_uses_supplied_copy_transport(tmp_path, legacy):
    copied = []

    def copy_file(source, destination):
        assert destination.parent.is_dir()
        copied.append(source.relative_to(legacy[1]).as_posix())
        destination.write_bytes(source.read_bytes())

    root = prepare_tracking_inputs(*legacy, tmp_path / "inputs", copy_file=copy_file, workers=2)
    assert len(copied) == 8
    assert "camera/depth_0001.npy" in copied
    assert ".render-chunks/1/vertices.npy" in copied
    assert not any(path.endswith(".jpg") for path in copied)
    np.testing.assert_array_equal(np.load(root / "camera/depth_0001.npy"), np.ones((2, 3)))


def test_missing_actor_from_copy_transport_is_dropped(tmp_path, legacy):
    def copy_file(source, destination):
        if source.name == "vertices.npy":
            raise FileNotFoundError(source)
        destination.write_bytes(source.read_bytes())

    root = prepare_tracking_inputs(*legacy, tmp_path / "inputs", copy_file=copy_file)
    actor = load_tracking_inputs(root).actor_surfaces.actors[0]
    assert not actor.chunks[0].vertices_world.path.exists()
    assert (root / "camera/depth_0001.npy").exists()


def test_load_inputs_does_not_open_arrays_or_check_the_original_source(tmp_path, legacy, monkeypatch):
    scene, render = legacy
    root = prepare_tracking_inputs(scene, render, tmp_path / "inputs")
    shutil.rmtree(scene)
    shutil.rmtree(render)
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("arrays opened during metadata loading"))
    assert load_tracking_inputs(root).actor_surfaces.actors[0].object_name == "Actor"


def test_preparation_does_not_overwrite_existing_inputs(tmp_path, legacy):
    scene, render = legacy
    root = prepare_tracking_inputs(scene, render, tmp_path / "inputs")
    with pytest.raises(FileExistsError):
        prepare_tracking_inputs(scene, render, root)


def _legacy_capture(legacy, monkeypatch, fail=None):
    scene, render = legacy
    document = json.loads((scene / "scene_package.json").read_text())
    document["scene"] = {"path": "scene.blend"}
    _json(scene / "scene_package.json", document)
    (scene / "scene.blend").write_bytes(b"saved scene")
    document = json.loads((render / "render_manifest.json").read_text())
    document.pop("actor_surfaces")
    _json(render / "render_manifest.json", document)
    _json(render / "render_preprocess.json", {"static_meshes": [{"name": "Wall"}]})
    state = {"frame": None, "opened": [], "calls": []}

    def open_scene(*, filepath, load_ui):
        path = Path(filepath)
        assert path != scene / "scene.blend"
        assert path.read_bytes() == b"saved scene"
        assert load_ui is False
        state["opened"].append(path)
        return {"FINISHED"}

    def evaluate(name, *, include_triangles):
        frame = state["frame"]
        state["calls"].append((name, frame, include_triangles))
        if fail is not None and fail(name, frame):
            raise RuntimeError("unusable actor")
        return SimpleNamespace(
            vertices_world=np.array([[frame, 0, 0], [frame, 1, 0], [frame, 0, 1]], np.float32),
            triangles=np.array([[0, 1, 2]], np.int32) if include_triangles else None,
        )

    monkeypatch.setitem(sys.modules, "bpy", SimpleNamespace(
        ops=SimpleNamespace(wm=SimpleNamespace(open_mainfile=open_scene)),
        context=SimpleNamespace(scene=SimpleNamespace(frame_set=lambda frame: state.update(frame=frame))),
    ))
    monkeypatch.setattr(actor_surfaces, "evaluate_actor_surface", evaluate)
    return state


def test_actor_evaluator_import_does_not_load_renderer_dependencies(tmp_path):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(actor_surfaces.__file__).resolve().parents[4])
    subprocess.run([
        sys.executable, "-c",
        "import sys\n"
        "from perpetua.pipelines.shared.render.actor_surfaces import evaluate_actor_surface\n"
        "assert callable(evaluate_actor_surface)\n"
        "assert 'perpetua.pipelines.shared.render.config' not in sys.modules\n"
        "assert 'perpetua.pipelines.shared.render.metadata' not in sys.modules\n"
        "assert not any(name.startswith('infinigen') for name in sys.modules)\n",
    ], cwd=tmp_path, env=environment, check=True, capture_output=True, text=True)


def test_explicit_legacy_capture_uses_local_scene_and_existing_evaluator(tmp_path, legacy, monkeypatch):
    state = _legacy_capture(legacy, monkeypatch)
    events = []
    root = prepare_tracking_inputs(*legacy, tmp_path / "inputs", capture_actor_surfaces=True,
                                   progress_callback=events.append)
    package = load_tracking_inputs(root).actor_surfaces
    actor = package.actors[0]
    assert actor.object_name == "Actor"
    assert package.static_mesh_names == ("Wall",)
    vertices = np.load(actor.chunks[0].vertices_world.path)
    assert vertices.dtype == np.float32
    np.testing.assert_array_equal(vertices[:, 0, 0], [1, 2])
    assert np.load(actor.chunks[0].triangles.path).dtype == np.int32
    assert state["calls"] == [("Actor", 1, True), ("Actor", 2, False)]
    assert not state["opened"][0].exists()
    assert not list(root.rglob("*.blend"))
    assert "sha256" not in (root / "tracking_inputs.json").read_text()
    assert not (root / ".render-chunks").exists()
    assert "saved actor surface chunk" in [event["phase"] for event in events]


@pytest.mark.parametrize("through_cli", [False, True])
def test_actor_only_preparation_updates_existing_inputs_without_copying(tmp_path, legacy, monkeypatch, through_cli):
    from perpetua.pipelines.shared.tracking.cli import main

    state = _legacy_capture(legacy, monkeypatch)
    root = prepare_tracking_inputs(*legacy, tmp_path / "inputs")
    before = json.loads((root / "tracking_inputs.json").read_text())
    inode = (root / "camera/depth_0001.npy").stat().st_ino
    shutil.rmtree(legacy[1] / "camera")
    assert state["calls"] == []
    if through_cli:
        assert main([
            "prepare-actor-surfaces", "--scene-package", str(legacy[0]),
            "--render-package", str(legacy[1]), "--inputs", str(root),
            "--telemetry-dir", str(tmp_path / "timing"),
        ]) == 0
    else:
        assert prepare_actor_inputs(*legacy, root) == root
    after = json.loads((root / "tracking_inputs.json").read_text())
    assert before["actor_surfaces"] is None
    assert after["actor_surfaces"]["actors"][0]["object_name"] == "Actor"
    after["actor_surfaces"] = None
    assert after == before
    assert (root / "camera/depth_0001.npy").stat().st_ino == inode


def test_legacy_capture_skips_one_unusable_actor(tmp_path, legacy, monkeypatch):
    _legacy_capture(legacy, monkeypatch, fail=lambda name, frame: name == "Broken")
    _json(legacy[0] / "actor_recipe.json", {"actors": [
        {"actor": {"mesh_objects": ["Broken"]}},
        {"actor": {"mesh_objects": ["Actor"]}},
    ]})
    root = prepare_tracking_inputs(*legacy, tmp_path / "inputs", capture_actor_surfaces=True)
    package = load_tracking_inputs(root).actor_surfaces
    assert [actor.object_name for actor in package.actors] == ["Actor"]
    assert package.actors[0].actor_index == 1


def test_failed_actor_chunk_stays_missing_for_track_removal(tmp_path, legacy, monkeypatch):
    _legacy_capture(legacy, monkeypatch, fail=lambda name, frame: frame == 2)
    root = prepare_tracking_inputs(*legacy, tmp_path / "inputs", capture_actor_surfaces=True)
    package = load_tracking_inputs(root).actor_surfaces
    assert not package.actors[0].chunks[0].vertices_world.path.exists()
    assert not package.actors[0].chunks[0].triangles.path.exists()


def test_legacy_capture_can_leave_a_static_only_package(tmp_path, legacy, monkeypatch):
    from perpetua.pipelines.shared.tracking.actor_surfaces import ActorSurfaceSequence

    _legacy_capture(legacy, monkeypatch, fail=lambda name, frame: True)
    root = prepare_tracking_inputs(*legacy, tmp_path / "inputs", capture_actor_surfaces=True)
    package = load_tracking_inputs(root).actor_surfaces
    assert package.actors == ()
    assert len(ActorSurfaceSequence(package).sample(1, 10, 3)) == 0
