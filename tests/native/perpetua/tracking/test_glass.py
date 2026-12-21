import bpy
import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.glass import BlenderGlassOcclusion
from perpetua.pipelines.shared.tracking.prepare_glass import (
    extract_glass_geometry,
    write_glass_geometry,
)


@pytest.fixture
def pane():
    mesh = bpy.data.meshes.new("glass_test_mesh")
    mesh.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0),
                     (2, -1, 0), (4, -1, 0), (4, 1, 0), (2, 1, 0)], [],
                    [(0, 1, 2, 3), (4, 5, 6, 7)])
    glass = bpy.data.materials.new("shader_window_glass")
    frame = bpy.data.materials.new("glass_test_frame")
    mesh.materials.append(glass)
    mesh.materials.append(frame)
    mesh.polygons[1].material_index = 1
    obj = bpy.data.objects.new("glass_test_window", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location.z = 2
    yield obj
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    bpy.data.materials.remove(glass)
    bpy.data.materials.remove(frame)


def test_extracts_material_faces_with_world_transform_and_viewport_hidden(pane):
    pane.hide_viewport = True
    vertices, triangles, records = extract_glass_geometry()
    matching = [record for record in records if record["object"] == pane.name]
    assert len(matching) == 1 and matching[0]["triangles"] == 2
    assert len(triangles) == 2
    np.testing.assert_allclose(vertices[:, 2], 2)
    assert np.max(vertices[:, 0]) == 1
    assert pane.hide_viewport


def test_render_hidden_pane_is_not_extracted(pane):
    pane.hide_render = True
    _vertices, _triangles, records = extract_glass_geometry()
    assert not any(record["object"] == pane.name for record in records)


def test_blender_queries_do_not_block_actors_in_front_of_glass(pane, tmp_path):
    vertices, triangles, _records = extract_glass_geometry()
    path = tmp_path / "glass.npz"
    np.savez(path, vertices=vertices, triangles=triangles)
    occlusion = BlenderGlassOcclusion(path)
    points = np.array([[0, 0, 1], [0, 0, 2], [0, 0, 3], [3, 0, 3]], np.float32)
    np.testing.assert_array_equal(occlusion.blocked(points, np.zeros(3)), [False, True, True, False])


def test_animated_panes_are_rejected(pane):
    pane.keyframe_insert(data_path="location", frame=1)
    with pytest.raises(ValueError, match="animated window"):
        extract_glass_geometry()


def test_collection_instances_use_instance_world_transform(pane):
    collection = bpy.data.collections.new("glass_test_source")
    bpy.context.scene.collection.objects.unlink(pane)
    collection.objects.link(pane)
    instancer = bpy.data.objects.new("glass_test_instance", None)
    instancer.instance_type = "COLLECTION"
    instancer.instance_collection = collection
    instancer.location.x = 10
    bpy.context.scene.collection.objects.link(instancer)
    try:
        vertices, triangles, records = extract_glass_geometry()
        assert len(triangles) == 2
        np.testing.assert_allclose(vertices[:, 2], 2)
        assert np.min(vertices[:, 0]) == 9 and np.max(vertices[:, 0]) == 11
        assert records[0]["instance_owner"] == instancer.name
    finally:
        bpy.data.objects.remove(instancer, do_unlink=True)
        collection.objects.unlink(pane)
        bpy.context.scene.collection.objects.link(pane)
        bpy.data.collections.remove(collection)


def test_render_hidden_collection_is_not_extracted(pane):
    collection = bpy.data.collections.new("glass_test_hidden")
    bpy.context.scene.collection.children.link(collection)
    bpy.context.scene.collection.objects.unlink(pane)
    collection.objects.link(pane)
    collection.hide_render = True
    try:
        _vertices, _triangles, records = extract_glass_geometry()
        assert not any(record["object"] == pane.name for record in records)
    finally:
        collection.objects.unlink(pane)
        bpy.context.scene.collection.objects.link(pane)
        bpy.data.collections.remove(collection)


def test_write_geometry_uses_current_scene_and_refuses_overwrite(pane, tmp_path):
    output = tmp_path / "fresh" / "glass.npz"
    assert write_glass_geometry(output) == output
    with np.load(output, allow_pickle=False) as saved:
        assert saved["vertices"].dtype == np.float32
        assert saved["triangles"].dtype == np.int32
        assert saved["triangles"].shape == (2, 3)
    with pytest.raises(FileExistsError):
        write_glass_geometry(output)
