import numpy as np
import pytest

from perpetua.pipelines.shared.contracts.render_package import (
    ActorSurfaceActor,
    ActorSurfaceArray,
    ActorSurfaceChunk,
    ActorSurfacePackage,
)
from perpetua.pipelines.shared.tracking.actor_surfaces import (
    ActorSurfaceSequence,
)
from perpetua.pipelines.shared.tracking.candidate_generation import (
    _world_descriptors,
)
from perpetua.pipelines.shared.tracking.types import (
    DescriptorKind,
    DescriptorTable,
    PointCategory,
)


def _surface_sequence(tmp_path):
    child_root = tmp_path / "actor_surfaces"
    child_root.mkdir(parents=True)
    vertices = np.asarray(
        [
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            [[1, 0, 0], [2, 0, 0], [1, 1, 0]],
        ],
        dtype=np.float32,
    )
    triangles = np.asarray([[0, 1, 2]], dtype=np.int32)
    vertices_path = child_root / "actor-vertices.npy"
    triangles_path = child_root / "actor-triangles.npy"
    np.save(vertices_path, vertices)
    np.save(triangles_path, triangles)
    manifest = child_root / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    package = ActorSurfacePackage(
        manifest_path=manifest,
        actors=(
            ActorSurfaceActor(
                actor_index=3,
                object_name="ActorMesh",
                vertex_count=3,
                triangle_count=1,
                topology_sha256="a" * 64,
                chunks=(
                    ActorSurfaceChunk(
                        start_frame=1,
                        end_frame=2,
                        vertices_world=ActorSurfaceArray(
                            vertices_path, "b" * 64, (2, 3, 3), "float32"
                        ),
                        triangles=ActorSurfaceArray(
                            triangles_path, "c" * 64, (1, 3), "int32"
                        ),
                    ),
                ),
            ),
        ),
        static_mesh_names=("Wall",),
    )
    return ActorSurfaceSequence(package)


def _world_descriptor(kind=DescriptorKind.WORLD):
    return DescriptorTable(
        kinds=np.asarray([kind], dtype=np.uint8),
        categories=np.asarray([PointCategory.SCENE], dtype=np.uint8),
        object_names=np.asarray(["Wall"]),
        positions=np.asarray([[4, 5, 6]], dtype=np.float64),
        face_indices=np.asarray([-1], dtype=np.int64),
        triangle_vertices=np.asarray([[-1, -1, -1]], dtype=np.int64),
        barycentric=np.zeros((1, 3), dtype=np.float64),
        source_views=np.asarray([0], dtype=np.int32),
        source_frames=np.asarray([1], dtype=np.int32),
        source_pixels_xy=np.asarray([[2, 3]], dtype=np.float64),
    )


def test_samples_and_evaluates_actor_surfaces_by_object_name(tmp_path):
    surfaces = _surface_sequence(tmp_path)
    actor = surfaces.sample(1, 8, 7)
    table = DescriptorTable(
        **{
            name: np.concatenate((getattr(_world_descriptor(), name), getattr(actor, name)))
            for name in DescriptorTable.__dataclass_fields__
        }
    )

    first, names = surfaces.evaluate(table, 1)
    second, _ = surfaces.evaluate(table, 2)

    np.testing.assert_array_equal(first[0], [4, 5, 6])
    np.testing.assert_allclose(
        second[1:] - first[1:], np.tile([1, 0, 0], (len(actor), 1))
    )
    assert names.tolist() == table.object_names.tolist()
    assert surfaces.static_mesh_names == {"Wall"}


def test_invalidates_non_actor_descriptor_that_is_not_world(tmp_path):
    surfaces = _surface_sequence(tmp_path)
    world, _ = surfaces.evaluate(_world_descriptor(DescriptorKind.OBJECT_LOCAL), 1)
    assert np.isnan(world).all()


def test_world_candidates_require_authenticated_static_object_name():
    candidates = _world_descriptors(
        np.asarray([[0, 0, 0]], dtype=np.float64),
        ("MovingProp",),
        0,
        1,
        np.asarray([[2, 3]], dtype=np.float64),
        frozenset({"Wall"}),
    )
    assert len(candidates) == 0


def test_empty_surface_package_preserves_static_tracks(tmp_path):
    surfaces = ActorSurfaceSequence(ActorSurfacePackage(tmp_path / "inputs.json", (), ("Wall",)))
    assert len(surfaces.sample(1, 10, 3)) == 0
    world, names = surfaces.evaluate(_world_descriptor(), 240)
    np.testing.assert_array_equal(world, [[4, 5, 6]])
    assert names.tolist() == ["Wall"]


def _with_static_point(actor):
    return DescriptorTable(
        **{
            name: np.concatenate((getattr(_world_descriptor(), name), getattr(actor, name)))
            for name in DescriptorTable.__dataclass_fields__
        }
    )


@pytest.mark.parametrize('missing', ['vertices', 'triangles', 'frame'])
def test_missing_actor_geometry_invalidates_actor_tracks_only(tmp_path, missing):
    surfaces = _surface_sequence(tmp_path)
    table = _with_static_point(surfaces.sample(1, 3, 7))
    surfaces._vertices.clear()
    surfaces._triangles.clear()
    frame = 1
    if missing == 'frame':
        frame = 3
    else:
        (tmp_path / 'actor_surfaces' / f'actor-{missing}.npy').unlink()

    world, names = surfaces.evaluate(table, frame)

    np.testing.assert_array_equal(world[0], [4, 5, 6])
    assert np.isnan(world[1:]).all()
    np.testing.assert_array_equal(names, table.object_names)


@pytest.mark.parametrize('fault', ['face_index', 'topology'])
def test_bad_attachment_invalidates_only_the_affected_track(tmp_path, fault):
    surfaces = _surface_sequence(tmp_path)
    table = _with_static_point(surfaces.sample(1, 3, 7))
    original_world, _ = surfaces.evaluate(table, 1)
    arrays = {
        name: np.array(getattr(table, name), copy=True)
        for name in DescriptorTable.__dataclass_fields__
    }
    if fault == 'face_index':
        arrays['face_indices'][1] = 999
    else:
        arrays['triangle_vertices'][1] = [2, 1, 0]
    damaged = DescriptorTable(**arrays)

    world, names = surfaces.evaluate(damaged, 1)

    assert np.isnan(world[1]).all()
    np.testing.assert_array_equal(world[[0, 2, 3]], original_world[[0, 2, 3]])
    np.testing.assert_array_equal(names, table.object_names)


def _install_meshes(monkeypatch, surfaces, meshes):
    monkeypatch.setattr(surfaces, 'actor_names', tuple(meshes))
    monkeypatch.setattr(surfaces, '_mesh', lambda name, frame: meshes[name])


@pytest.mark.parametrize('fault', ['nan_vertex', 'bad_vertex_index', 'zero_area'])
def test_actor_sampling_drops_bad_faces_and_preserves_original_attachment(tmp_path, monkeypatch, fault):
    surfaces = _surface_sequence(tmp_path)
    healthy_vertices, healthy_triangles = surfaces._mesh('ActorMesh', 1)
    vertices = np.asarray([[5, 5, 5], [0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    triangles = np.asarray([[0, 1, 2], [1, 2, 3]], np.int32)
    if fault == 'nan_vertex':
        vertices[0] = np.nan
    elif fault == 'bad_vertex_index':
        triangles[0, 0] = 99
    else:
        triangles[0] = [0, 0, 0]
    _install_meshes(monkeypatch, surfaces, {
        'ActorMesh': (vertices, triangles),
        'HealthyActor': (healthy_vertices + 10, healthy_triangles),
    })

    sampled = surfaces.sample(1, 30, 7)
    first_actor = sampled.object_names == 'ActorMesh'
    assert first_actor.any() and (~first_actor).any()
    assert (sampled.face_indices[first_actor] == 1).all()
    np.testing.assert_array_equal(sampled.triangle_vertices[first_actor],
                                  np.tile([1, 2, 3], (first_actor.sum(), 1)))
    world, _ = surfaces.evaluate(sampled, 1)
    assert np.isfinite(world).all()
    np.testing.assert_allclose(world[first_actor],
        np.einsum('ni,nij->nj', sampled.barycentric[first_actor],
                  vertices[triangles[sampled.face_indices[first_actor]]]))


def test_actor_sampling_returns_empty_when_no_faces_are_usable(tmp_path, monkeypatch):
    surfaces = _surface_sequence(tmp_path)
    _install_meshes(monkeypatch, surfaces, {
        'ActorMesh': (np.zeros((3, 3)), np.asarray([[0, 1, 2]], np.int32)),
    })
    assert len(surfaces.sample(1, 20, 7)) == 0


@pytest.mark.parametrize('fault', ['vertex_dtype', 'triangle_dtype'])
def test_bad_mesh_dtype_drops_that_actor_for_sampling_and_evaluation(tmp_path, monkeypatch, fault):
    surfaces = _surface_sequence(tmp_path)
    table = _with_static_point(surfaces.sample(1, 3, 7))
    vertices, triangles = surfaces._mesh('ActorMesh', 1)
    broken_vertices = vertices.astype(str) if fault == 'vertex_dtype' else vertices
    broken_triangles = triangles.astype(np.float32) if fault == 'triangle_dtype' else triangles
    _install_meshes(monkeypatch, surfaces, {
        'ActorMesh': (broken_vertices, broken_triangles),
        'HealthyActor': (vertices + 10, triangles),
    })

    sampled = surfaces.sample(1, 20, 7)
    assert (sampled.object_names == 'HealthyActor').all()
    world, _ = surfaces.evaluate(table, 1)
    np.testing.assert_array_equal(world[0], [4, 5, 6])
    assert np.isnan(world[1:]).all()


def test_healthy_sampling_preserves_existing_area_sampler_seed(tmp_path, monkeypatch):
    from perpetua.pipelines.shared.tracking.candidates import sample_triangle_surface

    surfaces = _surface_sequence(tmp_path)
    vertices, triangles = surfaces._mesh('ActorMesh', 1)
    _install_meshes(monkeypatch, surfaces, {
        'ActorMesh': (vertices, triangles),
        'HealthyActor': (vertices * 2 + 10, triangles),
    })
    faces, barycentric = sample_triangle_surface(
        np.concatenate((vertices, vertices * 2 + 10)),
        np.concatenate((triangles, triangles + len(vertices))), 30, seed=7,
    )

    sampled = surfaces.sample(1, 30, 7)
    np.testing.assert_array_equal(sampled.object_names, np.asarray(['ActorMesh', 'HealthyActor'])[faces])
    np.testing.assert_array_equal(sampled.face_indices, np.zeros(30))
    np.testing.assert_array_equal(sampled.triangle_vertices, np.tile([0, 1, 2], (30, 1)))
    np.testing.assert_array_equal(sampled.barycentric, barycentric)


def test_attachment_groups_and_topology_are_reused_across_frames(tmp_path):
    surfaces = _surface_sequence(tmp_path)
    table = _with_static_point(surfaces.sample(1, 8, 7))
    first_loaded = surfaces.load_frame(table, 1)
    groups = surfaces._groups
    attachments = tuple(surfaces._attachments.values())
    first, _ = surfaces.evaluate(table, 1, loaded=first_loaded)
    second_loaded = surfaces.load_frame(table, 2)
    second, _ = surfaces.evaluate(table, 2, loaded=second_loaded)
    assert surfaces._groups is groups
    assert all(a is b for a, b in zip(attachments, surfaces._attachments.values(), strict=True))
    np.testing.assert_allclose(second[1:] - first[1:], np.tile([1, 0, 0], (8, 1)))
    # The gathered arrays own RAM; interpolation does not read the source mmap.
    assert all(not isinstance(corners, np.memmap) for _, _, corners in second_loaded)


def test_switching_candidate_tables_rebuilds_groups_without_stale_indices(tmp_path):
    surfaces = _surface_sequence(tmp_path)
    actor = surfaces.sample(1, 8, 7)
    full = _with_static_point(actor)
    expected, _ = surfaces.evaluate(full, 2)
    # Candidate construction repeatedly evaluates different source subsets;
    # evaluation subsequently reuses this sequence for the full descriptor table.
    subsets = [_world_descriptor(), actor.take(np.array([7, 2, 0])),
               full.take(np.array([2, 0, 1, 8]))]
    for subset in subsets:
        surfaces.evaluate(subset, 1)
    actual, _ = surfaces.evaluate(full, 2)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[0], [4, 5, 6])
    assert sum(len(group[0]) for group in surfaces._groups.values()) == 8


def test_new_chunk_topology_is_checked_without_reusing_old_attachment(tmp_path):
    from dataclasses import replace

    surfaces = _surface_sequence(tmp_path)
    actor = surfaces.sample(1, 5, 7)
    table = _with_static_point(actor)
    first, _ = surfaces.evaluate(table, 1)
    original_actor = surfaces._actors['ActorMesh']
    original_chunk = original_actor.chunks[0]
    alternate = tmp_path / 'changed-triangles.npy'
    np.save(alternate, np.array([[2, 1, 0]], np.int32))
    new_chunk = replace(original_chunk, start_frame=2, end_frame=2,
                        triangles=replace(original_chunk.triangles, path=alternate))
    surfaces._actors = {'ActorMesh': replace(original_actor, chunks=(
        replace(original_chunk, end_frame=1), new_chunk))}
    second, _ = surfaces.evaluate(table, 2)
    np.testing.assert_array_equal(second[0], first[0])
    assert np.isfinite(first).all()
    assert np.isnan(second[1:]).all()
    assert len(surfaces._attachments) == 2
