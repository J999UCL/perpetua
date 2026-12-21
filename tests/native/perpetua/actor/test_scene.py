# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pytest

from perpetua.pipelines.indoor.actor import scene_navigation as scene_module
from perpetua.pipelines.indoor.actor.navigation import NavigationConfig
from perpetua.pipelines.indoor.actor.navigation_sampling import SamplingBounds
from perpetua.pipelines.indoor.actor.scene import (
    InfinigenSceneAdapter,
    SceneAdaptationError,
    SceneCapability,
    adapt_infinigen_scene,
    load_solve_state_rug_object_names,
    load_tag_mapping,
)


@dataclass
class FakeAttributeValue:
    value: int


@dataclass
class FakeAttribute:
    values: tuple[int, ...]
    domain: str = "FACE"

    @property
    def data(self):
        return tuple(FakeAttributeValue(value) for value in self.values)


class FakeData:
    def __init__(self, attributes=(), **properties):
        self.attributes = dict(attributes)
        self._properties = properties

    def get(self, key):
        return self._properties.get(key)


@dataclass
class FakeCollection:
    name: str
    objects: list[FakeObject] = field(default_factory=list)
    hide_render: bool = False

    @property
    def all_objects(self):
        return self.objects


@dataclass
class FakeObject:
    name: str
    type: str = "MESH"
    data: FakeData = field(default_factory=FakeData)
    hide_render: bool = False
    parent: FakeObject | None = None
    users_collection: list[FakeCollection] = field(default_factory=list)
    properties: dict[str, object] = field(default_factory=dict)

    def get(self, key):
        return self.properties.get(key)


def put(collection: FakeCollection, *objects: FakeObject) -> None:
    for obj in objects:
        collection.objects.append(obj)
        obj.users_collection.append(collection)


def _indoor_adapter() -> InfinigenSceneAdapter:
    return InfinigenSceneAdapter(
        support_objects=(FakeObject("floor"),),
        obstacle_objects=(FakeObject("chair"),),
        support_semantic="support",
        support_collection="unique_assets:room_floor",
        capabilities=frozenset(
            {
                SceneCapability.NAVIGATION,
                SceneCapability.STATIC_COLLISION,
                SceneCapability.INDOOR_FLOORS,
            }
        ),
    )


def test_navigation_compiles_static_scene_once_and_reuses_exact_builds(
    monkeypatch,
):
    adapter = _indoor_adapter()
    adapter.enable_navigation_cache()
    compilation = object()
    compile_calls = 0
    build_calls: list[tuple[object, NavigationConfig, object, int]] = []

    def compile_scene(requested_adapter):
        nonlocal compile_calls
        assert requested_adapter is adapter
        compile_calls += 1
        return compilation

    def build_navigation(compiled, config, *, bounds, max_layers):
        build_calls.append((compiled, config, bounds, max_layers))
        return object()

    monkeypatch.setattr(scene_module, "_compile_navigation_scene", compile_scene)
    monkeypatch.setattr(
        scene_module,
        "_build_navigation_from_compilation",
        build_navigation,
    )

    config = NavigationConfig(cell_size=0.5, agent_radius=0.4)
    first = adapter.build_navigation(config, max_layers=4)
    repeated = adapter.build_navigation(config, max_layers=4)
    changed = adapter.build_navigation(
        NavigationConfig(cell_size=0.5, agent_radius=0.5),
        max_layers=4,
    )

    assert first is repeated
    assert changed is not first
    assert compile_calls == 1
    assert len(build_calls) == 2
    assert all(call[0] is compilation for call in build_calls)


def test_navigation_cache_keys_bounds_by_value_and_can_be_invalidated(monkeypatch):
    adapter = _indoor_adapter()
    adapter.enable_navigation_cache()
    compile_calls = 0
    build_calls = 0

    def compile_scene(_adapter):
        nonlocal compile_calls
        compile_calls += 1
        return object()

    def build_navigation(_compiled, _config, *, bounds, max_layers):
        nonlocal build_calls
        assert bounds is not None
        assert max_layers == 3
        build_calls += 1
        return object()

    monkeypatch.setattr(scene_module, "_compile_navigation_scene", compile_scene)
    monkeypatch.setattr(
        scene_module,
        "_build_navigation_from_compilation",
        build_navigation,
    )

    config = NavigationConfig()
    first_bounds = SamplingBounds(np.zeros(3), np.ones(3))
    equal_bounds = SamplingBounds(np.zeros(3), np.ones(3))
    first = adapter.build_navigation(config, bounds=first_bounds, max_layers=3)
    repeated = adapter.build_navigation(config, bounds=equal_bounds, max_layers=3)

    assert first is repeated
    assert compile_calls == 1
    assert build_calls == 1

    adapter.clear_navigation_cache()
    rebuilt = adapter.build_navigation(config, bounds=equal_bounds, max_layers=3)

    assert rebuilt is not first
    assert compile_calls == 2
    assert build_calls == 2


def test_navigation_cache_is_opt_in_and_bounded(monkeypatch):
    adapter = _indoor_adapter()
    compile_calls = 0

    def compile_scene(_adapter):
        nonlocal compile_calls
        compile_calls += 1
        return object()

    monkeypatch.setattr(scene_module, "_compile_navigation_scene", compile_scene)
    monkeypatch.setattr(
        scene_module,
        "_build_navigation_from_compilation",
        lambda *_args, **_kwargs: object(),
    )

    config = NavigationConfig(cell_size=0.5, agent_radius=0.4)
    first = adapter.build_navigation(config)
    second = adapter.build_navigation(config)
    assert first is not second
    assert compile_calls == 2

    adapter.enable_navigation_cache()
    builds = [
        adapter.build_navigation(
            NavigationConfig(cell_size=0.5, agent_radius=radius)
        )
        for radius in (0.3, 0.4, 0.5)
    ]
    assert len(adapter._navigation_cache.builds) == 2
    assert builds[-1] is adapter.build_navigation(
        NavigationConfig(cell_size=0.5, agent_radius=0.5)
    )
    compilation = adapter._navigation_cache.compilation
    adapter.enable_navigation_cache()
    assert adapter._navigation_cache.compilation is compilation
    assert builds[-1] is adapter.build_navigation(
        NavigationConfig(cell_size=0.5, agent_radius=0.5)
    )

    adapter.disable_navigation_cache()
    assert not adapter._navigation_cache.enabled
    assert adapter._navigation_cache.compilation is None
    assert not adapter._navigation_cache.builds


def test_static_scene_compilation_matches_navigation_behavior():
    import bpy
    import trimesh

    support_vertices = []
    support_faces = []
    for x_min, x_max, height in (
        (-2.0, -0.5, 0.0),
        (-2.0, -0.5, 1.0),
        (-0.5, 0.5, 0.0),
        (0.5, 2.0, 0.0),
    ):
        offset = len(support_vertices)
        support_vertices.extend(
            (
                (x_min, -1.0, height),
                (x_max, -1.0, height),
                (x_max, 1.0, height),
                (x_min, 1.0, height),
            )
        )
        support_faces.append(tuple(range(offset, offset + 4)))

    support_mesh = bpy.data.meshes.new("synthetic_navigation_support")
    support_mesh.from_pydata(support_vertices, (), support_faces)
    support = bpy.data.objects.new("synthetic_navigation_support", support_mesh)
    bpy.context.scene.collection.objects.link(support)

    obstacle_source = trimesh.creation.box(extents=(0.4, 0.4, 0.5))
    obstacle_source.apply_translation((1.5, 0.0, 0.25))
    obstacle_mesh = bpy.data.meshes.new("synthetic_navigation_obstacle")
    obstacle_mesh.from_pydata(
        obstacle_source.vertices.tolist(),
        (),
        obstacle_source.faces.tolist(),
    )
    obstacle = bpy.data.objects.new("synthetic_navigation_obstacle", obstacle_mesh)
    bpy.context.scene.collection.objects.link(obstacle)

    adapter = InfinigenSceneAdapter(
        support_objects=(support,),
        obstacle_objects=(obstacle,),
        support_semantic="support",
        support_collection="unique_assets:room_floor",
        capabilities=frozenset(
            {
                SceneCapability.NAVIGATION,
                SceneCapability.STATIC_COLLISION,
                SceneCapability.INDOOR_FLOORS,
            }
        ),
    )
    bounds = SamplingBounds(
        np.array((-1.5, 0.0, -0.25)),
        np.array((1.5, 0.1, 1.5)),
    )
    config = NavigationConfig(cell_size=1.5, minimum_headroom=0.5)

    adapter.enable_navigation_cache()
    build = adapter.build_navigation(config, bounds=bounds, max_layers=4)
    compilation = adapter._navigation_cache.compilation
    assert compilation is not None

    probe_size = np.array((0.2, 0.2, 0.2))
    assert compilation.obstacle_probe(np.array((1.5, 0.0, 0.25)), probe_size)
    probe_key = tuple(probe_size)
    probe_manager = compilation._probe_managers[probe_key]
    probe_manager_count = len(compilation._probe_managers)
    assert not compilation.obstacle_probe(np.array((-1.5, 0.0, 0.5)), probe_size)
    assert not compilation.obstacle_probe(np.array((0.0, 0.0, 0.05)), probe_size)
    assert compilation.obstacle_probe(np.array((1.5, 0.0, 0.25)), probe_size)
    assert compilation._probe_managers[probe_key] is probe_manager
    assert len(compilation._probe_managers) == probe_manager_count

    assert build.samples.heights[:, 0, 0] == pytest.approx((1.0, 0.0), abs=1e-6)
    assert build.samples.heights[0, 0, 1] == pytest.approx(0.0, abs=1e-6)
    assert build.samples.semantics[0, 0, 0] == frozenset({"support"})
    assert build.samples.blocked[0, 0, 2]

    assert build.support_height is not None
    assert build.support_height(-1.5, 0.0, 0.1) == pytest.approx(0.0)
    assert build.support_height(-1.5, 0.0, 0.9) == pytest.approx(1.0)
    assert build.support_height(0.0, 0.0, 0.1) == pytest.approx(0.0)
    assert build.support_height(1.5, 0.0, 0.1) == pytest.approx(0.0)


def test_indoor_adapter_discovers_floor_and_filters_obstacles():
    floors = FakeCollection("unique_assets:room_floor")
    ceilings = FakeCollection("unique_assets:room_ceiling")
    exteriors = FakeCollection("unique_assets:room_exterior")
    visible = FakeCollection("unique_assets:furniture")
    helpers = FakeCollection("placeholders:room_shells")
    floor = FakeObject("floor")
    ceiling = FakeObject("ceiling")
    exterior = FakeObject("exterior_shell")
    chair = FakeObject("chair")
    camera = FakeObject("camera", type="CAMERA")
    atmosphere = FakeObject(
        "atmosphere",
        properties={"semantic_tags": ["atmosphere"]},
    )
    proxy = FakeObject("proxy")
    hidden = FakeObject("hidden", hide_render=True)
    actor_root = FakeObject("actor", type="ARMATURE")
    actor_mesh = FakeObject("actor_mesh", parent=actor_root)
    put(floors, floor)
    put(ceilings, ceiling)
    put(exteriors, exterior)
    put(visible, chair, camera, atmosphere, hidden, actor_mesh)
    put(helpers, proxy)

    adapter = adapt_infinigen_scene(
        [
            floor,
            ceiling,
            exterior,
            chair,
            camera,
            atmosphere,
            proxy,
            hidden,
            actor_root,
            actor_mesh,
        ],
        [floors, ceilings, exteriors, visible, helpers],
        dynamic_objects=[actor_root],
    )

    assert isinstance(adapter, InfinigenSceneAdapter)
    assert adapter.support_objects == (floor,)
    assert adapter.obstacle_objects == (ceiling, chair)
    assert adapter.ceiling_objects == (ceiling,)
    assert adapter.capabilities == {
        SceneCapability.NAVIGATION,
        SceneCapability.STATIC_COLLISION,
        SceneCapability.INDOOR_FLOORS,
    }
    assert adapter.capability_names == {
        "navigation",
        "static-collision",
        "indoor-floor",
    }


def test_load_solve_state_rug_object_names_requires_both_explicit_tags(tmp_path):
    path = tmp_path / "solve_state.json"
    path.write_text(
        json.dumps(
            {
                "objs": {
                    "rug": {
                        "obj": "RugAsset",
                        "tags": [
                            "FromGenerator(RugFactory)",
                            "Semantics(no-collision)",
                        ],
                    },
                    "generator_only": {
                        "obj": "RugWithoutSemantic",
                        "tags": ["FromGenerator(RugFactory)"],
                    },
                    "semantic_only": {
                        "obj": "OtherNoCollisionAsset",
                        "tags": ["Semantics(no-collision)"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    assert load_solve_state_rug_object_names(path) == ("RugAsset",)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ([], "must contain a JSON object"),
        ({}, "must contain an 'objs' JSON object"),
        ({"objs": []}, "must contain an 'objs' JSON object"),
        ({"objs": {"rug": []}}, "entry 'rug' must be a JSON object"),
        (
            {"objs": {"rug": {"obj": "", "tags": []}}},
            "entry 'rug' has an invalid 'obj' name",
        ),
        (
            {"objs": {"rug": {"obj": "RugAsset", "tags": "rug"}}},
            "entry 'rug' must contain a 'tags' list",
        ),
        (
            {"objs": {"rug": {"obj": "RugAsset", "tags": [1]}}},
            "entry 'rug' contains an invalid tag",
        ),
        (
            {
                "objs": {
                    "rug_a": {"obj": "RugAsset", "tags": []},
                    "rug_b": {"obj": "RugAsset", "tags": []},
                }
            },
            "duplicate object name 'RugAsset'",
        ),
        (
            {
                "objs": {
                    "rug": {
                        "obj": "RugAsset",
                        "tags": ["Semantics(no-collision)", "Semantics(no-collision)"],
                    }
                }
            },
            "contains duplicate tag 'Semantics\\(no-collision\\)'",
        ),
    ],
)
def test_load_solve_state_rug_object_names_rejects_malformed_metadata(
    tmp_path,
    document,
    message,
):
    path = tmp_path / "solve_state.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_solve_state_rug_object_names(path)


def test_load_solve_state_rug_object_names_rejects_duplicate_json_keys(tmp_path):
    path = tmp_path / "solve_state.json"
    path.write_text(
        '{"objs": {"rug": {"obj": "RugA", "obj": "RugB", "tags": []}}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate key 'obj'"):
        load_solve_state_rug_object_names(path)


def test_adapter_excludes_only_explicitly_ignored_rug_object():
    floors = FakeCollection("unique_assets:room_floor")
    visible = FakeCollection("unique_assets:furniture")
    floor = FakeObject("floor")
    declared_rug = FakeObject("RugAsset")
    rug_like_name_only = FakeObject("another_rug")
    chair = FakeObject("chair")
    put(floors, floor)
    put(visible, declared_rug, rug_like_name_only, chair)

    adapter = adapt_infinigen_scene(
        [floor, declared_rug, rug_like_name_only, chair],
        [floors, visible],
        ignored_static_object_names=("RugAsset",),
    )

    assert adapter.obstacle_objects == (rug_like_name_only, chair)


def test_adapter_rejects_absent_ignored_static_object():
    floors = FakeCollection("unique_assets:room_floor")
    floor = FakeObject("floor")
    put(floors, floor)

    with pytest.raises(SceneAdaptationError, match="'MissingRug'.*absent"):
        adapt_infinigen_scene(
            [floor],
            [floors],
            ignored_static_object_names=("MissingRug",),
        )


def test_adapter_treats_objects_in_hidden_render_collection_as_visual_only():
    floors = FakeCollection("unique_assets:room_floor")
    visible = FakeCollection("unique_assets:furniture")
    hidden = FakeCollection("generated_assets", hide_render=True)
    floor = FakeObject("floor")
    chair = FakeObject("chair")
    hidden_proxy = FakeObject("hidden_proxy")
    put(floors, floor)
    put(visible, chair)
    put(hidden, hidden_proxy)

    adapter = adapt_infinigen_scene(
        [floor, chair, hidden_proxy],
        [floors, visible, hidden],
    )

    assert adapter.obstacle_objects == (chair,)


def test_adapter_ignores_terrain_backdrop():
    floors = FakeCollection("unique_assets:room_floor")
    terrain_collection = FakeCollection("terrain")
    furniture = FakeCollection("unique_assets:furniture")
    floor = FakeObject("floor")
    terrain = FakeObject(
        "terrain",
        data=FakeData(attributes=(("TAG_terrain", FakeAttribute((1,))),)),
    )
    chair = FakeObject("chair")
    put(floors, floor)
    put(terrain_collection, terrain)
    put(furniture, chair)

    adapter = adapt_infinigen_scene(
        [floor, terrain, chair],
        [floors, terrain_collection, furniture],
    )

    assert adapter.support_objects == (floor,)
    assert adapter.obstacle_objects == (chair,)


def test_adapter_rejects_scene_without_support_declaration():
    objects = [FakeObject("mesh")]

    with pytest.raises(SceneAdaptationError, match="no supported Infinigen floor"):
        adapt_infinigen_scene(objects, [])


def test_scene_capabilities_are_exposed_only_from_explicit_metadata():
    floors = FakeCollection("unique_assets:room_floor")
    stairs = FakeCollection("unique_assets:staircases")
    visible = FakeCollection("unique_assets")
    floor = FakeObject("floor")
    staircase = FakeObject("generated_staircase")
    seat = FakeObject("seat", properties={"semantic_tags": ["seating"]})
    ledge = FakeObject("ledge", properties={"semantic_tags": ["ledge"]})
    landing = FakeObject(
        "landing",
        properties={"semantic_tags": ["special-landing"]},
    )
    put(floors, floor)
    put(stairs, staircase)
    put(visible, seat, ledge, landing)

    adapter = adapt_infinigen_scene(
        [floor, staircase, seat, ledge, landing],
        [floors, stairs, visible],
    )

    assert adapter.capability_names == {
        "navigation",
        "static-collision",
        "indoor-floor",
        "interaction-furniture",
        "interaction-ledge",
        "interaction-special-landing",
        "interaction-stairs",
    }


def test_scene_does_not_invent_interaction_capabilities_from_object_names():
    floors = FakeCollection("unique_assets:room_floor")
    visible = FakeCollection("unique_assets")
    floor = FakeObject("floor")
    names_only = [
        FakeObject("chair"),
        FakeObject("stairs"),
        FakeObject("ledge"),
        FakeObject("landing"),
    ]
    put(floors, floor)
    put(visible, *names_only)

    adapter = adapt_infinigen_scene(
        [floor, *names_only],
        [floors, visible],
    )

    assert adapter.capability_names == {
        "navigation",
        "static-collision",
        "indoor-floor",
    }


@pytest.mark.parametrize(
    "payload, message",
    [
        ([], "JSON object"),
        ({"terrain": 0}, "positive integer"),
        ({"terrain": 1, "support": 1}, "duplicate value"),
    ],
)
def test_load_tag_mapping_rejects_malformed_files(tmp_path, payload, message):
    path = tmp_path / "MaskTag.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_tag_mapping(path)
