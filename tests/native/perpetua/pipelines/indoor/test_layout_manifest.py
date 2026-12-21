from types import SimpleNamespace

import numpy as np
from infinigen.core import tags as t
from infinigen.core.tags import Semantics
from shapely.geometry import Polygon

from perpetua.pipelines.indoor import layout_manifest


class _Object:
    def __init__(
        self,
        name: str,
        lower: tuple[float, float, float],
        upper: tuple[float, float, float],
        *,
        children=(),
        collections=(),
        rotation_z: float = 0.0,
    ):
        self.name = name
        self.bound_box = tuple(
            (x, y, z)
            for x in (lower[0], upper[0])
            for y in (lower[1], upper[1])
            for z in (lower[2], upper[2])
        )
        self.matrix_world = np.eye(4)
        self.children = tuple(children)
        self.users_collection = tuple(collections)
        self.rotation_euler = SimpleNamespace(z=rotation_z)


def _relation(target_name: str) -> SimpleNamespace:
    return SimpleNamespace(target_name=target_name)


def test_manifest_records_final_room_portal_and_door_metadata(monkeypatch):
    room_a = _Object("LivingRoom", (0.0, 0.0, 0.0), (4.0, 4.0, 3.0))
    room_b = _Object("Kitchen", (4.0, 0.0, 0.0), (8.0, 4.0, 3.0))
    door_leaf = _Object(
        "KitchenDoorLeaf",
        (3.9, 1.5, 0.0),
        (4.1, 2.5, 2.2),
        collections=(SimpleNamespace(name="unique_assets:doors"),),
        rotation_z=1.0,
    )
    portal = _Object(
        "KitchenDoorCutter",
        (3.9, 1.5, 0.0),
        (4.1, 2.5, 2.2),
        children=(door_leaf,),
    )
    sofa = _Object("Sofa", (0.5, 0.5, 0.0), (1.5, 1.0, 1.0))

    state = SimpleNamespace(
        objs={
            "room-a": SimpleNamespace(
                obj=room_a,
                tags={t.Semantics.Room},
                polygon=Polygon(((0, 0), (4, 0), (4, 4), (0, 4))),
                relations=(),
            ),
            "room-b": SimpleNamespace(
                obj=room_b,
                tags={t.Semantics.Room},
                polygon=Polygon(((4, 0), (8, 0), (8, 4), (4, 4))),
                relations=(),
            ),
            "portal-a-b": SimpleNamespace(
                obj=portal,
                tags={t.Semantics.Cutter, t.Semantics.Door},
                relations=(_relation("room-a"), _relation("room-b")),
            ),
            "sofa-a": SimpleNamespace(
                obj=sofa,
                tags={t.Semantics.Furniture},
                relations=(_relation("room-a"),),
            ),
        }
    )
    monkeypatch.setattr(
        layout_manifest,
        "room_type",
        lambda room_id: Semantics.LivingRoom
        if room_id == "room-a"
        else Semantics.Kitchen,
    )
    monkeypatch.setattr(layout_manifest, "room_level", lambda _room_id: 0)

    document = layout_manifest.build_indoor_layout_manifest(
        SimpleNamespace(
            state=state,
            scene_seed=17,
            solved_room_ids=("room-b", "room-a"),
        )
    )

    assert document["scene_seed"] == 17
    assert document["furnished_room_ids"] == ["room-a", "room-b"]
    assert [room["id"] for room in document["rooms"]] == ["room-a", "room-b"]
    assert document["rooms"][0]["area_m2"] == 16.0
    assert document["rooms"][0]["contents"] == {
        "object_count": 1,
        "tag_counts": {"furniture": 1},
    }
    assert document["portals"] == [
        {
            "id": "portal-a-b",
            "object_name": "KitchenDoorCutter",
            "connector_type": "door",
            "connection_kind": "doorway",
            "rooms": ["room-a", "room-b"],
            "bounds_min": [3.9, 1.5, 0.0],
            "bounds_max": [4.1, 2.5, 2.2],
            "center": [4.0, 2.0, 1.1],
            "width_m": 1.0,
            "height_m": 2.2,
            "door_leaves": [
                {
                    "object_name": "KitchenDoorLeaf",
                    "bounds_min": [3.9, 1.5, 0.0],
                    "bounds_max": [4.1, 2.5, 2.2],
                    "matrix_world": np.eye(4).tolist(),
                    "rotation_z_radians": 1.0,
                    "is_open": True,
                }
            ],
        }
    ]


def test_manifest_preserves_leafless_solver_door_portal(monkeypatch):
    room_a = _Object("LivingRoom", (0.0, 0.0, 0.0), (4.0, 4.0, 3.0))
    room_b = _Object("Kitchen", (4.0, 0.0, 0.0), (8.0, 4.0, 3.0))
    portal = _Object(
        "KitchenDoorCutter",
        (2.0, 1.25, 0.0),
        (6.0, 2.75, 2.2),
    )
    state = SimpleNamespace(
        objs={
            "room-a": SimpleNamespace(
                obj=room_a,
                tags={t.Semantics.Room},
                polygon=Polygon(((0, 0), (4, 0), (4, 4), (0, 4))),
                relations=(),
            ),
            "room-b": SimpleNamespace(
                obj=room_b,
                tags={t.Semantics.Room},
                polygon=Polygon(((4, 0), (8, 0), (8, 4), (4, 4))),
                relations=(),
            ),
            "door": SimpleNamespace(
                obj=portal,
                tags={t.Semantics.Cutter, t.Semantics.Open},
                relations=(_relation("room-a"), _relation("room-b")),
            ),
        }
    )
    monkeypatch.setattr(
        layout_manifest,
        "room_type",
        lambda room_id: Semantics.LivingRoom
        if room_id == "room-a"
        else Semantics.Kitchen,
    )
    monkeypatch.setattr(layout_manifest, "room_level", lambda _room_id: 0)

    document = layout_manifest.build_indoor_layout_manifest(
        SimpleNamespace(state=state, scene_seed=17, solved_room_ids=("room-a",))
    )

    assert document["furnished_room_ids"] == ["room-a"]
    assert document["portals"] == [
        {
            "id": "door",
            "object_name": "KitchenDoorCutter",
            "connector_type": "open",
            "connection_kind": "doorway",
            "rooms": ["room-a", "room-b"],
            "bounds_min": [2.0, 1.25, 0.0],
            "bounds_max": [6.0, 2.75, 2.2],
            "center": [4.0, 2.0, 1.1],
            "width_m": 1.5,
            "height_m": 2.2,
            "door_leaves": [],
        }
    ]


def test_manifest_uses_stable_id_after_room_object_is_replaced(monkeypatch):
    room = _Object("LivingRoom", (0.0, 0.0, 0.0), (4.0, 4.0, 3.0))
    replaced_room = _Object(
        "LivingRoom.meshed",
        (0.0, 0.0, 0.0),
        (4.0, 4.0, 3.0),
    )
    state = SimpleNamespace(
        objs={
            "room-a": SimpleNamespace(
                obj=replaced_room,
                tags={t.Semantics.Room},
                polygon=Polygon(((0, 0), (4, 0), (4, 4), (0, 4))),
                relations=(),
            )
        }
    )
    monkeypatch.setattr(
        layout_manifest,
        "room_type",
        lambda _room_id: Semantics.LivingRoom,
    )
    monkeypatch.setattr(layout_manifest, "room_level", lambda _room_id: 0)

    document = layout_manifest.build_indoor_layout_manifest(
        SimpleNamespace(
            state=state,
            scene_seed=17,
            solved_room_ids=("room-a",),
            solved_rooms=(room,),
        )
    )

    assert document["furnished_room_ids"] == ["room-a"]
    assert document["rooms"][0]["object_name"] == "LivingRoom.meshed"


def test_manifest_rejects_unknown_solved_room_id(monkeypatch):
    room = _Object("LivingRoom", (0.0, 0.0, 0.0), (4.0, 4.0, 3.0))
    state = SimpleNamespace(
        objs={
            "room-a": SimpleNamespace(
                obj=room,
                tags={t.Semantics.Room},
                polygon=Polygon(((0, 0), (4, 0), (4, 4), (0, 4))),
                relations=(),
            )
        }
    )
    monkeypatch.setattr(
        layout_manifest,
        "room_type",
        lambda _room_id: Semantics.LivingRoom,
    )
    monkeypatch.setattr(layout_manifest, "room_level", lambda _room_id: 0)

    with np.testing.assert_raises_regex(
        ValueError,
        "solved room IDs are not present in the final room state: "
        r"\['room-missing'\]",
    ):
        layout_manifest.build_indoor_layout_manifest(
            SimpleNamespace(
                state=state,
                scene_seed=17,
                solved_room_ids=("room-missing",),
            )
        )


def test_manifest_rejects_duplicate_solved_room_ids(monkeypatch):
    room = _Object("LivingRoom", (0.0, 0.0, 0.0), (4.0, 4.0, 3.0))
    state = SimpleNamespace(
        objs={
            "room-a": SimpleNamespace(
                obj=room,
                tags={t.Semantics.Room},
                polygon=Polygon(((0, 0), (4, 0), (4, 4), (0, 4))),
                relations=(),
            )
        }
    )
    monkeypatch.setattr(
        layout_manifest,
        "room_type",
        lambda _room_id: Semantics.LivingRoom,
    )
    monkeypatch.setattr(layout_manifest, "room_level", lambda _room_id: 0)

    with np.testing.assert_raises_regex(
        ValueError,
        "solved room IDs must not contain duplicates",
    ):
        layout_manifest.build_indoor_layout_manifest(
            SimpleNamespace(
                state=state,
                scene_seed=17,
                solved_room_ids=("room-a", "room-a"),
            )
        )
