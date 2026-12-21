from __future__ import annotations

from types import SimpleNamespace

import pytest

from perpetua.pipelines.indoor.camera.sdf import _single_room


def _extracted(*, actor_room_ids, actor_navigation_rooms, furnished_room_ids=()):
    layout = SimpleNamespace(furnished_room_ids=furnished_room_ids)
    return SimpleNamespace(
        layout=layout,
        actor_room_ids=actor_room_ids,
        actor_navigation_rooms=actor_navigation_rooms,
    )


def test_single_room_accepts_a_lone_actor():
    extracted = _extracted(
        actor_room_ids=("living_room",),
        actor_navigation_rooms=(("living_room",),),
    )
    assert _single_room(extracted) == "living_room"


def test_single_room_accepts_other_actors_who_all_visit_the_primary_room():
    extracted = _extracted(
        actor_room_ids=("living_room",),
        actor_navigation_rooms=(("living_room", "hallway"), ("living_room",)),
    )
    assert _single_room(extracted) == "living_room"


def test_single_room_rejects_an_actor_who_never_visits_the_primary_room():
    extracted = _extracted(
        actor_room_ids=("living_room",),
        actor_navigation_rooms=(("living_room",), ("kitchen",)),
    )
    with pytest.raises(ValueError, match="every actor to visit"):
        _single_room(extracted)
