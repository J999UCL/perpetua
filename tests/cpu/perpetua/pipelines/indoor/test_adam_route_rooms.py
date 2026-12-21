"""The Adam route has to say which rooms it visits.

Left empty, the camera stage rejected every non-primary actor with "requires every actor
to visit the primary actor's room": its multi-actor guard asks whether each actor's
`navigation_route.rooms` contains the primary's room, and `room_id not in ()` is true for
all of them. Four actors planned inside one room read as four strays.

It went unnoticed because the primary actor's room is resolved from a different field,
so single-actor camera runs pass either way.
"""

import numpy as np

from perpetua.pipelines.indoor.adam_contract import AdamActorRoutes

FRAMES = 8


def _routes(diagnostics: dict) -> AdamActorRoutes:
    points = np.stack(
        [
            np.linspace(0.0, 1.0, FRAMES),
            np.linspace(0.0, 0.5, FRAMES),
            np.full(FRAMES, 0.1),
        ],
        axis=-1,
    )
    return AdamActorRoutes(
        trajectories_world=np.repeat(points[None], 4, axis=0),
        clearance_metres=np.full((4, FRAMES), 0.8),
        layer=0,
        diagnostics=diagnostics,
    )


def _route(routes: AdamActorRoutes, index: int):
    return routes.actor_route(index)


def test_every_actor_reports_the_room_it_was_planned_in() -> None:
    routes = _routes({"planning_room_ids": ["living-room_0/0"]})

    for index in range(4):
        assert _route(routes, index).room_ids == ("living-room_0/0",)


def test_the_rooms_survive_serialisation() -> None:
    """The camera reads this off the actor recipe, not off the in-memory plan."""

    routes = _routes({"planning_room_ids": ["living-room_0/0"]})

    document = _route(routes, 0).to_document()

    assert document["rooms"] == ["living-room_0/0"]
    assert document["route_mode"] == "local"
    assert document["waypoint_frames"] == list(range(FRAMES))
    assert document["portals"] == []


def test_multiple_planning_rooms_are_all_reported() -> None:
    routes = _routes({"planning_room_ids": ["living-room_0/0", "kitchen_0/0"]})

    assert _route(routes, 0).room_ids == ("living-room_0/0", "kitchen_0/0")


def test_a_plan_without_planning_rooms_reports_none() -> None:
    """Diagnostics from before the key existed, and the explicit null case."""

    assert _route(_routes({}), 0).room_ids == ()
    assert _route(_routes({"planning_room_ids": None}), 0).room_ids == ()
