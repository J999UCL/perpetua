from pathlib import Path

from infinigen_examples.generation_hooks import (
    IndoorGenerationContext,
    IndoorGenerationHooks,
    IndoorRoomLayoutContext,
)


def test_indoor_generation_hook_is_noop():
    context = IndoorGenerationContext(
        output_folder=Path("output"),
        scene_seed=1,
        state=object(),
        solver=object(),
        terrain=object(),
        terrain_mesh=object(),
        camera_rigs=(),
        solved_rooms=(object(),),
        solved_room_ids=("living-room_0/0",),
        room_objects=(),
        nonroom_objects=(),
        rooms_split={},
    )

    assert context.solved_room_ids == ("living-room_0/0",)
    assert len(context.solved_rooms) == 1
    assert IndoorGenerationHooks().after_population(context) is None


def test_indoor_room_layout_hook_accepts_by_default():
    context = IndoorRoomLayoutContext(
        output_folder=Path("output"),
        scene_seed=1,
        attempt=0,
        state=object(),
        solver=object(),
        solved_rooms=(object(),),
        solved_room_ids=("kitchen_0/0",),
        validation_mode="multi",
        minimum_area_m2=40.0,
        minimum_expressive_fraction=0.2,
        expressive_clearance_m=1.25,
        minimum_expressive_square_side_m=0.0,
    )

    assert context.solved_room_ids == ("kitchen_0/0",)
    assert len(context.solved_rooms) == 1
    assert IndoorGenerationHooks().accept_room_layout(context)
