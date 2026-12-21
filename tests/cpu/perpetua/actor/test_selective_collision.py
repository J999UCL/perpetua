# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from perpetua.pipelines.shared.kimodo import validation


def test_selection_converts_indices_and_combines_deterministic_reasons():
    plan = validation.select_exact_collision_frames(
        start_frame=7,
        clearance=[3.0, 1.0, 2.0, 1.0, 1.0],
        horizontal_reach=[0.0, 9.0, 9.0, 2.0, 3.0],
        support_relative_top=[0.0, 1.0, 8.0, 8.0, 3.0],
        broad_phase_risk=[False, False, False, False, True],
        route_waypoint_sample_indices=[0, 0, 2, 4],
        route_section_ids=["approach", "approach", "turn", "turn", "turn"],
    )

    assert plan.sample_indices == (0, 1, 2, 3, 4)
    assert plan.blender_frames == (7, 8, 9, 10, 11)
    assert validation.sample_index_to_blender_frame(0, start_frame=7) == 7
    assert validation.sample_index_to_blender_frame(4, start_frame=7) == 11
    assert validation.blender_frame_to_sample_index(7, start_frame=7) == 0
    assert validation.blender_frame_to_sample_index(11, start_frame=7) == 4

    reasons = {frame.sample_index: frame.reasons for frame in plan.frames}
    assert reasons[0] == (
        validation.ExactCollisionReason.ROUTE_ENDPOINT,
        validation.ExactCollisionReason.ROUTE_WAYPOINT,
    )
    assert reasons[1] == (
        validation.ExactCollisionReason.SECTION_MINIMUM_CLEARANCE,
        validation.ExactCollisionReason.MAXIMUM_HORIZONTAL_REACH,
    )
    assert reasons[2] == (
        validation.ExactCollisionReason.ROUTE_WAYPOINT,
        validation.ExactCollisionReason.MAXIMUM_SUPPORT_RELATIVE_TOP,
    )
    assert reasons[3] == (
        validation.ExactCollisionReason.SECTION_MINIMUM_CLEARANCE,
    )
    assert reasons[4] == (
        validation.ExactCollisionReason.ROUTE_ENDPOINT,
        validation.ExactCollisionReason.ROUTE_WAYPOINT,
        validation.ExactCollisionReason.BROAD_PHASE_OVERLAP,
    )


def test_half_open_boundaries_choose_earliest_section_minimum():
    plan = validation.select_exact_collision_frames(
        start_frame=1,
        clearance=[5.0, 2.0, 2.0, 7.0, 1.0, 1.0],
        horizontal_reach=[6.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        support_relative_top=[0.0, 0.0, 0.0, 9.0, 0.0, 0.0],
        broad_phase_risk=[False] * 6,
        route_section_boundaries=[0, 3, 6],
    )

    reasons = {frame.sample_index: frame.reasons for frame in plan.frames}
    assert validation.ExactCollisionReason.SECTION_MINIMUM_CLEARANCE in reasons[1]
    assert validation.ExactCollisionReason.SECTION_MINIMUM_CLEARANCE in reasons[4]
    assert 2 not in reasons
    assert validation.ExactCollisionReason.SECTION_MINIMUM_CLEARANCE not in reasons[5]


def test_every_broad_phase_risk_sample_is_selected_without_a_cap():
    sample_count = 17
    plan = validation.select_exact_collision_frames(
        start_frame=21,
        clearance=[1.0] * sample_count,
        horizontal_reach=[1.0] * sample_count,
        support_relative_top=[1.0] * sample_count,
        broad_phase_risk=[True] * sample_count,
    )

    assert plan.sample_indices == tuple(range(sample_count))
    assert plan.blender_frames == tuple(range(21, 21 + sample_count))
    assert all(
        validation.ExactCollisionReason.BROAD_PHASE_OVERLAP in frame.reasons
        for frame in plan.frames
    )


def test_validate_selected_actor_frames_executes_only_selected_frames():
    plan = validation.select_exact_collision_frames(
        start_frame=10,
        clearance=[5.0, 4.0, 3.0, 2.0, 1.0, 2.0, 3.0, 4.0],
        horizontal_reach=[0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        support_relative_top=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0],
        broad_phase_risk=[False, False, False, False, False, True, False, False],
        route_waypoint_sample_indices=[3],
    )
    calls = []
    expected = validation.ValidationResult()
    scene = object()

    def fake_validator(
        actor_objects,
        frames,
        environment_manager,
        max_penetration_depth,
        *,
        scene,
    ):
        calls.append(
            (
                actor_objects,
                tuple(frames),
                environment_manager,
                max_penetration_depth,
                scene,
            )
        )
        return expected

    result = validation.validate_selected_actor_frames(
        actor_objects=["actor"],
        selection=plan,
        environment_manager="environment",
        max_penetration_depth=0.02,
        scene=scene,
        validator=fake_validator,
    )

    assert result is expected
    assert calls == [
        (
            ["actor"],
            (10, 12, 13, 14, 15, 16, 17),
            "environment",
            0.02,
            scene,
        )
    ]
