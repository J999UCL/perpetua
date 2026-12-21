# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from perpetua.pipelines.shared.kimodo import validation


def test_selected_collision_failures_keep_global_sample_indices():
    selection = validation.SelectiveCollisionPlan(
        start_frame=10,
        sample_count=30,
        frames=(
            validation.SelectedCollisionFrame(
                sample_index=4,
                blender_frame=14,
                reasons=(validation.ExactCollisionReason.ROUTE_WAYPOINT,),
            ),
            validation.SelectedCollisionFrame(
                sample_index=23,
                blender_frame=33,
                reasons=(validation.ExactCollisionReason.BROAD_PHASE_OVERLAP,),
            ),
        ),
    )

    def fake_validator(*args, **kwargs):
        return validation.ValidationResult(
            failures=(
                validation.ValidationFailure(
                    code=validation.FailureCode.PENETRATION_EXCEEDS_THRESHOLD,
                    message="collision",
                    sample_index=1,
                    frame=33,
                ),
            )
        )

    result = validation.validate_selected_actor_frames(
        actor_objects=["actor"],
        selection=selection,
        environment_manager="environment",
        max_penetration_depth=0.01,
        validator=fake_validator,
    )

    assert result.failures[0].sample_index == 23
    assert result.failures[0].frame == 33
