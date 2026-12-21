"""Tests for the reusable compact collision-frame selector."""

from perpetua.pipelines.shared.kimodo import validation


def test_actual_root_risk_selects_compact_and_outside_navigation_only():
    selector = getattr(validation, "select_compact_collision_frames", None)
    assert callable(selector), (
        "actor.validation must expose select_compact_collision_frames"
    )

    plan = selector(
        start_frame=11,
        clearance=[0.35, 0.90, 1.60, 0.55, 2.00],
        inside_navigation=[True, True, True, False, True],
        compact_clearance_threshold=0.70,
    )

    assert plan.sample_indices == (0, 3)
    assert plan.blender_frames == (11, 14)
