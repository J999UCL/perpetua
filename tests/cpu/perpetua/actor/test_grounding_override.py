from pathlib import Path

from perpetua.pipelines.shared.kimodo import smplx
from tests.cpu.perpetua.actor.test_smplx import (
    _config,
    _fake_bpy,
    _foot_heights,
    _frame_profile,
    _save_scene,
)


def test_grounding_override_is_applied_without_sampling_feet(tmp_path: Path) -> None:
    config = _config(tmp_path, grounding_offset_override=0.375)
    bpy_module, _operator = _fake_bpy(config.source_scene)
    foot_height_calls = []

    def sample_foot_heights(*args):
        foot_height_calls.append(args)
        return _foot_heights(*args)

    result = smplx.assemble_smplx_animation(
        config,
        bpy_module=bpy_module,
        frame_profile_sampler=_frame_profile,
        foot_height_sampler=sample_foot_heights,
        keyframe_sampler=lambda _armature: (1, 2, 3, 4),
        scene_saver=_save_scene,
    )

    assert foot_height_calls == []
    assert result.grounding_offset == 0.375
    assert result.armature.location.z == 0.375
    assert result.armature.location.z_assignments == [0.375]
