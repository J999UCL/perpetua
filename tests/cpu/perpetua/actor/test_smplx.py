# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from perpetua.pipelines.shared.kimodo import smplx


def _blend(path: Path) -> Path:
    path.write_bytes(b"BLENDER-v300-test")
    return path


def _amass(
    path: Path, *, frames: int = 4, fps: int = 30, poses=None, trans=None
) -> Path:
    poses = (
        np.zeros((frames, 165), dtype=np.float32)
        if poses is None
        else np.asarray(poses, dtype=np.float32)
    )
    trans = (
        np.zeros((frames, 3), dtype=np.float32)
        if trans is None
        else np.asarray(trans, dtype=np.float32)
    )
    np.savez(
        path,
        trans=trans,
        gender=np.array("neutral"),
        mocap_frame_rate=np.array(fps),
        betas=np.zeros(10, dtype=np.float32),
        poses=poses,
    )
    return path


def _config(tmp_path: Path, **changes):
    values = {
        "source_scene": _blend(tmp_path / "source.blend"),
        "output_scene": tmp_path / "output.blend",
        "animation_npz": _amass(tmp_path / "motion.npz"),
        "model_file": _blend(tmp_path / "smplx_model.blend"),
        "expected_frame_count": 4,
        "foot_vertex_indices": (1, 2, 3),
        "support_height": 0.25,
    }
    values.update(changes)
    return smplx.SMPLXAssemblyConfig(**values)


def _topology(digest="stable"):
    return smplx.TopologySignature(10, 12, 6, digest)


class _TrackedLocation:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self._x = float(x)
        self._y = float(y)
        self._z = float(z)
        self.x_assignments = []
        self.y_assignments = []
        self.z_assignments = []

    @property
    def x(self):
        return self._x

    @x.setter
    def x(self, value):
        self._x = float(value)
        self.x_assignments.append(self._x)

    @property
    def y(self):
        return self._y

    @y.setter
    def y(self, value):
        self._y = float(value)
        self.y_assignments.append(self._y)

    @property
    def z(self):
        return self._z

    @z.setter
    def z(self, value):
        self._z = float(value)
        self.z_assignments.append(self._z)


class _Operator:
    def __init__(
        self,
        bpy_module,
        *,
        result=frozenset({"FINISHED"}),
        pose_quaternion=(1.0, 0.0, 0.0, 0.0),
        pelvis_local_by_frame=None,
    ):
        self.bpy_module = bpy_module
        self.result = set(result)
        self.pose_quaternion = tuple(pose_quaternion)
        self.pelvis_local_by_frame = pelvis_local_by_frame or {}
        self.calls = []

    def poll(self):
        return True

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        armature = SimpleNamespace(
            name="SMPLX-neutral_motion",
            type="ARMATURE",
            location=_TrackedLocation(),
            pose=SimpleNamespace(
                bones={
                    name: SimpleNamespace(
                        name=name,
                        rotation_quaternion=self.pose_quaternion,
                    )
                    for name in smplx.SMPLX_AMASS_JOINT_NAMES
                }
            ),
        )

        def evaluated_get(_depsgraph):
            frame = self.bpy_module.context.scene.current_frame
            pelvis_local = self.pelvis_local_by_frame.get(frame, (0.0, 0.0, 0.7))
            return SimpleNamespace(
                matrix_world=_LocationMatrix(armature.location),
                pose=SimpleNamespace(
                    bones={
                        "pelvis": SimpleNamespace(
                            head=SimpleNamespace(
                                x=float(pelvis_local[0]),
                                y=float(pelvis_local[1]),
                                z=float(pelvis_local[2]),
                            )
                        )
                    }
                ),
            )

        armature.evaluated_get = evaluated_get
        mesh = SimpleNamespace(name="SMPLX-mesh-neutral", type="MESH", parent=armature)
        self.bpy_module.data.objects.extend((armature, mesh))
        return self.result


def _fake_bpy(source_scene: Path, *, pelvis_local_by_frame=None):
    scene = SimpleNamespace(
        render=SimpleNamespace(fps=24, fps_base=1.001),
        frame_start=9,
        frame_end=10,
        current_frame=None,
    )
    scene.frame_set = lambda frame: setattr(scene, "current_frame", frame)
    bpy_module = SimpleNamespace(
        data=SimpleNamespace(filepath=str(source_scene), objects=[]),
        context=SimpleNamespace(
            scene=scene,
            window_manager=SimpleNamespace(
                smplx_tool=SimpleNamespace(smplx_uv=None),
            ),
            view_layer=SimpleNamespace(
                objects=SimpleNamespace(active=None),
                update=lambda: None,
            ),
        ),
    )
    bpy_module.context.evaluated_depsgraph_get = lambda: object()
    operator = _Operator(bpy_module, pelvis_local_by_frame=pelvis_local_by_frame)
    bpy_module.ops = SimpleNamespace(
        object=SimpleNamespace(smplx_add_animation=operator),
        wm=SimpleNamespace(),
    )
    return bpy_module, operator


def _save_scene(path, bpy_module):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"BLENDER-v300-derived")
    bpy_module.data.filepath = str(path)


def _foot_heights(mesh, _indices, _frame, _bpy_module):
    base = np.array([-0.20, -0.19, -0.18])
    return tuple(base + mesh.parent.location.z)


def _frame_profile(_mesh, _armature, frame, support_height, _bpy_module):
    return smplx.SMPLXFrameProfile(
        frame=frame,
        topology=_topology(),
        root_world=(0.0, 0.0, 0.7),
        horizontal_radius=0.6,
        support_relative_top=1.3 - support_height,
    )


def test_pose_clip_append_uses_segment_offset_and_ignores_object_curves():
    class Point:
        def __init__(self, frame, value):
            self.co = SimpleNamespace(x=frame, y=value)
            self.handle_left = SimpleNamespace(x=frame - 0.25, y=value)
            self.handle_right = SimpleNamespace(x=frame + 0.25, y=value)
            self.interpolation = "BEZIER"
            self.easing = "AUTO"
            self.handle_left_type = "AUTO"
            self.handle_right_type = "AUTO"

    class Points(list):
        def insert(self, frame, value, *, options):
            assert options == {"FAST"}
            point = Point(frame, value)
            self.append(point)
            return point

    class Curve:
        def __init__(self, data_path, points):
            self.data_path = data_path
            self.array_index = 0
            self.keyframe_points = Points(points)
            self.updated = False

        def update(self):
            self.updated = True

    source_pose = Curve('pose.bones["pelvis"].location', [Point(1.0, 2.0)])
    source_object = Curve("location", [Point(1.0, 99.0)])
    destination_pose = Curve(
        'pose.bones["pelvis"].location', [Point(1.0, 1.0)]
    )
    destination_object = Curve("location", [Point(1.0, 5.0)])
    source = SimpleNamespace(
        animation_data=SimpleNamespace(
            action=SimpleNamespace(fcurves=(source_pose, source_object))
        )
    )
    destination = SimpleNamespace(
        animation_data=SimpleNamespace(
            action=SimpleNamespace(fcurves=(destination_pose, destination_object))
        )
    )

    smplx._copy_pose_action_clip(source, destination, 240)

    assert [point.co.x for point in destination_pose.keyframe_points] == [1.0, 241.0]
    assert [point.co.y for point in destination_pose.keyframe_points] == [1.0, 2.0]
    assert [point.co.y for point in destination_object.keyframe_points] == [5.0]
    assert destination_pose.updated


class _IdentityMatrix:
    def __array__(self, dtype=None):
        return np.eye(4, dtype=dtype)

    def __matmul__(self, value):
        if all(hasattr(value, axis) for axis in ("x", "y", "z")):
            return value
        return np.eye(4) @ value


class _LocationMatrix:
    def __init__(self, location):
        self.location = location

    def __matmul__(self, value):
        return SimpleNamespace(
            x=float(value.x) + self.location.x,
            y=float(value.y) + self.location.y,
            z=float(value.z) + self.location.z,
        )


class _VertexCollection(list):
    def foreach_get(self, attribute, output):
        assert attribute == "co"
        output[:] = np.asarray([vertex.co for vertex in self]).reshape(-1)


def _fake_bpy_with_evaluated_mesh(source_scene):
    bpy_module, _unused_operator = _fake_bpy(source_scene)
    bpy_module.context.evaluated_depsgraph_get = lambda: object()

    class EvaluatedOperator:
        def __init__(self):
            self.calls = []

        @staticmethod
        def poll():
            return True

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            pose_bones = {
                name: SimpleNamespace(
                    name=name,
                    rotation_quaternion=(1.0, 0.0, 0.0, 0.0),
                )
                for name in smplx.SMPLX_AMASS_JOINT_NAMES
            }
            evaluated_armature = SimpleNamespace(
                matrix_world=_IdentityMatrix(),
                pose=SimpleNamespace(
                    bones={
                        "pelvis": SimpleNamespace(
                            head=SimpleNamespace(x=0.0, y=0.0, z=0.7)
                        )
                    }
                ),
            )
            armature = SimpleNamespace(
                name="SMPLX-neutral_motion",
                type="ARMATURE",
                location=_TrackedLocation(),
                pose=SimpleNamespace(bones=pose_bones),
                evaluated_get=lambda _depsgraph: evaluated_armature,
            )
            evaluated_mesh = SimpleNamespace(
                vertices=_VertexCollection(
                    [
                        SimpleNamespace(co=(0.0, 0.0, 0.0)),
                        SimpleNamespace(co=(0.5, 0.0, 0.2)),
                        SimpleNamespace(co=(0.0, 0.6, 1.4)),
                        SimpleNamespace(co=(-0.4, 0.0, 1.8)),
                    ]
                ),
                edges=(
                    SimpleNamespace(vertices=(0, 1)),
                    SimpleNamespace(vertices=(1, 2)),
                    SimpleNamespace(vertices=(2, 3)),
                ),
                polygons=(SimpleNamespace(vertices=(0, 1, 2, 3)),),
            )
            evaluated_object = SimpleNamespace(
                matrix_world=_IdentityMatrix(),
                to_mesh=lambda: evaluated_mesh,
                to_mesh_clear=lambda: None,
            )
            mesh = SimpleNamespace(
                name="SMPLX-mesh-neutral",
                type="MESH",
                parent=armature,
                evaluated_get=lambda _depsgraph: evaluated_object,
            )
            bpy_module.data.objects.extend((armature, mesh))
            return {"FINISHED"}

    operator = EvaluatedOperator()
    bpy_module.ops.object.smplx_add_animation = operator
    return bpy_module, operator


def _evaluated_pelvis_xy(armature, bpy_module, frame):
    bpy_module.context.scene.frame_set(frame)
    evaluated = armature.evaluated_get(bpy_module.context.evaluated_depsgraph_get())
    pelvis_world = evaluated.matrix_world @ evaluated.pose.bones["pelvis"].head
    return np.array((pelvis_world.x, pelvis_world.y), dtype=np.float64)


def _assemble_with_pelvis_bias(tmp_path, translations, pelvis_bias):
    pelvis_local_by_frame = {
        frame: (*tuple(translation[:2] + pelvis_bias), 0.7)
        for frame, translation in enumerate(translations, start=1)
    }
    animation = _amass(tmp_path / "routed_motion.npz", trans=translations)
    config = _config(tmp_path, animation_npz=animation)
    bpy_module, _operator_instance = _fake_bpy(
        config.source_scene, pelvis_local_by_frame=pelvis_local_by_frame
    )
    result = smplx.assemble_smplx_animation(
        config,
        bpy_module=bpy_module,
        frame_profile_sampler=_frame_profile,
        foot_height_sampler=_foot_heights,
        keyframe_sampler=lambda _armature: (1, 2, 3, 4),
        scene_saver=_save_scene,
    )
    return result, bpy_module


def test_module_keeps_bpy_lazy():
    assert "bpy" not in smplx.__dict__


def test_config_requires_distinct_valid_blend_files_and_exact_30fps(tmp_path):
    source = _blend(tmp_path / "same.blend")
    with pytest.raises(ValueError, match="must differ"):
        _config(tmp_path, source_scene=source, output_scene=source)
    with pytest.raises(ValueError, match="exactly 30 fps"):
        _config(tmp_path, fps=60)

    invalid_model = tmp_path / "invalid.blend"
    invalid_model.write_bytes(b"not-blender")
    with pytest.raises(ValueError, match="not a Blender file"):
        _config(tmp_path, model_file=invalid_model)


def test_amass_preflight_checks_shape_rate_and_exact_frame_count(tmp_path):
    metadata = smplx.inspect_amass_npz(
        _amass(tmp_path / "valid.npz"), expected_frame_count=4
    )
    assert metadata == smplx.AMASSMetadata(4, 30, "neutral", 165, 10)

    with pytest.raises(ValueError, match="exact 30 fps"):
        smplx.inspect_amass_npz(
            _amass(tmp_path / "fast.npz", fps=60), expected_frame_count=4
        )
    with pytest.raises(ValueError, match="expected 5"):
        smplx.inspect_amass_npz(_amass(tmp_path / "short.npz"), expected_frame_count=5)


def test_pure_frame_topology_and_grounding_helpers_are_strict():
    assert smplx.validate_exact_frame_set(
        [1.0, 2.0, 3.0], start_frame=1, frame_count=3
    ) == (1, 2, 3)
    with pytest.raises(ValueError, match=r"missing=\[2\]"):
        smplx.validate_exact_frame_set([1, 3], start_frame=1, frame_count=3)

    assert smplx.validate_stable_topology([_topology(), _topology()]) == _topology()
    with pytest.raises(ValueError, match="topology changes"):
        smplx.validate_stable_topology([_topology(), _topology("changed")])
    assert smplx.constant_grounding_offset([-0.2, -0.1], 0.25) == pytest.approx(0.45)


def test_foot_vertices_are_derived_from_smplx_skinning_groups():
    mesh = SimpleNamespace(
        vertex_groups=[
            SimpleNamespace(index=0, name="pelvis"),
            SimpleNamespace(index=1, name="left_ankle"),
            SimpleNamespace(index=2, name="right_foot"),
        ],
        data=SimpleNamespace(
            vertices=[
                SimpleNamespace(
                    index=0,
                    groups=[SimpleNamespace(group=0, weight=1.0)],
                ),
                SimpleNamespace(
                    index=1,
                    groups=[SimpleNamespace(group=1, weight=0.8)],
                ),
                SimpleNamespace(
                    index=2,
                    groups=[SimpleNamespace(group=2, weight=0.4)],
                ),
            ]
        ),
    )

    assert smplx._foot_vertices_from_groups(mesh) == (1, 2)


def test_preflight_rejects_missing_official_operator_before_import(tmp_path):
    config = _config(tmp_path)
    bpy_module, _operator_instance = _fake_bpy(config.source_scene)
    bpy_module.ops.object = SimpleNamespace()

    with pytest.raises(smplx.SMPLXAssemblyError, match="operator is unavailable"):
        smplx.assemble_smplx_animation(config, bpy_module=bpy_module)
    assert bpy_module.data.objects == []
    assert not config.output_scene.exists()


def test_success_uses_official_operator_and_one_constant_object_offset(tmp_path):
    config = _config(tmp_path)
    bpy_module, operator = _fake_bpy(config.source_scene)
    selection_calls = []
    bpy_module.context.view_layer.objects.active = SimpleNamespace(
        select_set=lambda selected: selection_calls.append(selected)
    )
    topology_frames = []

    def sample_profile(mesh, armature, frame, support_height, bpy_module):
        topology_frames.append(frame)
        return _frame_profile(mesh, armature, frame, support_height, bpy_module)

    result = smplx.assemble_smplx_animation(
        config,
        bpy_module=bpy_module,
        frame_profile_sampler=sample_profile,
        foot_height_sampler=_foot_heights,
        keyframe_sampler=lambda _armature: (1, 2, 3, 4),
        scene_saver=_save_scene,
    )

    assert operator.calls == [
        {
            "filepath": str(config.animation_npz),
            "anim_format": "AMASS",
            "rest_position": "SMPL-X",
            "keyframe_corrective_pose_weights": False,
            "target_framerate": 30,
        }
    ]


    assert bpy_module.context.view_layer.objects.active is None
    assert selection_calls == [False]
    assert topology_frames == [1, 2, 3, 4]
    assert result.grounding_offset == pytest.approx(0.45)
    assert result.armature.location.z == pytest.approx(0.45)
    assert result.armature.location.z_assignments == pytest.approx([0.45])
    assert bpy_module.context.scene.current_frame == 1
    assert (
        bpy_module.context.scene.render.fps,
        bpy_module.context.scene.render.fps_base,
    ) == (30, 1.0)
    assert (
        bpy_module.context.scene.frame_start,
        bpy_module.context.scene.frame_end,
    ) == (1, 4)
    grounding = result.recipe["grounding"]
    assert grounding["per_frame_grounding"] is False
    assert grounding["grounded_minimum_height"] == pytest.approx(0.25)
    assert result.camera_target.to_dict() == {
        "source_object": "SMPLX-neutral_motion",
        "source_bone": "pelvis",
        "coordinate_space": "WORLD",
        "sample": "BONE_HEAD",
    }
    assert result.recipe["camera_target"] == result.camera_target.to_dict()
    assert [obj.name for obj in bpy_module.data.objects] == [
        "SMPLX-neutral_motion",
        "SMPLX-mesh-neutral",
    ]
    assert result.validation["valid"] is True
    correspondence = next(
        check["details"]
        for check in result.validation["checks"]
        if check["name"] == "amass_pose_correspondence"
    )
    assert correspondence["sampled_frames"] == [1, 2, 3, 4]
    assert correspondence["joint_count"] == 55
    assert correspondence["minimum_quaternion_alignment"] == pytest.approx(1.0)
    assert config.output_scene.read_bytes().startswith(b"BLENDER")
    assert config.source_scene.read_bytes() == b"BLENDER-v300-test"


def test_success_forces_bedlam_uv_layout_before_import(tmp_path):
    config = _config(tmp_path)
    bpy_module, _operator = _fake_bpy(config.source_scene)

    result = smplx.assemble_smplx_animation(
        config,
        bpy_module=bpy_module,
        frame_profile_sampler=_frame_profile,
        foot_height_sampler=_foot_heights,
        keyframe_sampler=lambda _armature: (1, 2, 3, 4),
        scene_saver=_save_scene,
    )

    assert bpy_module.context.window_manager.smplx_tool.smplx_uv == "UV_2021"
    assert result.recipe["operator"]["uv_layout"] == "UV_2021"


def test_assembly_aligns_first_frame_pelvis_xy_to_amass_translation_and_reports_it(
    tmp_path,
):
    translations = np.array(
        [
            [2.0, -1.5, 0.0],
            [2.4, -1.3, 0.0],
            [3.0, -0.8, 0.0],
            [3.7, -0.2, 0.0],
        ],
        dtype=np.float32,
    )
    pelvis_bias = np.array([0.35, -0.6])
    result, bpy_module = _assemble_with_pelvis_bias(tmp_path, translations, pelvis_bias)

    assert _evaluated_pelvis_xy(result.armature, bpy_module, 1) == pytest.approx(
        translations[0, :2]
    )
    assert (result.armature.location.x, result.armature.location.y) == pytest.approx(
        -pelvis_bias
    )
    assert result.armature.location.z == pytest.approx(0.45)

    correction = result.recipe["xy_correction"]
    assert correction["requested_first_frame_xy"] == pytest.approx(translations[0, :2])
    assert correction["evaluated_first_frame_xy_before"] == pytest.approx(
        translations[0, :2] + pelvis_bias
    )
    assert correction["offset"] == pytest.approx(-pelvis_bias)
    assert correction["evaluated_first_frame_xy_after"] == pytest.approx(
        translations[0, :2]
    )
    assert correction["per_frame"] is False
    validation_details = next(
        check["details"]
        for check in result.validation["checks"]
        if check["name"] == "one_time_xy_correction"
    )
    assert validation_details == correction


def test_assembly_applies_one_rigid_xy_shift_without_changing_relative_motion(
    tmp_path,
):
    translations = np.array(
        [
            [-3.0, 4.0, 0.0],
            [-2.75, 4.5, 0.0],
            [-2.0, 4.25, 0.0],
            [-1.5, 5.0, 0.0],
        ],
        dtype=np.float32,
    )
    pelvis_bias = np.array([-0.2, 0.45])
    result, bpy_module = _assemble_with_pelvis_bias(tmp_path, translations, pelvis_bias)

    corrected_xy = np.stack(
        [
            _evaluated_pelvis_xy(result.armature, bpy_module, frame)
            for frame in range(1, 5)
        ]
    )
    assert corrected_xy - corrected_xy[0] == pytest.approx(
        translations[:, :2] - translations[0, :2]
    )
    assert result.armature.location.x_assignments == pytest.approx([-pelvis_bias[0]])
    assert result.armature.location.y_assignments == pytest.approx([-pelvis_bias[1]])
    assert result.armature.location.z_assignments == pytest.approx([0.45])


def test_assembly_computes_static_topology_once_but_profiles_every_frame(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    bpy_module, _operator_instance = _fake_bpy_with_evaluated_mesh(config.source_scene)
    topology_calls = []
    original_connectivity_signature = smplx._connectivity_signature

    def connectivity_signature(mesh):
        topology_calls.append(mesh)
        return original_connectivity_signature(mesh)

    monkeypatch.setattr(smplx, "_connectivity_signature", connectivity_signature)

    result = smplx.assemble_smplx_animation(
        config,
        bpy_module=bpy_module,
        foot_height_sampler=_foot_heights,
        keyframe_sampler=lambda _armature: (1, 2, 3, 4),
        scene_saver=_save_scene,
    )

    assert len(topology_calls) == 1
    assert [profile.frame for profile in result.frame_profiles] == [1, 2, 3, 4]
    assert all(profile.topology == result.topology for profile in result.frame_profiles)


def test_assembly_can_skip_per_frame_geometry_diagnostics(tmp_path) -> None:
    config = _config(
        tmp_path,
        save_scene=False,
        evaluate_frame_profiles=False,
    )
    bpy_module, _operator_instance = _fake_bpy_with_evaluated_mesh(
        config.source_scene
    )

    result = smplx.assemble_smplx_animation(
        config,
        bpy_module=bpy_module,
        foot_height_sampler=_foot_heights,
        keyframe_sampler=lambda _armature: (1, 2, 3, 4),
    )

    assert [profile.frame for profile in result.frame_profiles] == [1]
    assert "generated_envelope" not in {
        check["name"] for check in result.validation["checks"]
    }


def test_success_can_skip_candidate_scene_serialization(tmp_path):
    config = _config(tmp_path, save_scene=False)
    bpy_module, _operator_instance = _fake_bpy(config.source_scene)
    save_calls = []

    result = smplx.assemble_smplx_animation(
        config,
        bpy_module=bpy_module,
        frame_profile_sampler=_frame_profile,
        foot_height_sampler=_foot_heights,
        keyframe_sampler=lambda _armature: (1, 2, 3, 4),
        scene_saver=lambda path, module: save_calls.append((path, module)),
    )

    assert result.validation["valid"] is True
    assert save_calls == []
    assert not config.output_scene.exists()


def test_full_validation_reuses_the_actor_built_from_segment_clips(tmp_path):
    config = _config(tmp_path, save_scene=False)
    bpy_module, operator = _fake_bpy(config.source_scene)
    assert operator(
        filepath=str(config.animation_npz),
        anim_format="AMASS",
        rest_position="SMPL-X",
        keyframe_corrective_pose_weights=False,
        target_framerate=30,
    ) == {"FINISHED"}
    actor = smplx.SMPLXImportedActor(
        armature=bpy_module.data.objects[-2],
        mesh=bpy_module.data.objects[-1],
    )
    bpy_module.data.filepath = str(tmp_path / "growing-scene.blend")

    result = smplx.assemble_smplx_animation(
        config,
        imported_actor=actor,
        bpy_module=bpy_module,
        frame_profile_sampler=_frame_profile,
        foot_height_sampler=_foot_heights,
        keyframe_sampler=lambda _armature: (1, 2, 3, 4),
    )

    assert result.armature is actor.armature
    assert len(operator.calls) == 1


def test_pose_correspondence_accepts_quaternion_sign_equivalence(tmp_path):
    config = _config(tmp_path)
    bpy_module, _operator_instance = _fake_bpy(config.source_scene)
    armature = SimpleNamespace(
        pose=SimpleNamespace(
            bones={
                name: SimpleNamespace(rotation_quaternion=(-1.0, 0.0, 0.0, 0.0))
                for name in smplx.SMPLX_AMASS_JOINT_NAMES
            }
        )
    )

    report = smplx._validate_amass_pose_correspondence(
        armature,
        config.animation_npz,
        start_frame=1,
        frame_count=4,
        bpy_module=bpy_module,
    )

    assert report["minimum_quaternion_alignment"] == pytest.approx(1.0)


def test_pose_correspondence_matches_nonzero_rodrigues_rotation(tmp_path):
    poses = np.zeros((4, 165), dtype=np.float32)
    poses[:, 3:6] = (0.0, 0.0, np.pi / 2.0)
    config = _config(
        tmp_path,
        animation_npz=_amass(tmp_path / "rotated.npz", poses=poses),
    )
    bpy_module, _operator_instance = _fake_bpy(config.source_scene)
    bones = {
        name: SimpleNamespace(rotation_quaternion=(1.0, 0.0, 0.0, 0.0))
        for name in smplx.SMPLX_AMASS_JOINT_NAMES
    }
    bones["left_hip"].rotation_quaternion = (
        np.sqrt(0.5),
        0.0,
        0.0,
        np.sqrt(0.5),
    )

    report = smplx._validate_amass_pose_correspondence(
        SimpleNamespace(pose=SimpleNamespace(bones=bones)),
        config.animation_npz,
        start_frame=1,
        frame_count=4,
        bpy_module=bpy_module,
    )

    assert report["minimum_quaternion_alignment"] == pytest.approx(1.0)


def test_pose_correspondence_mismatch_stops_before_grounding_or_save(tmp_path):
    config = _config(tmp_path)
    bpy_module, _operator_instance = _fake_bpy(config.source_scene)
    bpy_module.ops.object.smplx_add_animation = _Operator(
        bpy_module,
        pose_quaternion=(0.0, 1.0, 0.0, 0.0),
    )
    foot_calls = []

    def sample_feet(*args):
        foot_calls.append(args)
        return _foot_heights(*args)

    with pytest.raises(
        smplx.SMPLXAssemblyError,
        match=r"AMASS pose correspondence failed at frame 1, bone pelvis",
    ):
        smplx.assemble_smplx_animation(
            config,
            bpy_module=bpy_module,
            frame_profile_sampler=_frame_profile,
            foot_height_sampler=sample_feet,
            keyframe_sampler=lambda _armature: (1, 2, 3, 4),
            scene_saver=_save_scene,
        )

    assert foot_calls == []
    assert not config.output_scene.exists()


def test_topology_change_stops_before_grounding_or_save(tmp_path):
    config = _config(tmp_path)
    bpy_module, _operator_instance = _fake_bpy(config.source_scene)
    foot_calls = []

    def sample_profile(mesh, armature, frame, support_height, bpy_module):
        profile = _frame_profile(mesh, armature, frame, support_height, bpy_module)
        return smplx.SMPLXFrameProfile(
            frame=frame,
            topology=_topology("changed" if frame == 3 else "stable"),
            root_world=profile.root_world,
            horizontal_radius=profile.horizontal_radius,
            support_relative_top=profile.support_relative_top,
        )

    def sample_feet(*args):
        foot_calls.append(args)
        return _foot_heights(*args)

    with pytest.raises(ValueError, match="topology changes at sample 2"):
        smplx.assemble_smplx_animation(
            config,
            bpy_module=bpy_module,
            frame_profile_sampler=sample_profile,
            foot_height_sampler=sample_feet,
            keyframe_sampler=lambda _armature: (1, 2, 3, 4),
            scene_saver=_save_scene,
        )
    assert foot_calls == []
    assert not config.output_scene.exists()
    assert config.source_scene.read_bytes() == b"BLENDER-v300-test"


def test_generated_frame_exceeding_navigation_envelope_is_recorded(tmp_path):
    config = _config(tmp_path)
    bpy_module, _operator_instance = _fake_bpy(config.source_scene)

    def sample_profile(mesh, armature, frame, support_height, bpy_module):
        profile = _frame_profile(mesh, armature, frame, support_height, bpy_module)
        return smplx.SMPLXFrameProfile(
            frame=frame,
            topology=profile.topology,
            root_world=profile.root_world,
            horizontal_radius=1.2 if frame == 3 else profile.horizontal_radius,
            support_relative_top=profile.support_relative_top,
        )

    result = smplx.assemble_smplx_animation(
        config,
        bpy_module=bpy_module,
        frame_profile_sampler=sample_profile,
        foot_height_sampler=_foot_heights,
        keyframe_sampler=lambda _armature: (1, 2, 3, 4),
        scene_saver=_save_scene,
    )

    assert result.envelope_summary.maximum_horizontal_radius == pytest.approx(1.2)
    assert result.envelope_summary.maximum_horizontal_radius_frame == 3
    assert config.output_scene.exists()


def test_source_scene_mutation_is_detected_before_derived_save(tmp_path):
    config = _config(tmp_path)
    bpy_module, operator = _fake_bpy(config.source_scene)
    original_call = operator.__call__

    class MutatingOperator:
        @staticmethod
        def poll():
            return True

        def __call__(self, **kwargs):
            result = original_call(**kwargs)
            config.source_scene.write_bytes(b"BLENDER-mutated")
            return result

    bpy_module.ops.object.smplx_add_animation = MutatingOperator()
    with pytest.raises(smplx.SMPLXAssemblyError, match="source scene changed"):
        smplx.assemble_smplx_animation(
            config,
            bpy_module=bpy_module,
            frame_profile_sampler=_frame_profile,
            foot_height_sampler=_foot_heights,
            keyframe_sampler=lambda _armature: (1, 2, 3, 4),
            scene_saver=_save_scene,
        )
    assert not config.output_scene.exists()
