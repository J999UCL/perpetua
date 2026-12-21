# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from perpetua.pipelines.shared.kimodo import collision_validation


def _joint_positions(offset=(0.0, 0.0, 0.0)):
    offset = np.asarray(offset, dtype=np.float64)
    values = {
        "pelvis": (0.0, 0.0, 0.95),
        "spine2": (0.0, 0.0, 1.30),
        "neck": (0.0, 0.0, 1.60),
        "head": (0.0, 0.0, 1.78),
        "left_shoulder": (0.20, 0.0, 1.52),
        "left_elbow": (0.48, 0.0, 1.48),
        "left_wrist": (0.74, 0.0, 1.44),
        "right_shoulder": (-0.20, 0.0, 1.52),
        "right_elbow": (-0.48, 0.0, 1.48),
        "right_wrist": (-0.74, 0.0, 1.44),
        "left_hip": (0.11, 0.0, 0.90),
        "left_knee": (0.11, 0.0, 0.50),
        "left_ankle": (0.11, 0.0, 0.10),
        "left_foot": (0.11, -0.14, 0.06),
        "right_hip": (-0.11, 0.0, 0.90),
        "right_knee": (-0.11, 0.0, 0.50),
        "right_ankle": (-0.11, 0.0, 0.10),
        "right_foot": (-0.11, -0.14, 0.06),
    }
    return {
        name: np.asarray(position, dtype=np.float64) + offset
        for name, position in values.items()
    }


def test_canonical_proxy_is_loaded_once_from_packaged_asset():
    first = collision_validation.load_smplx_collision_proxy_definition()
    second = collision_validation.load_smplx_collision_proxy_definition()

    assert first is second
    assert first.proxy_id == "smplx_compound_capsules_v1"
    assert {part.name for part in first.parts} == {
        "pelvis_spine",
        "spine_neck",
        "left_upper_arm",
        "left_lower_arm",
        "right_upper_arm",
        "right_lower_arm",
        "left_thigh",
        "left_shin",
        "left_foot",
        "right_thigh",
        "right_shin",
        "right_foot",
        "head",
    }
    assert {part.shape for part in first.parts} == {"capsule", "sphere"}
    assert all(part.radius > 0.0 for part in first.parts)


def test_proxy_manager_is_built_once_and_only_transforms_change():
    import trimesh

    joints = _joint_positions()
    proxy = collision_validation.build_smplx_collision_proxy(joints)
    manager_id = id(proxy.manager)
    environment = collision_validation.build_static_collision_manager(
        {"wall": trimesh.creation.box(extents=(0.2, 0.8, 2.2))},
        transforms={"wall": np.eye(4)},
    )

    initial = collision_validation.check_smplx_collision_proxy_penetration(
        proxy,
        environment,
        max_depth=0.0,
        frame=1,
    )
    collision_validation.update_smplx_collision_proxy(
        proxy,
        _joint_positions(offset=(3.0, 0.0, 0.0)),
    )
    moved = collision_validation.check_smplx_collision_proxy_penetration(
        proxy,
        environment,
        max_depth=0.0,
        frame=2,
    )

    assert id(proxy.manager) == manager_id
    assert not initial.validation.valid
    assert moved.validation.valid
    assert moved.contacts == ()


def test_proxy_collision_returns_structured_body_contacts():
    import trimesh

    proxy = collision_validation.build_smplx_collision_proxy(_joint_positions())
    wall_transform = np.eye(4)
    wall_transform[:3, 3] = (0.0, 0.0, 1.25)
    environment = collision_validation.build_static_collision_manager(
        {"shelf": trimesh.creation.box(extents=(0.3, 0.8, 0.8))},
        transforms={"shelf": wall_transform},
    )

    result = collision_validation.check_smplx_collision_proxy_penetration(
        proxy,
        environment,
        max_depth=0.0,
        frame=17,
        sample_index=4,
    )

    assert not result.validation.valid
    assert result.contacts
    contact = max(result.contacts, key=lambda value: value.penetration_depth)
    assert contact.frame == 17
    assert contact.sample_index == 4
    assert contact.body_part in {"pelvis_spine", "spine_neck"}
    assert contact.obstacle == "shelf"
    assert contact.penetration_depth > 0.0
    assert contact.root_position == pytest.approx((0.0, 0.0, 0.95))
    assert len(contact.contact_point) == 3
    assert np.all(np.isfinite(contact.contact_point))


def test_evaluated_joint_positions_use_armature_world_transform():
    class _Bones(dict):
        def get(self, name):
            return super().get(name)

    matrix_world = np.eye(4)
    matrix_world[:3, 3] = (2.0, -1.0, 0.5)
    evaluated = SimpleNamespace(
        matrix_world=matrix_world,
        pose=SimpleNamespace(
            bones=_Bones(
                pelvis=SimpleNamespace(head=np.array((0.0, 0.0, 1.0))),
                neck=SimpleNamespace(head=np.array((0.0, 0.0, 1.6))),
            )
        ),
    )
    armature = SimpleNamespace(evaluated_get=lambda depsgraph: evaluated)

    joints = collision_validation.evaluated_smplx_joint_positions(
        armature,
        depsgraph=object(),
        joint_names=("pelvis", "neck"),
    )

    assert joints["pelvis"] == pytest.approx((2.0, -1.0, 1.5))
    assert joints["neck"] == pytest.approx((2.0, -1.0, 2.1))
