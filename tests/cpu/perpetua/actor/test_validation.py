# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import numpy as np
import pytest

from perpetua.pipelines.shared.kimodo import (
    collision_validation,
    validation,
)


def test_validation_module_keeps_heavy_dependencies_lazy():
    assert "bpy" not in validation.__dict__
    assert "fcl" not in validation.__dict__
    assert "trimesh" not in validation.__dict__

    result = validation.check_floor_support([0.0, 0.01], max_clearance=0.01)

    assert result.valid
    assert result


def test_route_bounds_are_inclusive_and_report_largest_violation():
    points = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.01, 0.0, 0.0],
            [0.0, -1.25, 0.0],
        ]
    )
    bounds = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])

    result = validation.check_route_bounds(
        points,
        bounds,
        tolerance=0.02,
        frames=[10, 11, 12],
    )

    assert not result.valid
    assert len(result.failures) == 1
    failure = result.failures[0]
    assert failure.code == validation.FailureCode.ROUTE_OUT_OF_BOUNDS
    assert failure.sample_index == 2
    assert failure.frame == 12
    assert failure.axis == 1
    assert failure.observed == pytest.approx(0.25)
    assert failure.threshold == pytest.approx(0.02)


def test_floor_support_and_headroom_return_explicit_missing_measurements():
    floor_result = validation.check_floor_support(
        [0.0, 0.051, np.nan],
        max_clearance=0.05,
        frames=[1, 2, 3],
    )
    headroom_result = validation.check_headroom(
        [np.inf, 0.5, 0.49, np.nan],
        min_clearance=0.5,
        frames=[1, 2, 3, 4],
    )

    assert [failure.sample_index for failure in floor_result.failures] == [1, 2]
    assert floor_result.failures[1].observed is None
    assert all(
        failure.code == validation.FailureCode.FLOOR_NOT_SUPPORTED
        for failure in floor_result.failures
    )
    assert [failure.sample_index for failure in headroom_result.failures] == [2, 3]
    assert headroom_result.failures[1].observed is None
    assert all(
        failure.code == validation.FailureCode.INSUFFICIENT_HEADROOM
        for failure in headroom_result.failures
    )


def test_floor_support_rejects_excessive_surface_penetration():
    result = validation.check_floor_support(
        [-0.011, -0.01, 0.0, 0.051],
        max_clearance=0.05,
        max_penetration=0.01,
    )

    assert [failure.sample_index for failure in result.failures] == [0, 3]


def test_floor_support_allows_missing_support_only_for_audited_airborne_frames():
    result = validation.check_floor_support(
        [np.nan, np.inf, 0.75, np.nan],
        max_clearance=0.05,
        frames=[20, 21, 22, 23],
        support_required=[False, False, False, True],
    )

    assert [failure.frame for failure in result.failures] == [23]
    assert result.failures[0].code == validation.FailureCode.FLOOR_NOT_SUPPORTED


def test_airborne_mask_does_not_disable_floor_penetration_check():
    result = validation.check_floor_support(
        [-0.011, -0.01, 1.0],
        max_clearance=0.05,
        max_penetration=0.01,
        support_required=[False, False, False],
    )

    assert [failure.sample_index for failure in result.failures] == [0]


@pytest.mark.parametrize(
    "support_required",
    [
        [True],
        [True, False, True],
        [[True, False]],
    ],
)
def test_floor_support_rejects_misaligned_support_required_mask(support_required):
    with pytest.raises(ValueError, match="support_required has shape"):
        validation.check_floor_support(
            [0.0, 0.0],
            max_clearance=0.05,
            support_required=support_required,
        )


def test_floor_support_rejects_non_boolean_support_required_mask():
    with pytest.raises(ValueError, match="only boolean"):
        validation.check_floor_support(
            [0.0, 0.0],
            max_clearance=0.05,
            support_required=[1, 0],
        )


def test_airborne_support_mask_does_not_suppress_other_validation_failures():
    floor = validation.check_floor_support(
        [np.nan, 1.0],
        max_clearance=0.05,
        support_required=[False, False],
    )
    bounds = validation.check_route_bounds(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
    )
    headroom = validation.check_headroom([1.0, 0.1], min_clearance=0.5)
    drops = validation.check_unsupported_drops([1.0, 0.0], max_drop=0.5)
    penetration = validation.check_penetration_thresholds(
        [0.0, 0.2],
        max_depth=0.1,
    )

    result = validation.ValidationResult.combine(
        floor,
        bounds,
        headroom,
        drops,
        penetration,
    )

    assert [failure.code for failure in result.failures] == [
        validation.FailureCode.ROUTE_OUT_OF_BOUNDS,
        validation.FailureCode.INSUFFICIENT_HEADROOM,
        validation.FailureCode.UNSUPPORTED_DROP,
        validation.FailureCode.PENETRATION_EXCEEDS_THRESHOLD,
    ]


def test_penetration_thresholds_are_inclusive_and_reject_negative_depths():
    result = validation.check_penetration_thresholds(
        [0.0, 0.02, 0.021, np.inf],
        max_depth=0.02,
        frames=[4, 5, 6, 7],
    )

    assert [failure.frame for failure in result.failures] == [6, 7]
    assert all(
        failure.code == validation.FailureCode.PENETRATION_EXCEEDS_THRESHOLD
        for failure in result.failures
    )
    aggregate = result.aggregate(validation.ValidationMetric.PENETRATION_DEPTH)
    assert aggregate is not None
    assert aggregate.minimum == 0.0
    assert aggregate.maximum == pytest.approx(0.021)
    assert aggregate.finite_count == 3
    assert aggregate.infinite_count == 1
    with pytest.raises(ValueError, match="nonnegative"):
        validation.check_penetration_thresholds([-0.001], max_depth=0.0)


def test_unsupported_drops_only_flag_downward_steps_over_limit():
    route = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.8],
            [2.0, 0.0, 1.3],
            [3.0, 0.0, 0.4],
        ]
    )

    result = validation.check_unsupported_drops(
        route,
        max_drop=0.5,
        frames=[20, 21, 22, 23],
    )

    assert len(result.failures) == 1
    failure = result.failures[0]
    assert failure.code == validation.FailureCode.UNSUPPORTED_DROP
    assert failure.sample_index == 3
    assert failure.frame == 23
    assert failure.observed == pytest.approx(0.9)


def test_results_combine_without_losing_failure_order():
    first = validation.check_floor_support([0.2], max_clearance=0.1)
    second = validation.check_headroom([0.2], min_clearance=0.5)

    combined = validation.ValidationResult.combine(first, second)

    assert [failure.code for failure in combined.failures] == [
        validation.FailureCode.FLOOR_NOT_SUPPORTED,
        validation.FailureCode.INSUFFICIENT_HEADROOM,
    ]
    assert not combined


def test_existing_checks_record_per_frame_measurements_and_aggregates():
    floor = validation.check_floor_support(
        [0.01, 0.03, np.nan],
        max_clearance=0.02,
        frames=[4, 5, 6],
    )
    bounds = validation.check_route_bounds(
        [[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]],
        [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
        frames=[4, 5],
    )
    result = validation.ValidationResult.combine(floor, bounds)

    support = result.aggregate(validation.ValidationMetric.SUPPORT_CLEARANCE)
    assert support is not None
    assert support.minimum == pytest.approx(0.01)
    assert support.maximum == pytest.approx(0.03)
    assert support.sample_count == 3
    assert support.finite_count == 2
    assert support.missing_count == 1

    route = result.aggregate(validation.ValidationMetric.ROUTE_BOUNDS_VIOLATION)
    assert route is not None
    assert route.minimum == 0.0
    assert route.maximum == pytest.approx(0.25)
    assert [measurement.frame for measurement in result.measurements[:3]] == [
        4,
        5,
        6,
    ]


def test_validation_report_is_json_safe_for_missing_and_open_clearance():
    result = validation.ValidationResult.combine(
        validation.check_floor_support(
            [np.nan],
            max_clearance=0.1,
            frames=[1],
        ),
        validation.check_headroom(
            [np.inf],
            min_clearance=0.5,
            frames=[1],
        ),
    )

    report = result.to_report()
    serialized = json.dumps(report, allow_nan=False)

    assert serialized
    assert [item["value_state"] for item in report["measurements"]] == [
        "missing",
        "positive_infinity",
    ]
    assert [item["value"] for item in report["measurements"]] == [None, None]
    assert report["failures"][0]["code"] == "floor_not_supported"


def test_transition_discontinuities_wrap_heading_and_report_each_metric():
    result = validation.check_transition_discontinuities(
        position_discontinuities=[0.01, 0.15],
        heading_discontinuities=[2.0 * np.pi - 0.02, 0.4],
        velocity_discontinuities=[0.1, 1.2],
        max_position=0.1,
        max_heading_radians=0.2,
        max_velocity=1.0,
        frames=[30, 60],
    )

    assert [failure.code for failure in result.failures] == [
        validation.FailureCode.TRANSITION_POSITION_DISCONTINUITY,
        validation.FailureCode.TRANSITION_HEADING_DISCONTINUITY,
        validation.FailureCode.TRANSITION_VELOCITY_DISCONTINUITY,
    ]
    assert all(failure.frame == 60 for failure in result.failures)
    heading = result.aggregate(
        validation.ValidationMetric.TRANSITION_HEADING_DISCONTINUITY
    )
    assert heading is not None
    assert heading.minimum == pytest.approx(0.02)
    assert heading.maximum == pytest.approx(0.4)
    assert len(result.measurements) == 6


def test_transition_discontinuities_reject_misaligned_or_invalid_inputs():
    with pytest.raises(ValueError, match="equal lengths"):
        validation.check_transition_discontinuities(
            [0.0],
            [0.0, 0.1],
            [0.0],
            max_position=0.1,
            max_heading_radians=0.1,
            max_velocity=0.1,
        )

    with pytest.raises(ValueError, match="finite nonnegative"):
        validation.check_transition_discontinuities(
            [-0.1],
            [0.0],
            [0.0],
            max_position=0.1,
            max_heading_radians=0.1,
            max_velocity=0.1,
        )


def test_locomotion_consistency_accepts_equal_distance_curved_route():
    source = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.1], [2.0, 0.0, 0.0]])
    output = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.3], [1.0, 1.0, 0.0]])

    result = validation.check_locomotion_consistency(
        source,
        output,
        fps=10.0,
        max_distance_relative_error=0.01,
        max_speed_relative_error=0.01,
        frames=[1, 2, 3],
    )

    assert result.valid
    source_distance = result.aggregate(
        validation.ValidationMetric.LOCOMOTION_SOURCE_DISTANCE
    )
    output_speed = result.aggregate(validation.ValidationMetric.LOCOMOTION_OUTPUT_SPEED)
    assert source_distance is not None
    assert source_distance.minimum == pytest.approx(2.0)
    assert output_speed is not None
    assert output_speed.minimum == pytest.approx(10.0)
    assert output_speed.maximum == pytest.approx(10.0)
    speed_measurements = [
        measurement
        for measurement in result.measurements
        if measurement.metric is validation.ValidationMetric.LOCOMOTION_OUTPUT_SPEED
    ]
    assert [(item.sample_index, item.frame) for item in speed_measurements] == [
        (1, 2),
        (2, 3),
    ]


def test_locomotion_consistency_reports_distance_and_per_frame_speed_mismatch():
    result = validation.check_locomotion_consistency(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
        [[0.0, 0.0], [2.0, 0.0], [2.5, 0.0]],
        fps=2.0,
        max_distance_relative_error=0.1,
        max_speed_relative_error=0.2,
        frames=[10, 11, 12],
    )

    assert [failure.code for failure in result.failures] == [
        validation.FailureCode.LOCOMOTION_DISTANCE_MISMATCH,
        validation.FailureCode.LOCOMOTION_SPEED_MISMATCH,
        validation.FailureCode.LOCOMOTION_SPEED_MISMATCH,
    ]
    assert result.failures[0].observed == pytest.approx(0.25)
    assert [failure.frame for failure in result.failures[1:]] == [11, 12]
    speed_error = result.aggregate(
        validation.ValidationMetric.LOCOMOTION_SPEED_RELATIVE_ERROR
    )
    assert speed_error is not None
    assert speed_error.minimum == pytest.approx(0.5)
    assert speed_error.maximum == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"fps": 0.0}, "fps must be"),
        ({"speed_epsilon": 0.0}, "speed_epsilon must be"),
    ],
)
def test_locomotion_consistency_rejects_invalid_scalars(kwargs, message):
    parameters = {
        "fps": 30.0,
        "max_distance_relative_error": 0.1,
        "max_speed_relative_error": 0.1,
        **kwargs,
    }
    with pytest.raises(ValueError, match=message):
        validation.check_locomotion_consistency(
            [[0.0, 0.0], [1.0, 0.0]],
            [[0.0, 0.0], [1.0, 0.0]],
            **parameters,
        )


def test_static_collision_manager_reports_fcl_penetration_depth():
    import trimesh

    environment = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    actor = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    manager = validation.build_static_collision_manager({"wall": environment})

    clear_transform = np.eye(4)
    clear_transform[0, 3] = 2.0
    assert validation.check_mesh_penetration(
        actor,
        manager,
        max_depth=0.0,
        transform=clear_transform,
    ).valid

    shallow_transform = np.eye(4)
    shallow_transform[0, 3] = 1.49
    assert validation.check_mesh_penetration(
        actor,
        manager,
        max_depth=0.02,
        transform=shallow_transform,
    ).valid

    deep_transform = np.eye(4)
    deep_transform[0, 3] = 1.25
    result = validation.check_mesh_penetration(
        actor,
        manager,
        max_depth=0.1,
        frame=17,
        sample_index=2,
        transform=deep_transform,
    )

    assert len(result.failures) == 1
    failure = result.failures[0]
    assert failure.frame == 17
    assert failure.sample_index == 2
    assert failure.observed == pytest.approx(0.25)
    assert failure.objects == ("wall",)
    penetration = result.aggregate(validation.ValidationMetric.PENETRATION_DEPTH)
    assert penetration is not None
    assert penetration.maximum == pytest.approx(0.25)

    evaluated_actor = actor.copy()
    evaluated_actor.apply_transform(deep_transform)
    actor_manager = validation.build_actor_collision_manager(evaluated_actor)
    reused_result = validation.check_collision_manager_penetration(
        actor_manager,
        manager,
        max_depth=0.1,
        frame=17,
        sample_index=2,
    )

    assert reused_result.to_report() == result.to_report()


def test_mesh_penetration_uses_one_detailed_collision_query():
    import trimesh

    actor = trimesh.creation.box()
    calls = []

    class _Manager:
        def in_collision_single(self, _mesh, **kwargs):
            calls.append(kwargs)
            if kwargs.get("return_data"):
                return False, set(), []
            return True

    result = validation.check_mesh_penetration(
        actor,
        _Manager(),
        max_depth=0.01,
    )

    assert result.valid
    assert calls == [
        {
            "transform": None,
            "return_names": True,
            "return_data": True,
        }
    ]


def test_penetration_result_ignores_malformed_fcl_contact_depths():
    contacts = [
        SimpleNamespace(depth=np.nan),
        SimpleNamespace(depth=-1.0),
        SimpleNamespace(depth=0.025),
        SimpleNamespace(depth=0.01),
    ]

    result = collision_validation._penetration_result(
        True,
        {"wall"},
        contacts,
        max_depth=0.02,
        frame=7,
        sample_index=3,
    )

    assert result.failures[0].observed == pytest.approx(0.025)
    assert result.measurements[0].value == pytest.approx(0.025)


def test_penetration_result_rejects_contacts_without_usable_depth():
    contacts = [
        SimpleNamespace(depth=np.nan),
        SimpleNamespace(depth=-1.0),
    ]

    with pytest.raises(RuntimeError, match="no usable penetration depth"):
        collision_validation._penetration_result(
            True,
            {"wall"},
            contacts,
            max_depth=0.02,
            frame=7,
            sample_index=3,
        )


class _ForeachSequence:
    def __init__(self, values: np.ndarray, attribute: str):
        self._values = np.asarray(values)
        self._attribute = attribute

    def __len__(self):
        return len(self._values)

    def foreach_get(self, attribute: str, destination: np.ndarray):
        assert attribute == self._attribute
        destination[:] = self._values.reshape(-1)


class _EvaluatedMeshData:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices = _ForeachSequence(vertices, "co")
        self.loop_triangles = _ForeachSequence(faces, "vertices")
        self.loop_triangles_calculated = False

    def calc_loop_triangles(self):
        self.loop_triangles_calculated = True


class _EvaluatedObject:
    def __init__(self, mesh_data: _EvaluatedMeshData, matrix_world: np.ndarray):
        self._mesh_data = mesh_data
        self.matrix_world = matrix_world
        self.cleared = False

    def to_mesh(self, *, preserve_all_data_layers: bool, depsgraph: object):
        assert preserve_all_data_layers is False
        assert depsgraph is not None
        return self._mesh_data

    def to_mesh_clear(self):
        self.cleared = True


class _StaticActorObject:
    name = "actor"

    def __init__(self, evaluated: _EvaluatedObject):
        self.evaluated = evaluated

    def evaluated_get(self, depsgraph: object):
        assert depsgraph is not None
        return self.evaluated


def _mesh_arrays(mesh):
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def test_evaluated_actor_mesh_applies_world_transform_and_clears_temporary_mesh():
    import trimesh

    source = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    vertices, faces = _mesh_arrays(source)
    transform = np.eye(4)
    transform[:3, 3] = [3.0, -2.0, 1.0]
    evaluated = _EvaluatedObject(_EvaluatedMeshData(vertices, faces), transform)

    actor_mesh = validation.evaluated_actor_mesh(
        [_StaticActorObject(evaluated)],
        depsgraph=object(),
    )

    assert np.allclose(actor_mesh.bounds, source.bounds + transform[:3, 3])
    assert evaluated._mesh_data.loop_triangles_calculated
    assert evaluated.cleared


def test_evaluated_object_mesh_returns_none_for_empty_environment_controller():
    evaluated = _EvaluatedObject(
        _EvaluatedMeshData(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)),
        np.eye(4),
    )

    mesh = validation.evaluated_object_mesh(
        _StaticActorObject(evaluated),
        depsgraph=object(),
    )

    assert mesh is None
    assert evaluated.cleared


class _FakeScene:
    def __init__(self, frame: int):
        self.frame_current = frame
        self.frame_history = []

    def frame_set(self, frame: int):
        self.frame_current = frame
        self.frame_history.append(frame)


class _AnimatedActorObject:
    name = "animated_actor"

    def __init__(self, scene: _FakeScene, vertices: np.ndarray, faces: np.ndarray):
        self._scene = scene
        self._vertices = vertices
        self._faces = faces
        self.evaluations = []

    def evaluated_get(self, depsgraph: object):
        assert depsgraph is not None
        transform = np.eye(4)
        transform[0, 3] = {4: 3.0, 5: 1.25}[self._scene.frame_current]
        evaluated = _EvaluatedObject(
            _EvaluatedMeshData(self._vertices, self._faces),
            transform,
        )
        self.evaluations.append(evaluated)
        return evaluated


def test_validate_actor_frames_uses_fresh_depsgraph_meshes_and_restores_frame(
    monkeypatch,
):
    import trimesh

    environment = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    actor_source = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    vertices, faces = _mesh_arrays(actor_source)
    manager = validation.build_static_collision_manager({"obstacle": environment})
    scene = _FakeScene(frame=9)
    depsgraph = object()
    context = SimpleNamespace(
        scene=scene,
        evaluated_depsgraph_get=lambda: depsgraph,
    )
    monkeypatch.setattr(
        collision_validation,
        "_load_blender",
        lambda: SimpleNamespace(context=context),
    )
    actor_object = _AnimatedActorObject(scene, vertices, faces)

    result = validation.validate_actor_frames(
        [actor_object],
        frames=[4, 5],
        environment_manager=manager,
        max_penetration_depth=0.1,
    )

    assert scene.frame_current == 9
    assert scene.frame_history == [4, 5, 9]
    assert len(actor_object.evaluations) == 2
    assert all(evaluated.cleared for evaluated in actor_object.evaluations)
    assert len(result.failures) == 1
    failure = result.failures[0]
    assert failure.frame == 5
    assert failure.sample_index == 1
    assert failure.objects == ("obstacle",)
    penetration = result.aggregate(validation.ValidationMetric.PENETRATION_DEPTH)
    assert penetration is not None
    assert penetration.sample_count == 2
    assert penetration.minimum == 0.0
    assert penetration.maximum == pytest.approx(0.25)
