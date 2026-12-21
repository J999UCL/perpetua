from __future__ import annotations

import importlib
from itertools import combinations

import numpy as np
import pytest


def _seed_sampling():
    module_name = (
        "perpetua.pipelines.indoor.camera.seed_selection"
    )
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        pytest.fail(f"camera seed sampling module is missing: {module_name}")


def test_grid_line_of_sight_rejects_walls_and_out_of_bounds() -> None:
    seed_sampling = _seed_sampling()
    walkable = np.ones((5, 5), dtype=bool)

    assert seed_sampling.grid_line_of_sight(
        walkable,
        (0.5, 0.5),
        (4.5, 4.5),
        origin=(0.0, 0.0),
        cell_size=1.0,
    )

    wall = walkable.copy()
    wall[:, 2] = False
    assert not seed_sampling.grid_line_of_sight(
        wall,
        (0.5, 2.5),
        (4.5, 2.5),
        origin=(0.0, 0.0),
        cell_size=1.0,
    )
    assert not seed_sampling.grid_line_of_sight(
        walkable,
        (-0.1, 2.5),
        (2.5, 2.5),
        origin=(0.0, 0.0),
        cell_size=1.0,
    )


def test_actor_aware_spline_controls_are_safe_connected_and_diverse() -> None:
    seed_sampling = _seed_sampling()
    actor_targets = np.array(
        ((4.0, 4.0, 1.0), (5.0, 4.0, 1.0), (6.0, 4.0, 1.0)),
        dtype=np.float64,
    )
    angles = np.deg2rad(np.arange(0.0, 360.0, 45.0))
    offsets = np.stack(
        (2.0 * np.cos(angles), 2.0 * np.sin(angles), np.zeros_like(angles)),
        axis=-1,
    )
    candidate_positions = actor_targets[:, None, :] + offsets[None, :, :]
    candidate_sdf_clearance = np.ones(candidate_positions.shape[:2])
    candidate_sdf_clearance[:, 1] = 0.1
    candidate_blocked = np.zeros(candidate_positions.shape[:2], dtype=bool)
    candidate_blocked[:, 0] = True

    controls, diagnostics = (
        seed_sampling.select_actor_aware_spline_controls(
            candidate_positions=candidate_positions,
            actor_targets=actor_targets,
            candidate_sdf_clearance_metres=candidate_sdf_clearance,
            candidate_blocked=candidate_blocked,
            view_count=3,
            preferred_step_metres=(0.8, 1.2),
            minimum_sdf_clearance_metres=0.5,
            seed=11,
        )
    )

    controls = np.asarray(controls)
    selected = np.asarray(diagnostics["selected_candidate_indices"])
    selected_clearance = np.asarray(
        diagnostics["selected_sdf_clearance_metres"]
    )
    steps = np.linalg.norm(np.diff(controls, axis=1), axis=-1)
    assert controls.shape == (3, 3, 3)
    assert selected.shape == (3, 3)
    assert selected_clearance.shape == (3, 3)
    assert np.asarray(diagnostics["step_metres"]).shape == (3, 2)
    assert np.asarray(
        diagnostics["minimum_pairwise_angle_degrees"]
    ).shape == (3,)
    assert diagnostics["candidate_count_per_control"] == [8, 8, 8]
    assert diagnostics["eligible_candidate_count_per_control"] == [6, 6, 6]

    assert np.all(selected_clearance >= 0.5)
    assert not np.isin(selected, (0, 1)).any()
    assert np.all((0.8 <= steps) & (steps <= 1.2))

    for control_index in range(controls.shape[1]):
        directions = (
            controls[:, control_index, :2]
            - actor_targets[control_index, :2]
        )
        bearings = np.arctan2(directions[:, 1], directions[:, 0])
        separations = [
            abs(np.angle(np.exp(1j * (bearings[left] - bearings[right]))))
            for left, right in combinations(range(3), 2)
        ]
        assert np.rad2deg(min(separations)) >= 85.0


def test_actor_aware_spline_controls_avoid_a_greedy_dead_end() -> None:
    seed_sampling = _seed_sampling()
    candidate_positions = np.array(
        (
            ((0.0, 0.0, 1.0), (9.0, 9.0, 1.0)),
            ((1.0, 0.0, 1.0), (0.0, 1.0, 1.0)),
            ((0.0, 2.0, 1.0), (9.0, 9.0, 1.0)),
        ),
        dtype=np.float64,
    )
    actor_targets = np.array(
        ((0.0, 0.5, 1.0), (0.5, 0.5, 1.0), (0.0, 2.5, 1.0)),
        dtype=np.float64,
    )
    clearance = np.ones((3, 2), dtype=np.float64)
    clearance[1, 0] = 2.0
    blocked = np.array(
        ((False, True), (False, False), (False, True)),
        dtype=bool,
    )

    controls, diagnostics = (
        seed_sampling.select_actor_aware_spline_controls(
            candidate_positions=candidate_positions,
            actor_targets=actor_targets,
            candidate_sdf_clearance_metres=clearance,
            candidate_blocked=blocked,
            view_count=1,
            preferred_step_metres=(0.9, 1.1),
            minimum_sdf_clearance_metres=0.5,
            seed=3,
        )
    )

    np.testing.assert_allclose(
        controls[0],
        ((0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (0.0, 2.0, 1.0)),
    )
    assert diagnostics["selected_candidate_indices"] == [[0, 1, 0]]
