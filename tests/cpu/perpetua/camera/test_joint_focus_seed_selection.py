from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from perpetua.pipelines.indoor.camera.actor_focus import (
    ActorFocusConfig,
)
from perpetua.pipelines.indoor.camera.seed_selection import (
    JointSeedDomain,
    build_sparse_reachability,
    select_joint_actor_aware_spline_controls,
)


def _domain(
    candidates: np.ndarray,
    targets: np.ndarray,
    clearance: np.ndarray,
    blocked: np.ndarray,
    knot_frames: Sequence[int],
    step_bands: tuple[float, float] | np.ndarray,
    transition_is_free: Callable[[np.ndarray, np.ndarray], bool] | None = None,
) -> JointSeedDomain:
    frames = np.asarray(knot_frames, dtype=np.int32)
    bands = np.asarray(step_bands, dtype=np.float64)
    if bands.shape == (2,):
        bands = np.broadcast_to(bands, (len(frames) - 1, 2))
    callback = (
        (lambda _start, _end: True)
        if transition_is_free is None
        else transition_is_free
    )
    reachability, _check_count = build_sparse_reachability(
        candidates,
        np.any(~blocked, axis=0),
        bands,
        transition_is_free=callback,
    )
    return JointSeedDomain(
        candidate_positions=np.asarray(candidates, dtype=np.float64),
        actor_targets=np.asarray(targets, dtype=np.float64),
        candidate_sdf_clearance_metres=np.asarray(clearance, dtype=np.float64),
        actor_distance_metres=np.linalg.norm(
            candidates[None, None] - targets[:, :, None],
            axis=-1,
        ),
        candidate_blocked=np.asarray(blocked, dtype=bool),
        knot_frames=frames,
        step_bands_metres=bands,
        reachability=reachability,
    )


def _select(domain: JointSeedDomain, **kwargs):
    return select_joint_actor_aware_spline_controls(domain=domain, **kwargs)


def test_joint_focus_controls_are_safe_visible_and_connected() -> None:
    candidates = np.array(
        (
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (2.0, 0.0, 1.0),
            (0.0, 2.0, 1.0),
            (1.0, 2.0, 1.0),
            (2.0, 2.0, 1.0),
            (9.0, 9.0, 1.0),
        ),
        dtype=np.float64,
    )
    targets = np.array(
        (
            ((0.0, -2.0, 1.0), (1.0, -2.0, 1.0), (2.0, -2.0, 1.0)),
            ((0.0, 4.0, 1.0), (1.0, 4.0, 1.0), (2.0, 4.0, 1.0)),
        ),
        dtype=np.float64,
    )
    clearance = np.ones(7, dtype=np.float64)
    clearance[-1] = 0.1
    blocked = np.ones((2, 3, 7), dtype=bool)
    blocked[0, :, :3] = False
    blocked[1, :, 3:6] = False
    transitions: list[tuple[np.ndarray, np.ndarray]] = []

    def transition_is_free(start: np.ndarray, end: np.ndarray) -> bool:
        transitions.append((start.copy(), end.copy()))
        return True

    domain = _domain(
        candidates,
        targets,
        clearance,
        blocked,
        (0, 30, 60),
        (0.9, 1.1),
        transition_is_free,
    )
    controls, focus, diagnostics = _select(
        domain,
        view_count=2,
        minimum_sdf_clearance_metres=0.5,
        actor_focus=ActorFocusConfig(
            minimum_dwell_seconds=10.0,
            switch_rate_per_second=1.0,
        ),
        fps=30.0,
        seed=11,
        initial_actor_per_view=(0, 1),
    )

    controls = np.asarray(controls)
    focus = np.asarray(focus)
    selected = np.asarray(diagnostics["selected_candidate_indices"])
    assert controls.shape == (2, 3, 3)
    assert focus.shape == (2, 3)
    np.testing.assert_array_equal(focus, ((0, 0, 0), (1, 1, 1)))
    assert np.all(clearance[selected] >= 0.5)
    for view in range(2):
        for knot in range(3):
            assert not blocked[focus[view, knot], knot, selected[view, knot]]
    steps = np.linalg.norm(np.diff(controls, axis=1), axis=-1)
    assert np.all((steps >= 0.9) & (steps <= 1.1))
    assert transitions


def test_focus_switches_only_at_knots_and_obeys_dwell_time() -> None:
    candidates = np.column_stack(
        (np.arange(4, dtype=np.float64), np.zeros(4), np.ones(4))
    )
    targets = np.zeros((2, 4, 3), dtype=np.float64)
    clearance = np.ones(4, dtype=np.float64)
    blocked = np.zeros((2, 4, 4), dtype=bool)
    blocked[1, :2] = True
    blocked[0, 2:] = True
    domain = _domain(
        candidates,
        targets,
        clearance,
        blocked,
        (0, 30, 60, 90),
        (0.9, 1.1),
    )

    _controls, focus, diagnostics = _select(
        domain,
        view_count=1,
        minimum_sdf_clearance_metres=0.5,
        actor_focus=ActorFocusConfig(
            minimum_dwell_seconds=1.5,
            switch_rate_per_second=100.0,
        ),
        fps=30.0,
        seed=5,
        initial_actor_per_view=(0,),
    )

    np.testing.assert_array_equal(focus, ((0, 0, 1, 1),))
    assert diagnostics["switch_events"] == [
        {"view": 0, "knot": 2, "frame": 60, "from_actor": 0, "to_actor": 1}
    ]


def test_joint_focus_backtracks_when_the_locally_best_control_is_a_dead_end() -> None:
    candidates = np.array(
        (
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
            (0.0, 2.0, 1.0),
            (9.0, 9.0, 1.0),
        ),
        dtype=np.float64,
    )
    targets = np.array(
        (((0.0, 0.5, 1.0), (0.5, 0.5, 1.0), (0.0, 2.5, 1.0)),),
        dtype=np.float64,
    )
    clearance = np.array((1.0, 2.0, 1.0, 1.0, 1.0))
    blocked = np.ones((1, 3, 5), dtype=bool)
    blocked[0, 0, 0] = False
    blocked[0, 1, (1, 2)] = False
    blocked[0, 2, 3] = False
    domain = _domain(
        candidates,
        targets,
        clearance,
        blocked,
        (0, 30, 60),
        (0.9, 1.1),
    )

    controls, focus, diagnostics = _select(
        domain,
        view_count=1,
        minimum_sdf_clearance_metres=0.5,
        actor_focus=ActorFocusConfig(),
        fps=30.0,
        seed=3,
        initial_actor_per_view=(0,),
    )

    np.testing.assert_allclose(
        controls[0],
        ((0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (0.0, 2.0, 1.0)),
    )
    np.testing.assert_array_equal(focus, ((0, 0, 0),))
    assert diagnostics["selected_candidate_indices"] == [[0, 2, 3]]
    assert diagnostics["backtrack_count"] > 0


def test_joint_focus_backtracks_within_one_bearing_bin() -> None:
    candidates = np.array(
        (
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.1, 0.0, 1.0),
            (2.2, 0.0, 1.0),
            (9.0, 9.0, 1.0),
        ),
        dtype=np.float64,
    )
    targets = np.array(
        (((0.0, -2.0, 1.0), (0.0, -2.0, 1.0), (0.0, -2.0, 1.0)),),
        dtype=np.float64,
    )
    clearance = np.ones(5, dtype=np.float64)
    blocked = np.ones((1, 3, 5), dtype=bool)
    blocked[0, 0, 0] = False
    blocked[0, 1, (1, 2)] = False
    blocked[0, 2, 3] = False
    domain = _domain(
        candidates,
        targets,
        clearance,
        blocked,
        (0, 30, 60),
        (0.9, 1.11),
    )

    controls, _focus, diagnostics = _select(
        domain,
        view_count=1,
        minimum_sdf_clearance_metres=0.5,
        actor_focus=ActorFocusConfig(),
        fps=30.0,
        seed=3,
        initial_actor_per_view=(0,),
    )

    np.testing.assert_allclose(
        controls[0],
        ((0.0, 0.0, 1.0), (1.1, 0.0, 1.0), (2.2, 0.0, 1.0)),
    )
    assert diagnostics["selected_candidate_indices"] == [[0, 2, 3]]
    assert diagnostics["backtrack_count"] > 0


def test_joint_focus_selection_is_deterministic_for_a_seed() -> None:
    angles = np.deg2rad(np.arange(0.0, 360.0, 90.0))
    candidates = np.stack(
        (2.0 * np.cos(angles), 2.0 * np.sin(angles), np.ones_like(angles)),
        axis=-1,
    )
    targets = np.zeros((3, 3, 3), dtype=np.float64)
    clearance = np.ones(4, dtype=np.float64)
    blocked = np.zeros((3, 3, 4), dtype=bool)
    domain = _domain(
        candidates,
        targets,
        clearance,
        blocked,
        (0, 30, 60),
        (0.01, 4.1),
    )
    arguments = dict(
        domain=domain,
        view_count=2,
        minimum_sdf_clearance_metres=0.5,
        actor_focus=ActorFocusConfig(
            minimum_dwell_seconds=1.0,
            switch_rate_per_second=2.0,
        ),
        fps=30.0,
        seed=27,
    )

    first_controls, first_focus, first_diagnostics = _select(**arguments)
    second_controls, second_focus, second_diagnostics = _select(**arguments)

    np.testing.assert_array_equal(first_controls, second_controls)
    np.testing.assert_array_equal(first_focus, second_focus)
    assert (
        first_diagnostics["selected_candidate_indices"]
        == second_diagnostics["selected_candidate_indices"]
    )
    assert first_diagnostics["switch_events"] == second_diagnostics["switch_events"]

    focus_schedules = {
        tuple(_select(**{**arguments, "seed": seed})[1].flat)
        for seed in range(8)
    }
    assert len(focus_schedules) > 1
