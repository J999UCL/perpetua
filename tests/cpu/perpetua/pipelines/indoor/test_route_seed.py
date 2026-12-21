import numpy as np
import pytest
from shapely.geometry import LineString

from perpetua.pipelines.indoor.route_optimizer import (
    optimize_route_seed_batch,
)
from perpetua.pipelines.indoor.route_seed import (
    RouteSeedSelectionError,
    _bezier_trajectory,
    _candidate_openness,
    _exploration_order,
    _safe_region,
    sample_connected_route_seed,
)
from perpetua.pipelines.indoor.route_types import AdamRouteConfig
from perpetua.pipelines.indoor.sdf_barrier import (
    audit_rounding_margin,
    barrier,
    signed_region_field,
)


def _sample_seed(safe: np.ndarray, *, actor_count: int = 1, seed: int = 17):
    return sample_connected_route_seed(
        safe_mask=safe,
        origin=np.zeros(2),
        cell_size=0.1,
        actor_count=actor_count,
        total_frames=60,
        spline_knots=4,
        frames_per_second=30.0,
        seed_speed_metres_per_second=0.6,
        minimum_step_scale=0.5,
        maximum_step_scale=1.5,
        exploration_bonus=2.0,
        seed=seed,
    )


def test_independent_seed_is_safe_deterministic_and_not_pairwise_filtered() -> None:
    safe = np.ones((7, 7), dtype=bool)
    first = _sample_seed(safe, actor_count=2)
    second = _sample_seed(safe, actor_count=2)
    starts, seed, diagnostics = first

    assert starts.shape == (2, 2)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert diagnostics["strategy"] == (
        "independent_safe_random_walk_piecewise_cubic_bezier"
    )
    region = _safe_region(safe, np.zeros(2), 0.1)
    assert all(region.covers(LineString(track)) for track in seed)
    assert all(actor["search_nodes"] > 0 for actor in diagnostics["actors"])
    assert diagnostics["exploration_bonus"] == 2.0


def test_exploration_bonus_increases_probability_with_spatial_novelty() -> None:
    class RecordingGenerator:
        probabilities: np.ndarray | None = None

        def choice(self, indices, *, size, replace, p):
            assert size == len(indices)
            assert not replace
            self.probabilities = p
            return indices

    rng = RecordingGenerator()
    indices = np.arange(3)
    candidates = np.array(((0.0, 0.0), (1.0, 0.0), (3.0, 0.0)))

    ordered = _exploration_order(
        indices,
        candidates,
        np.ones(3),
        np.array(((0.0, 0.0),)),
        2.0,
        rng,
    )

    assert np.array_equal(ordered, indices)
    assert rng.probabilities is not None
    assert rng.probabilities[2] > rng.probabilities[1] > rng.probabilities[0]


def test_candidate_openness_penalizes_room_edges_and_corners() -> None:
    safe = np.ones((41, 41), dtype=bool)
    cells = np.array(((0, 0), (0, 20), (20, 20)), dtype=np.int32)

    openness = _candidate_openness(safe, cells, 0.1)

    assert openness[2] > openness[1] > openness[0]


def test_exploration_bonus_must_be_non_negative() -> None:
    with pytest.raises(ValueError, match="seed_exploration_bonus"):
        AdamRouteConfig(seed_exploration_bonus=-1.0)


def test_heading_rule_relaxes_at_a_corridor_end() -> None:
    safe = np.ones((1, 3), dtype=bool)
    _starts, _seed, diagnostics = sample_connected_route_seed(
        safe_mask=safe,
        origin=np.zeros(2),
        cell_size=0.1,
        actor_count=1,
        total_frames=60,
        spline_knots=4,
        frames_per_second=30.0,
        seed_speed_metres_per_second=0.6,
        minimum_step_scale=0.5,
        maximum_step_scale=1.5,
        exploration_bonus=2.0,
        seed=1,
    )

    assert diagnostics["actors"][0]["heading_relaxed_controls"]


def test_safe_endpoints_are_rejected_when_the_chord_crosses_blocked_space() -> None:
    safe = np.array([[True, False, True]])
    with pytest.raises(RouteSeedSelectionError, match="cannot complete"):
        sample_connected_route_seed(
            safe_mask=safe,
            origin=np.zeros(2),
            cell_size=0.1,
            actor_count=1,
            total_frames=2,
            spline_knots=2,
            frames_per_second=1.0,
            seed_speed_metres_per_second=0.2,
            minimum_step_scale=0.9,
            maximum_step_scale=1.1,
            exploration_bonus=2.0,
            seed=8,
        )


def test_bezier_rounding_is_capped_and_shrinks_to_fit_geometry() -> None:
    safe = np.zeros((5, 5), dtype=bool)
    safe[0, :] = True
    safe[:, -1] = True
    region = _safe_region(safe, np.zeros(2), 0.1)
    controls = np.array(((0.0, 0.0), (0.4, 0.0), (0.4, 0.4)))

    knot_frames = np.array((0, 30, 59), dtype=np.int32)
    trajectory, offsets = _bezier_trajectory(controls, knot_frames, region)

    assert offsets.shape == (1,)
    assert 0.0 <= offsets[0] <= 0.4 / 3.0
    assert offsets[0] < 0.4 / 3.0
    assert region.covers(LineString(trajectory))
    entry_corner_frames = max(
        1, round(offsets[0] / 0.4 * (knot_frames[1] - knot_frames[0]))
    )
    exit_corner_frames = max(
        1, round(offsets[0] / 0.4 * (knot_frames[2] - knot_frames[1]))
    )
    entry_frame = knot_frames[1] - entry_corner_frames
    exit_frame = knot_frames[1] + exit_corner_frames
    assert np.allclose(trajectory[entry_frame], (0.4 - offsets[0], 0.0))
    assert np.allclose(trajectory[exit_frame], (0.4, offsets[0]))


def test_seed_rejection_retains_machine_readable_failure_context() -> None:
    with pytest.raises(RouteSeedSelectionError) as captured:
        sample_connected_route_seed(
            safe_mask=np.zeros((3, 3), dtype=bool),
            origin=np.zeros(2),
            cell_size=0.1,
            actor_count=1,
            total_frames=30,
            spline_knots=2,
            frames_per_second=30.0,
            seed_speed_metres_per_second=0.6,
            minimum_step_scale=0.5,
            maximum_step_scale=1.5,
            exploration_bonus=2.0,
            seed=42,
        )

    assert captured.value.diagnostics == {
        "stage": "safe_cells",
        "safe_cell_count": 0,
    }


def test_barrier_keeps_the_exponential_slope_beyond_its_cap() -> None:
    import torch

    value = torch.tensor([[10.0]], requires_grad=True)
    loss = barrier(torch, value, 1.0, scale=1.0, cap_efolds=8.0).sum()
    loss.backward()

    assert value.grad is not None
    assert float(value.grad.item()) > 1000.0


def test_optimizer_batches_independent_scenes_and_blur_trials() -> None:
    region = np.ones((21, 21), dtype=bool)
    field = signed_region_field(region, 0.1)
    seeds = np.zeros((2, 1, 30, 2), dtype=np.float32)
    seeds[0, 0, :, 0] = np.linspace(0.5, 1.0, 30)
    seeds[1, 0, :, 1] = np.linspace(0.5, 1.0, 30)
    seeds += 0.5
    config = AdamRouteConfig(
        actor_count=1,
        total_frames=30,
        iterations=2,
        blur_seconds=(0.25, 0.5),
        device="cpu",
    )

    routes, components, history = optimize_route_seed_batch(
        seeds,
        np.stack((field, field)),
        np.zeros((2, 2), dtype=np.float32),
        np.full((2, 2), 2.0, dtype=np.float32),
        config,
        frames_per_second=30.0,
        domain_margin_m=audit_rounding_margin(0.1),
    )

    assert routes.shape == (2, 2, 1, 30, 2)
    assert components["loss"].shape == (2, 2)
    assert history[-1]["step"] == 2
    assert not np.allclose(routes[0], routes[1])
