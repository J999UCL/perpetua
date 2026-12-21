import numpy as np
import pytest
import torch

from perpetua.pipelines.indoor.sdf_barrier import (
    audit_rounding_margin,
    barrier,
    preference,
    shortfall,
    signed_region_field,
)

# The five bounds the route objective polices, spanning 563x.
BOUNDS = {
    "static": 0.0707,
    "separation": 1.25,
    "speed": 0.05,
    "acceleration": 0.00222,
    "coverage": 1.66,
}


@pytest.mark.parametrize("bound", sorted(BOUNDS.values()))
def test_the_same_relative_miss_reads_the_same_at_any_bound(bound: float) -> None:
    """The property the whole objective rests on. Feeding metres in let the bounds set the
    scale: a metre outside a 0.07 m margin was twenty e-folds and saturated, while being
    four times over the 0.00222 m acceleration limit was 0.16 e-folds and barely
    registered - realistic violations of the two landing 4,400,000:1 apart."""

    assert shortfall(0.5 * bound, bound) == pytest.approx(0.5)


def test_no_two_terms_can_land_orders_apart_for_the_same_relative_miss() -> None:
    """Stated over the real bounds, since 563x between them is what kept coming back."""

    costs = [
        float(
            barrier(
                torch, torch.full((1, 40), shortfall(0.5 * b, b)), 1.0,
                scale=1.0, cap_efolds=8.0,
            )
        )
        for b in BOUNDS.values()
    ]

    assert max(costs) == pytest.approx(min(costs), rel=1e-6)


def test_a_satisfied_bound_costs_exactly_nothing() -> None:
    """Weights can only express priority if a satisfied term contributes no gradient."""

    under = torch.full((3, 40), -0.2)

    assert float(barrier(torch, under, 12.0, scale=1.0, cap_efolds=8.0).max()) == 0.0
    assert float(preference(torch, under, 4.0).max()) == 0.0


def test_a_hard_rule_outgrows_a_preference_however_it_is_weighted() -> None:
    """An unbounded acceleration term against hard rules capped at 2.0 is what let
    smoothness buy itself room by walking actors through each other. A preference is
    polynomial and a hard rule exponential, so the ordering cannot invert."""

    # The weights the planner actually configures, across every relative miss a route
    # can plausibly reach - the hard rule must win at all of them, not just asymptotically.
    for ratio in (0.1, 0.5, 1.0, 2.0, 4.0, 8.0):
        missed = torch.full((1, 40), ratio)
        hard = float(barrier(torch, missed, 12.0, scale=1.0, cap_efolds=8.0))
        for soft_weight in (4.0, 1.0):  # speed, acceleration
            assert hard > float(preference(torch, missed, soft_weight)), ratio


def test_a_deep_violation_does_not_freeze_the_frame_that_must_move() -> None:
    """Uncapped, a route a metre outside a 0.07 m margin produced a gradient of 1.4e15.
    That never overflows float32, but Adam carries it in exp_avg_sq for a thousand steps
    at beta2 = 0.999, so the worst frame stopped moving entirely."""

    positions = torch.nn.Parameter(torch.zeros(1, 8, dtype=torch.float32))
    optimizer = torch.optim.Adam((positions,), lr=0.01)

    for _ in range(50):
        optimizer.zero_grad(set_to_none=True)
        barrier(torch, 20.0 - positions, 12.0, scale=1.0, cap_efolds=8.0).sum().backward()
        optimizer.step()

    assert torch.isfinite(optimizer.state[positions]["exp_avg_sq"]).all()
    assert float(positions.detach().min()) > 0.4


def test_breadth_counts_without_the_frame_count_mattering() -> None:
    """A widespread violation must cost more than a lone one, at any clip length."""

    def cost(violating: int, frames: int) -> float:
        ratio = torch.full((1, frames), -1.0)
        ratio[0, :violating] = 0.5
        return float(barrier(torch, ratio, 1.0, scale=1.0, cap_efolds=8.0))

    depth = float(np.expm1(0.5))
    assert cost(20, 600) - depth == pytest.approx(20.0 * (cost(1, 600) - depth), rel=1e-4)
    assert cost(20, 1200) - depth == pytest.approx(0.5 * (cost(20, 600) - depth), rel=1e-4)


def test_signed_field_zero_crossing_sits_on_the_cell_boundary() -> None:
    region = np.zeros((7, 7), dtype=bool)
    region[2:5, 2:5] = True

    field = signed_region_field(region, 1.0)

    # A plain edt(region) - edt(~region) steps +1 -> -1 and is never zero, which would
    # let the optimizer treat a half-cell band outside the region as legal.
    assert field[3, 2] == pytest.approx(0.5)
    assert field[3, 1] == pytest.approx(-0.5)
    assert field[3, 3] == pytest.approx(1.5)


def test_signed_field_scales_with_cell_size() -> None:
    region = np.zeros((5, 5), dtype=bool)
    region[1:4, 1:4] = True

    field = signed_region_field(region, 0.1)

    assert field[2, 1] == pytest.approx(0.05)
    assert field[2, 0] == pytest.approx(-0.05)


def test_margin_covers_the_audit_rounding_error_and_tracks_resolution() -> None:
    """Rounding a position to its nearest cell centre moves it at most half a diagonal."""

    assert audit_rounding_margin(0.1) == pytest.approx(0.0707, abs=1e-4)
    assert audit_rounding_margin(0.25) == pytest.approx(0.1768, abs=1e-4)

    cell = 0.1
    region = np.zeros((12, 12), dtype=bool)
    region[2:10, 2:10] = True
    field = signed_region_field(region, cell)
    rows, cols = np.nonzero(field >= audit_rounding_margin(cell))
    assert len(rows)
    assert region[rows, cols].all()
