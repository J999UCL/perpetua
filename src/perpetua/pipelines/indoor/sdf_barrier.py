"""Signed-distance helpers and the two loss shapes for the indoor Adam route planner.

Every bound is expressed as a dimensionless shortfall, ``1 - quantity / bound``, which
reads zero when satisfied and one when the bound is missed by a hundred percent. That
division is the whole design, and it is the camera planner's: its ten soft terms are all
``hinge(1 - x / target)`` over quantities as unlike each other as a coverage fraction, a
footprint in metres and a roll angle in degrees, and they combine without any of them
needing to know what the others measure.

Feeding metres in instead - which this module did until it was rewritten against the
camera - lets the bounds themselves set the scale. They span 563x here, from 0.00222 m of
per-frame curvature to 1.25 m of actor separation, and one exponential cannot serve both:
a metre outside the room is twenty e-folds and saturates into a gradient-free constant,
while being four times over the acceleration limit is 0.16 e-folds and barely registers.
Realistic violations of the two came out 4,400,000:1 apart.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

__all__ = [
    "audit_rounding_margin",
    "barrier",
    "preference",
    "shortfall",
    "signed_region_field",
]


def shortfall(deficit: Any, bound: float) -> Any:
    """How far past ``bound`` something is, as a fraction of the bound itself.

    Positive only when violated, one when the bound is missed by a hundred percent, and
    dimensionless whatever the bound measured. Terms are only comparable after this.
    """

    return deficit / bound


def barrier(
    torch: Any, shortfall_ratio: Any, weight: Any, *, scale: float, cap_efolds: float
) -> Any:
    """A hard rule: one of the two bounds ``_audit`` rejects a route for.

    That rejection is what makes it hard. Nothing here forbids a violation - the descent
    is free to leave a route inside a wall and regularly does on its way to a solution -
    so the exponential only prices the breach steeply enough that the optimiser is very
    unlikely to accept one, and the audit catches it if it does.

    Reserved for staying on legal floor and keeping actors apart. The camera exponentiates
    exactly one term, its clearance, for the same reason; everything else it wants is a
    preference and gets a plain hinge.

    The mean carries breadth, so a violation spanning two hundred frames costs two hundred
    times one spanning a single frame. The exponential carries depth, so being twice as
    far over costs far more than twice as much.
    """

    violation = torch.nn.functional.relu(shortfall_ratio) / scale
    flat = violation.reshape(violation.shape[0], -1)
    worst = flat.max(dim=1).values
    capped = worst.clamp(max=cap_efolds)
    # Continue along the exponential's tangent instead of flattening it. This remains
    # C1-continuous at the cap while retaining a useful gradient for deep collisions.
    worst_cost = torch.expm1(capped) + torch.exp(
        torch.as_tensor(cap_efolds, dtype=worst.dtype, device=worst.device)
    ) * torch.nn.functional.relu(worst - cap_efolds)
    return weight * (flat.mean(dim=1) + worst_cost)


def preference(torch: Any, shortfall_ratio: Any, weight: Any) -> Any:
    """A soft rule: squared hinge on the same dimensionless shortfall.

    The audit does not check these, so a route that misses one still ships. Polynomial
    growth on purpose: against a hard rule's exponential they must never win, however
    badly they are missed and however heavily they are weighted - which is what an
    unbounded acceleration term did when it walked actors through each other to stay
    smooth.
    """

    violation = torch.nn.functional.relu(shortfall_ratio)
    return weight * violation.square().reshape(violation.shape[0], -1).mean(dim=1)


def audit_rounding_margin(cell_size: float) -> float:
    """How far inside the region a route must stay for the audit to agree with it.

    The optimizer reads the signed field at the exact position; the audit rounds that
    position to its nearest cell centre, which can move it by up to half a cell
    diagonal. Holding the route that far inside makes the two tests equivalent, so this
    is the rounding error and not a safety buffer: body radius is already covered by
    the clearance threshold that defines the region.
    """

    return 0.5 * cell_size * np.sqrt(2.0)


def signed_region_field(region: np.ndarray, cell_size: float) -> np.ndarray:
    """Signed distance to ``region`` whose zero level sits on the cell boundary.

    A plain ``edt(region) - edt(~region)`` steps straight from ``+cell_size`` to
    ``-cell_size`` and is never zero, so treating ``> 0`` as inside would admit a band
    half a cell wide that the nearest-cell audit rejects.
    """

    inside = distance_transform_edt(region, sampling=cell_size)
    outside = distance_transform_edt(~region, sampling=cell_size)
    return np.where(region, inside - 0.5 * cell_size, 0.5 * cell_size - outside)
