from __future__ import annotations

import copy

import pytest

from perpetua.pipelines.indoor.seeds import (
    MAX_SEED,
    STAGE_SEED_BITS,
    IndoorSeedPlan,
    derive_seed,
)


def test_stage_seeds_fit_legacy_numpy_seed_contract() -> None:
    plan = IndoorSeedPlan.from_master(MAX_SEED, source="explicit")

    assert all(
        0 <= seed < 2**STAGE_SEED_BITS
        for seed in (
            plan.environment,
            plan.route,
            plan.actor,
            plan.camera,
            plan.render,
            plan.tracking,
        )
    )


def test_seed_plan_is_stable_distinct_and_round_trips() -> None:
    plan = IndoorSeedPlan.from_master(12345, source="explicit")

    assert IndoorSeedPlan.from_document(plan.to_document()) == plan
    assert len(
        {
            plan.environment,
            plan.route,
            plan.actor,
            plan.camera,
            plan.render,
            plan.tracking,
        }
    ) == 6
    assert plan == IndoorSeedPlan.from_master(12345, source="explicit")


def test_named_children_do_not_depend_on_call_order() -> None:
    first = derive_seed(17, "actor", 3)
    derive_seed(17, "camera", 9)

    assert derive_seed(17, "actor", 3) == first
    assert derive_seed(17, "actor", 4) != first


@pytest.mark.parametrize("master", [-1, MAX_SEED + 1, True])
def test_invalid_master_seed_is_rejected(master: object) -> None:
    with pytest.raises(ValueError):
        IndoorSeedPlan.from_master(master, source="explicit")  # type: ignore[arg-type]


def test_seed_manifest_rejects_tampered_child() -> None:
    document = copy.deepcopy(
        IndoorSeedPlan.from_master(91, source="random").to_document()
    )
    document["stage_seeds"]["camera"] += 1  # type: ignore[index,operator]

    with pytest.raises(ValueError, match="do not match"):
        IndoorSeedPlan.from_document(document)
