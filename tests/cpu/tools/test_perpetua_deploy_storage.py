import pytest

from tools.perpetua_deploy.storage import (
    StorageBudget,
    StorageBudgetError,
    require_storage,
)


def test_budget_sums_components_and_rejects_insufficient_space() -> None:
    budget = StorageBudget(
        oci_compressed_bytes=1,
        conversion_reserve_bytes=2,
        huggingface_selected_bytes=3,
        headroom_bytes=4,
    )
    assert budget.required_bytes == 10
    assert require_storage(12, budget).remaining_bytes == 2
    with pytest.raises(StorageBudgetError, match="insufficient storage"):
        require_storage(9, budget)
