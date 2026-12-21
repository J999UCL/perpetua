from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest

from perpetua.pipelines.indoor.camera import optimizer as camera_optimizer
from perpetua.pipelines.indoor.camera.optimizer import (
    _candidate_finite_mask,
    _numerical_diagnostics,
    _zero_inactive_adam_state,
)


def _called_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def test_optimizer_prepares_one_shared_domain_for_the_seed_population() -> None:
    tree = ast.parse(inspect.getsource(camera_optimizer.optimize_camera_plan))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]

    assert sum(
        _called_name(call) == "_prepare_actor_aware_seed_domain" for call in calls
    ) == 1
    assert sum(_called_name(call) == "_actor_aware_seed_controls" for call in calls) == 1
    seed_loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "candidate_planner"
        and isinstance(node.iter, ast.Name)
        and node.iter.id == "candidate_planners"
    ]
    assert len(seed_loops) == 1
    assert any(
        isinstance(node, ast.Call)
        and _called_name(node) == "_actor_aware_seed_controls"
        for node in ast.walk(seed_loops[0])
    )


def test_optimizer_retains_population_audit_and_shared_timing_diagnostics() -> None:
    tree = ast.parse(inspect.getsource(camera_optimizer.optimize_camera_plan))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    string_literals = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }

    assert sum(_called_name(call) == "audit_paths" for call in calls) == 1
    assert {"shared_domain", "seed_selection_ms", "adam_gpu_optimization_ms"} <= (
        string_literals
    )


@pytest.fixture(scope="module")
def torch():
    return pytest.importorskip("torch")


def test_candidate_finite_mask_is_candidate_local(torch):
    values = torch.ones((3, 2, 2))
    values[1, 0, 0] = torch.nan

    assert _candidate_finite_mask(torch, values).tolist() == [True, False, True]


def test_inactive_candidate_gradient_and_adam_state_are_zeroed(torch):
    poses = torch.nn.Parameter(torch.ones((3, 2, 2)))
    optimizer = torch.optim.Adam((poses,), lr=0.01)
    poses.grad = torch.ones_like(poses)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    poses.grad = torch.ones_like(poses)
    poses.grad[1] = torch.nan
    active = torch.tensor((True, False, True))

    _zero_inactive_adam_state(optimizer, poses, active)

    assert torch.count_nonzero(poses.grad[1]) == 0
    assert torch.count_nonzero(optimizer.state[poses]["exp_avg"][1]) == 0
    assert torch.count_nonzero(optimizer.state[poses]["exp_avg_sq"][1]) == 0
    assert torch.count_nonzero(optimizer.state[poses]["exp_avg"][0]) > 0
    assert torch.count_nonzero(optimizer.state[poses]["exp_avg"][2]) > 0


def test_numerical_diagnostics_preserve_candidate_identity():
    diagnostics = _numerical_diagnostics(
        (11, 22, 33),
        np.asarray((True, False, False)),
        np.asarray((0, 2, 3)),
        np.asarray((0, 7, 9)),
    )

    assert diagnostics == [
        {
            "candidate_index": 0,
            "seed": 11,
            "status": "active",
            "failure_kind": None,
            "failure_step": None,
        },
        {
            "candidate_index": 1,
            "seed": 22,
            "status": "failed",
            "failure_kind": "gradient_non_finite",
            "failure_step": 7,
        },
        {
            "candidate_index": 2,
            "seed": 33,
            "status": "failed",
            "failure_kind": "parameter_non_finite",
            "failure_step": 9,
        },
    ]
