# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from perpetua.pipelines.shared.kimodo.model import (
    FPS,
    MAX_SEGMENT_FRAMES,
    MODEL_ID,
    UPSTREAM_COMMIT,
    MotionShape,
    blender_to_kimodo_points,
    validate_motion_dict,
)


def _motion(frames: int, joints: int = 2):
    rotations = np.broadcast_to(
        np.eye(3, dtype=np.float32),
        (frames, joints, 3, 3),
    ).copy()
    roots = np.zeros((frames, 3), dtype=np.float32)
    return {
        "posed_joints": np.zeros((frames, joints, 3), dtype=np.float32),
        "global_rot_mats": rotations.copy(),
        "local_rot_mats": rotations.copy(),
        "foot_contacts": np.zeros((frames, 4), dtype=bool),
        "smooth_root_pos": roots.copy(),
        "root_positions": roots.copy(),
        "global_root_heading": np.tile(
            np.array((0.0, 1.0), dtype=np.float32),
            (frames, 1),
        ),
    }


def test_contract_pins_nvidia_model_and_timebase():
    assert MODEL_ID == "nvidia/Kimodo-SMPLX-RP-v1"
    assert UPSTREAM_COMMIT == "1aece8c124d73d255ceff5086d983b844c9f4e94"
    assert FPS == 30
    assert MAX_SEGMENT_FRAMES == 300


def test_module_import_does_not_load_gpu_dependencies():
    """Import in a fresh interpreter: this asks what the model module pulls in, not
    what the rest of the suite happens to have imported first."""

    probe = (
        "import sys;"
        "import perpetua.pipelines.shared.kimodo.model;"
        "loaded = sorted(n for n in sys.modules if n == 'torch' or n == 'kimodo'"
        " or n.startswith('kimodo.'));"
        "print(','.join(loaded))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == ""


def test_motion_validation_accepts_official_array_contract():
    assert validate_motion_dict(
        _motion(7),
        expected_frames=7,
        expected_joints=2,
    ) == MotionShape(frames=7, joints=2)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda motion: motion.pop("root_positions"), "keys mismatch"),
        (
            lambda motion: motion.update(
                posed_joints=motion["posed_joints"].astype(np.int32)
            ),
            "floating dtype",
        ),
        (
            lambda motion: motion["global_rot_mats"].__setitem__((0, 0, 0, 0), 2.0),
            "non-orthonormal",
        ),
        (
            lambda motion: motion.update(
                foot_contacts=np.full((7, 4), 2, dtype=np.int8)
            ),
            "binary",
        ),
    ],
)
def test_motion_validation_rejects_invalid_runtime_arrays(mutation, message):
    motion = _motion(7)
    mutation(motion)

    with pytest.raises((TypeError, ValueError), match=message):
        validate_motion_dict(motion)


def test_blender_points_are_converted_to_kimodo_basis_without_dtype_loss():
    points = np.array(((1.0, 2.0, 3.0), (-4.0, 5.0, 6.0)), dtype=np.float32)

    result = blender_to_kimodo_points(points)

    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, ((-1.0, 3.0, 2.0), (4.0, 6.0, 5.0)))
