from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[3]


def _preview_module():
    path = ROOT / "tools" / "preview_camera_seed.py"
    if not path.is_file():
        pytest.fail(f"camera seed preview tool is missing: {path}")
    spec = importlib.util.spec_from_file_location("preview_camera_seed", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_camera_seed_preview_writes_a_nonempty_png(tmp_path: Path) -> None:
    navigation_cache = tmp_path / "navigation_cache.npz"
    walkable = np.ones((1, 8, 8), dtype=bool)
    walkable[0, 3, 2:6] = False
    np.savez_compressed(
        navigation_cache,
        schema=np.asarray(2),
        cell_size=np.asarray(1.0),
        origin=np.asarray((0.0, 0.0)),
        clearance=np.where(walkable, 1.0, 0.0).astype(np.float32),
        heights=np.zeros_like(walkable, dtype=np.float32),
        walkable=walkable,
    )
    camera_validation = tmp_path / "camera_validation.json"
    camera_validation.write_text(
        json.dumps(
            {
                "valid": True,
                "optimizer": {
                    "seed_sampling": {
                        "navigation_layer": 0,
                        "actor_targets": [
                            [3.0, 3.0, 1.0],
                            [4.0, 3.0, 1.0],
                            [5.0, 3.0, 1.0],
                        ],
                        "spline_controls": [
                            [[1.0, 3.0, 1.0], [2.0, 3.0, 1.0], [3.0, 3.0, 1.0]],
                            [[3.0, 1.0, 1.0], [4.0, 1.0, 1.0], [5.0, 1.0, 1.0]],
                            [[5.0, 3.0, 1.0], [6.0, 3.0, 1.0], [7.0, 3.0, 1.0]],
                        ],
                        "selected_candidate_indices": [
                            [0, 0, 0],
                            [2, 2, 2],
                            [4, 4, 4],
                        ],
                        "spline_positions_before_projection": [
                            [[1.0, 3.0, 1.0], [2.0, 3.0, 1.0], [3.0, 3.0, 1.0]],
                            [[3.0, 1.0, 1.0], [4.0, 1.0, 1.0], [5.0, 1.0, 1.0]],
                            [[5.0, 3.0, 1.0], [6.0, 3.0, 1.0], [7.0, 3.0, 1.0]],
                        ],
                        "projected_seed_positions": [
                            [[1.0, 3.0, 1.0], [2.0, 3.0, 1.0], [3.0, 3.0, 1.0]],
                            [[3.0, 1.0, 1.0], [4.0, 1.0, 1.0], [5.0, 1.0, 1.0]],
                            [[5.0, 3.0, 1.0], [6.0, 3.0, 1.0], [7.0, 3.0, 1.0]],
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    preview = _preview_module()
    direct_output = tmp_path / "direct.png"

    rendered = preview.render_camera_seed_preview(
        navigation_cache,
        camera_validation,
        direct_output,
    )

    assert rendered == direct_output
    assert direct_output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    cli_output = tmp_path / "cli.png"
    assert preview.main(
        [
            "--navigation-cache",
            str(navigation_cache),
            "--camera-validation",
            str(camera_validation),
            "--output",
            str(cli_output),
        ]
    ) == 0
    assert cli_output.stat().st_size > 0
