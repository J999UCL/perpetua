"""Render a top-down preview of the indoor camera seed sampler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _navigation_layers(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(path) as payload:
        if int(payload["schema"]) != 2:
            raise ValueError("navigation cache schema must equal 2")
        clearance = np.asarray(payload["clearance"], dtype=np.float32)
        origin = np.asarray(payload["origin"], dtype=float)
        cell_size = float(payload["cell_size"])
    if clearance.ndim != 3:
        raise ValueError("navigation cache clearance must contain layers")
    if origin.shape != (2,) or not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("navigation cache geometry is invalid")
    return clearance, origin, cell_size


def _array(seed_sampling: dict[str, Any], name: str, *, ndim: int) -> np.ndarray | None:
    value = seed_sampling.get(name)
    if value is None:
        return None
    result = np.asarray(value, dtype=float)
    if result.ndim != ndim or result.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3)")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result


def render_camera_seed_preview(
    navigation_cache: Path,
    camera_validation: Path,
    output: Path,
) -> Path:
    """Render the schema-2 navigation grid and compact seed-sampling record."""

    clearance, origin, cell_size = _navigation_layers(navigation_cache)
    document = json.loads(camera_validation.read_text(encoding="utf-8"))
    try:
        seed_sampling = document["optimizer"]["seed_sampling"]
    except (KeyError, TypeError) as exc:
        raise ValueError("camera validation lacks optimizer.seed_sampling") from exc
    if not isinstance(seed_sampling, dict):
        raise ValueError("optimizer.seed_sampling must be an object")

    controls = _array(seed_sampling, "spline_controls", ndim=3)
    if controls is None:
        raise ValueError("optimizer.seed_sampling lacks spline_controls")
    raw = _array(seed_sampling, "spline_positions_before_projection", ndim=3)
    projected = _array(seed_sampling, "projected_seed_positions", ndim=3)
    actor_targets = np.asarray(seed_sampling.get("actor_targets", ()), dtype=float)
    if raw is not None and projected is not None and raw.shape != projected.shape:
        raise ValueError("raw and projected seed positions must have matching shapes")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    layer = int(seed_sampling["navigation_layer"])
    if not 0 <= layer < clearance.shape[0]:
        raise ValueError("optimizer.seed_sampling navigation layer is out of range")
    free = clearance[layer] > 0
    axis.imshow(
        free,
        origin="lower",
        interpolation="nearest",
        extent=(
            origin[0] - 0.5 * cell_size,
            origin[0] + (free.shape[1] - 0.5) * cell_size,
            origin[1] - 0.5 * cell_size,
            origin[1] + (free.shape[0] - 0.5) * cell_size,
        ),
        cmap="Greys",
        alpha=0.35,
    )
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(1, controls.shape[0])))
    for view, color in enumerate(colors):
        control = controls[view]
        axis.plot(control[:, 0], control[:, 1], "o-", color=color, label=f"view {view}")
        for knot, point in enumerate(control):
            axis.annotate(str(knot), (point[0], point[1]), color=color, fontsize=8)
        if raw is not None:
            axis.plot(raw[view, :, 0], raw[view, :, 1], "--", color=color, alpha=0.75)
        if projected is not None:
            axis.plot(projected[view, :, 0], projected[view, :, 1], "-", color=color, linewidth=2)
    if actor_targets.ndim == 2 and actor_targets.shape[-1] == 3:
        axis.plot(actor_targets[:, 0], actor_targets[:, 1], "k:", label="actor target")
    elif actor_targets.ndim == 3 and actor_targets.shape[-1] == 3:
        for view in range(actor_targets.shape[0]):
            axis.plot(
                actor_targets[view, :, 0],
                actor_targets[view, :, 1],
                ":",
                color=colors[view],
                alpha=0.6,
            )
    else:
        raise ValueError("actor_targets must have shape (knots, 3) or (views, knots, 3)")
    axis.set_title("Indoor camera seed sampling")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.legend(loc="best")
    figure.savefig(output, dpi=150)
    plt.close(figure)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--navigation-cache", type=Path, required=True)
    parser.add_argument("--camera-validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    render_camera_seed_preview(
        arguments.navigation_cache,
        arguments.camera_validation,
        arguments.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
