"""Validated file inputs and immutable extraction results for camera planning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from perpetua.pipelines.indoor.layout_contract import (
    SceneLayout,
    load_scene_layout,
)
from perpetua.pipelines.shared.contracts.actor_scene import (
    MultiActorSceneMetadata,
    load_actor_scene_metadata,
    load_multi_actor_scene_metadata,
)

from .types import MultiActorMotion, TriangleMesh


@dataclass(frozen=True)
class CameraSceneInputs:
    """Validated actor package and indoor layout manifest."""

    actors: MultiActorSceneMetadata
    layout: SceneLayout


@dataclass(frozen=True)
class ExtractedCameraScene:
    """The immutable scene data consumed by SDF camera planning."""

    mesh: TriangleMesh
    obstacle_mesh: TriangleMesh | None
    frames: np.ndarray
    actor_population: MultiActorMotion
    layout: SceneLayout
    actor_room_ids: tuple[str, ...]
    actor_navigation_rooms: tuple[tuple[str, ...], ...]


def load_camera_scene_inputs(
    recipe_path: str | Path,
    validation_path: str | Path,
    scene_path: str | Path,
    layout_path: str | Path,
) -> CameraSceneInputs:
    """Load the actor contract and required indoor layout manifest."""

    recipe_path = Path(recipe_path).expanduser().resolve()
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if isinstance(recipe, dict) and "actors" in recipe:
        actors = load_multi_actor_scene_metadata(recipe_path, validation_path, scene_path)
    else:
        single = load_actor_scene_metadata(recipe_path, validation_path, scene_path)
        actors = MultiActorSceneMetadata(actors=(single,))
    resolved_layout = Path(layout_path).expanduser().resolve(strict=True)
    layout = load_scene_layout(resolved_layout)
    return CameraSceneInputs(actors=actors, layout=layout)
