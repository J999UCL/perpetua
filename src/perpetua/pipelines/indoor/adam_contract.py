"""Actor-stage contracts for dense Adam indoor routes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from perpetua.pipelines.shared.kimodo.model import (
    blender_to_kimodo_points,
)


@dataclass(frozen=True)
class AdamActorRoute:
    """One actor's dense, frame-aligned Adam trajectory."""

    positions_world: np.ndarray
    clearance_metres: np.ndarray
    smooth_root_2d: np.ndarray
    first_heading_angle: float
    support_height: float
    room_ids: tuple[str, ...] = ()

    @property
    def frames(self) -> tuple[int, ...]:
        return tuple(range(len(self.positions_world)))

    @property
    def waypoint_frames(self) -> tuple[int, ...]:
        return self.frames

    @property
    def waypoint_world(self) -> np.ndarray:
        return self.positions_world

    @property
    def route_world(self) -> np.ndarray:
        return self.positions_world

    def to_document(self) -> dict[str, Any]:
        return {
            "route_mode": "local",
            "rooms": list(self.room_ids),
            "route_world": self.positions_world.tolist(),
            "waypoint_frames": list(self.frames),
            "waypoint_world": self.positions_world.tolist(),
            "waypoint_clearance": self.clearance_metres.tolist(),
            "smooth_root_2d": self.smooth_root_2d.tolist(),
            "first_heading_angle": self.first_heading_angle,
            "support_height": self.support_height,
            "portals": [],
        }


@dataclass(frozen=True)
class AdamActorRoutes:
    trajectories_world: np.ndarray
    clearance_metres: np.ndarray
    layer: int
    diagnostics: dict[str, object]

    def __post_init__(self) -> None:
        trajectories = np.asarray(self.trajectories_world, dtype=np.float64)
        clearance = np.asarray(self.clearance_metres, dtype=np.float64)
        if trajectories.ndim != 3 or trajectories.shape[2] != 3:
            raise ValueError("Adam routes must have shape (actors, frames, 3)")
        if trajectories.shape[:2] != clearance.shape or trajectories.shape[1] < 2:
            raise ValueError("Adam route trajectory and clearance shapes do not match")
        if not np.all(np.isfinite(trajectories)) or not np.all(np.isfinite(clearance)):
            raise ValueError("Adam routes must contain finite values")
        object.__setattr__(self, "trajectories_world", trajectories)
        object.__setattr__(self, "clearance_metres", clearance)

    @classmethod
    def load(cls, path: str | Path) -> "AdamActorRoutes":
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if document.get("planner") not in {"adam", "adam_preview"}:
            raise ValueError("route artifact is not an Adam route plan")
        return cls(
            trajectories_world=np.asarray(document["trajectories_world"]),
            clearance_metres=np.asarray(document["clearance_metres"]),
            layer=int(document["layer"]),
            diagnostics=dict(document["diagnostics"]),
        )

    def actor_route(self, actor_index: int) -> AdamActorRoute:
        if not 0 <= actor_index < len(self.trajectories_world):
            raise IndexError("actor index is outside the Adam route population")
        points = self.trajectories_world[actor_index]
        kimodo_points = blender_to_kimodo_points((points - points[0]).astype(np.float32))
        root_2d = kimodo_points[:, (0, 2)]
        tangent = np.diff(root_2d, axis=0)
        moving = np.flatnonzero(np.linalg.norm(tangent, axis=1) > 1e-8)
        first = tangent[moving[0]] if len(moving) else np.array((1.0, 0.0))
        return AdamActorRoute(
            positions_world=points,
            clearance_metres=self.clearance_metres[actor_index],
            smooth_root_2d=root_2d,
            first_heading_angle=float(np.arctan2(first[1], first[0])),
            support_height=float(np.median(points[:, 2])),
            room_ids=tuple(self.diagnostics.get("planning_room_ids", ()) or ()),
        )
