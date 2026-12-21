"""Configuration for end-to-end procedural indoor scene generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IndoorPipelineConfig:
    """Native Infinigen environment and orchestration policy."""

    seed: int
    room_type: str | None = None
    room_area_m2: float | None = None
    use_stock_doors: bool = False
    overwrite: bool = False
    resume: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if self.room_type not in {
            None,
            "LivingRoom",
            "Bedroom",
            "Kitchen",
            "DiningRoom",
            "Bathroom",
        }:
            raise ValueError(f"unsupported indoor room type: {self.room_type}")
        if self.room_area_m2 is not None and self.room_area_m2 <= 0:
            raise ValueError("room_area_m2 must be positive")
        if self.room_area_m2 is not None and self.room_type is None:
            raise ValueError("room_area_m2 requires room_type")
        if not isinstance(self.overwrite, bool) or not isinstance(self.resume, bool):
            raise TypeError("overwrite and resume must be booleans")
        if self.overwrite and self.resume:
            raise ValueError("overwrite and resume are mutually exclusive")

    def to_document(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IndoorStagePaths:
    """Work-owned paths for one resumable indoor stage."""

    root: Path
    output: Path
    marker: Path
    log: Path


__all__ = ["IndoorPipelineConfig", "IndoorStagePaths"]
