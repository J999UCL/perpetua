# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""SMPL-X body-envelope definitions and generated-motion measurements.

This module is deliberately independent of Blender. Scene assembly measures the
generated actor and passes one :class:`GeneratedEnvelopeSample` per frame to the
pure verifier below.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

__all__ = [
    "AUDITED_SMPLX_ENVELOPE",
    "GeneratedEnvelopeSample",
    "GeneratedEnvelopeSummary",
    "SMPLXEnvelopeSpec",
    "summarize_generated_envelope",
]

_PINNED_MODEL_SHA256 = (
    "d88e81cb46fcd4f4bb9c7dd660bf6fd66910a265e2788e7281d6090503d96f13"
)
_AUDITED_BODY_VARIANTS = ("female", "male", "neutral")
_MAXIMUM_HORIZONTAL_REACH_METRES = 0.9161065937176676
_MAXIMUM_GROUNDED_BODY_HEIGHT_METRES = 2.20
# The generated SMPL-X mesh is evaluated by Blender after the route has been
# planned. Reserve one additional millimetre so the navigation envelope stays
# conservative across that numeric conversion.
_RADIAL_SAFETY_MARGIN_METRES = 0.151
_HEADROOM_SAFETY_MARGIN_METRES = 0.30

ModelFileHasher = Callable[[Path], str]


def _positive_finite(value: float, name: str) -> float:
    number = float(value)
    if not (number > 0.0 and number < float("inf")):
        raise ValueError(f"{name} must be finite and positive")
    return number


def _non_negative_finite(value: float, name: str) -> float:
    number = float(value)
    if not (0.0 <= number < float("inf")):
        raise ValueError(f"{name} must be finite and non-negative")
    return number


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class SMPLXEnvelopeSpec:
    """Audited conservative envelope for the pinned SMPL-X body model."""

    model_sha256: str = _PINNED_MODEL_SHA256
    maximum_horizontal_pelvis_to_vertex_reach: float = (
        _MAXIMUM_HORIZONTAL_REACH_METRES
    )
    maximum_grounded_body_height: float = _MAXIMUM_GROUNDED_BODY_HEIGHT_METRES
    radial_safety_margin: float = _RADIAL_SAFETY_MARGIN_METRES
    headroom_safety_margin: float = _HEADROOM_SAFETY_MARGIN_METRES
    audited_body_variants: tuple[str, ...] = _AUDITED_BODY_VARIANTS

    def __post_init__(self) -> None:
        if self.model_sha256 != _PINNED_MODEL_SHA256:
            raise ValueError(
                "model_sha256 must match the pinned SMPL-X model: "
                f"expected {_PINNED_MODEL_SHA256}, got {self.model_sha256!r}"
            )
        for name in (
            "maximum_horizontal_pelvis_to_vertex_reach",
            "maximum_grounded_body_height",
            "radial_safety_margin",
            "headroom_safety_margin",
        ):
            object.__setattr__(self, name, _positive_finite(getattr(self, name), name))
        if tuple(self.audited_body_variants) != _AUDITED_BODY_VARIANTS:
            raise ValueError(
                "audited_body_variants must be exactly female, male, and neutral"
            )
        object.__setattr__(self, "audited_body_variants", _AUDITED_BODY_VARIANTS)

    @classmethod
    def from_model_file(
        cls,
        model_path: str | Path,
        *,
        hasher: ModelFileHasher | None = None,
    ) -> "SMPLXEnvelopeSpec":
        """Create the audited spec after verifying the pinned model file."""

        path = Path(model_path)
        observed_sha256 = (hasher or _sha256_file)(path)
        if observed_sha256 != _PINNED_MODEL_SHA256:
            raise ValueError(
                "SMPL-X model SHA-256 mismatch: "
                f"expected {_PINNED_MODEL_SHA256}, got {observed_sha256!r}"
            )
        return cls(model_sha256=observed_sha256)

    @property
    def horizontal_radius(self) -> float:
        return (
            self.maximum_horizontal_pelvis_to_vertex_reach
            + self.radial_safety_margin
        )

    @property
    def minimum_headroom(self) -> float:
        return self.maximum_grounded_body_height + self.headroom_safety_margin

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible provenance, measurements, and derived limits."""

        return {
            "model_sha256": self.model_sha256,
            "audited_body_variants": list(self.audited_body_variants),
            "maximum_horizontal_pelvis_to_vertex_reach_metres": (
                self.maximum_horizontal_pelvis_to_vertex_reach
            ),
            "maximum_grounded_body_height_metres": (
                self.maximum_grounded_body_height
            ),
            "radial_safety_margin_metres": self.radial_safety_margin,
            "headroom_safety_margin_metres": self.headroom_safety_margin,
            "horizontal_radius_metres": self.horizontal_radius,
            "minimum_headroom_metres": self.minimum_headroom,
        }


AUDITED_SMPLX_ENVELOPE = SMPLXEnvelopeSpec()


@dataclass(frozen=True)
class GeneratedEnvelopeSample:
    """Measured root-relative actor envelope at one generated frame."""

    frame: int
    horizontal_radius: float
    grounded_body_height: float

    def __post_init__(self) -> None:
        if isinstance(self.frame, bool) or not isinstance(self.frame, int):
            raise TypeError("frame must be an integer")
        object.__setattr__(
            self,
            "horizontal_radius",
            _non_negative_finite(self.horizontal_radius, "horizontal_radius"),
        )
        object.__setattr__(
            self,
            "grounded_body_height",
            _non_negative_finite(self.grounded_body_height, "grounded_body_height"),
        )


@dataclass(frozen=True)
class GeneratedEnvelopeSummary:
    """Observed body-envelope measurements over all supplied frames."""

    samples: tuple[GeneratedEnvelopeSample, ...]
    maximum_horizontal_radius: float
    maximum_horizontal_radius_frame: int
    maximum_grounded_body_height: float
    maximum_grounded_body_height_frame: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "maximum_horizontal_radius": self.maximum_horizontal_radius,
            "maximum_horizontal_radius_frame": self.maximum_horizontal_radius_frame,
            "maximum_grounded_body_height": self.maximum_grounded_body_height,
            "maximum_grounded_body_height_frame": (
                self.maximum_grounded_body_height_frame
            ),
            "samples": [
                {
                    "frame": sample.frame,
                    "horizontal_radius": sample.horizontal_radius,
                    "grounded_body_height": sample.grounded_body_height,
                }
                for sample in self.samples
            ],
        }


def summarize_generated_envelope(
    samples: Iterable[GeneratedEnvelopeSample],
) -> GeneratedEnvelopeSummary:
    """Summarize generated body extents without treating them as rejection limits."""

    measured = tuple(samples)
    if not measured:
        raise ValueError("at least one generated envelope sample is required")
    if any(not isinstance(sample, GeneratedEnvelopeSample) for sample in measured):
        raise TypeError("samples must contain only GeneratedEnvelopeSample values")

    frames = tuple(sample.frame for sample in measured)
    if any(current <= previous for previous, current in zip(frames, frames[1:])):
        raise ValueError("sample frames must be strictly increasing")

    radius_sample = max(measured, key=lambda sample: sample.horizontal_radius)
    height_sample = max(measured, key=lambda sample: sample.grounded_body_height)
    return GeneratedEnvelopeSummary(
        samples=measured,
        maximum_horizontal_radius=radius_sample.horizontal_radius,
        maximum_horizontal_radius_frame=radius_sample.frame,
        maximum_grounded_body_height=height_sample.grounded_body_height,
        maximum_grounded_body_height_frame=height_sample.frame,
    )
