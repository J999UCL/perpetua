"""Named seed derivation for one indoor pipeline run."""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

SEED_DERIVATION = "ppt-indoor-sha256-v2"
MAX_SEED = 2**63 - 1
STAGE_SEED_BITS = 32


def random_master_seed() -> int:
    """Return one fresh signed-64-bit-compatible seed from OS entropy."""

    return secrets.randbits(63)


def derive_seed(master_seed: int, *components: str | int, bits: int = 63) -> int:
    """Derive one stable, domain-separated child seed."""

    if (
        isinstance(master_seed, bool)
        or not isinstance(master_seed, int)
        or not 0 <= master_seed <= MAX_SEED
    ):
        raise ValueError(f"master_seed must be in [0, {MAX_SEED}]")
    if not 1 <= bits <= 63:
        raise ValueError("bits must be in 1..63")
    if not components or any(
        isinstance(component, bool) or not isinstance(component, (str, int))
        for component in components
    ):
        raise TypeError("seed components must be nonempty strings or integers")
    payload = json.dumps(
        [SEED_DERIVATION, master_seed, list(components)],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return value & ((1 << bits) - 1)


@dataclass(frozen=True)
class IndoorSeedPlan:
    """The durable top-level random streams for one indoor run."""

    master: int
    source: Literal["random", "explicit"]
    environment: int
    route: int
    actor: int
    camera: int
    render: int
    tracking: int

    @classmethod
    def from_master(
        cls,
        master: int,
        *,
        source: Literal["random", "explicit"],
    ) -> "IndoorSeedPlan":
        if source not in ("random", "explicit"):
            raise ValueError("seed source must be random or explicit")
        derive_seed(master, "validate")
        return cls(
            master=master,
            source=source,
            environment=derive_seed(
                master, "stage", "environment", bits=STAGE_SEED_BITS
            ),
            route=derive_seed(master, "stage", "route", bits=STAGE_SEED_BITS),
            actor=derive_seed(master, "stage", "actor", bits=STAGE_SEED_BITS),
            camera=derive_seed(master, "stage", "camera", bits=STAGE_SEED_BITS),
            render=derive_seed(master, "stage", "render", bits=STAGE_SEED_BITS),
            tracking=derive_seed(
                master, "stage", "tracking", bits=STAGE_SEED_BITS
            ),
        )

    def to_document(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "derivation": SEED_DERIVATION,
            "source": self.source,
            "master_seed": self.master,
            "stage_seeds": {
                "environment": self.environment,
                "route": self.route,
                "actor": self.actor,
                "camera": self.camera,
                "render": self.render,
                "tracking": self.tracking,
            },
        }

    @classmethod
    def from_document(cls, document: Mapping[str, object]) -> "IndoorSeedPlan":
        if set(document) != {
            "schema_version",
            "derivation",
            "source",
            "master_seed",
            "stage_seeds",
        }:
            raise ValueError("seed manifest has unexpected fields")
        if document["schema_version"] != 1 or document["derivation"] != SEED_DERIVATION:
            raise ValueError("seed manifest uses an unsupported schema")
        source = document["source"]
        if source not in ("random", "explicit"):
            raise ValueError("seed manifest source must be random or explicit")
        master = document["master_seed"]
        if isinstance(master, bool) or not isinstance(master, int):
            raise ValueError("seed manifest master_seed must be an integer")
        stage_seeds = document["stage_seeds"]
        if not isinstance(stage_seeds, dict):
            raise ValueError("seed manifest stage_seeds must be a table")
        plan = cls.from_master(master, source=source)
        if plan.to_document() != dict(document):
            raise ValueError("seed manifest stage seeds do not match its master seed")
        return plan
