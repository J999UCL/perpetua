"""Indoor-owned run manifest contract."""

from __future__ import annotations

import math
import random
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from .seeds import MAX_SEED, derive_seed, random_master_seed

SCENE_STAGES = ("environment", "route", "actor", "camera", "package")
POST_STAGES = ("render", "track")
POSTPROCESS_CONFIGS = {"render": "render", "track": "tracking"}
MODAL_RESOURCE_STAGES = (*SCENE_STAGES, "render_track")
MODAL_GPU_TYPES = {
    "T4",
    "L4",
    "A10",
    "L40S",
    "A100",
    "A100-40GB",
    "A100-80GB",
    "RTX-PRO-6000",
    "H100",
    "H100!",
    "H200",
    "B200",
    "B200+",
    "B300",
}
_CPU_MODAL_STAGES = {"environment", "package"}
ROOM_TYPES = (
    "LivingRoom",
    "Bedroom",
    "DiningRoom",
    "Kitchen",
    "Bathroom",
)


@dataclass(frozen=True)
class IndoorManifest:
    source: Path
    config_base: Path
    name: str
    frame_count: int
    actor_count: int
    view_count: int
    seed: int
    seed_source: str
    room_type: str | None
    room_type_spec: str | None
    room_area_m2: float | None
    lens_mm: float
    lens_mm_spec: float | tuple[float, float]
    image_width: int
    image_height: int
    render_samples: int
    points_per_view: int
    actor_fraction: float
    scene_stages: tuple[str, ...]
    post_stages: tuple[str, ...]
    stage_configs: dict[str, Path]
    postprocess: dict[str, Path]
    inputs: dict[str, str]
    modal_resources: dict[str, str] | None

    @property
    def kind(self) -> str:
        return "indoor"

    def resolved_settings_document(self) -> dict[str, object]:
        """Return the batch-readable resolved scene sampling settings."""

        lens_spec: object = self.lens_mm_spec
        if isinstance(lens_spec, tuple):
            lens_spec = list(lens_spec)
        return {
            "schema_version": 1,
            "master_seed": self.seed,
            "seed_source": self.seed_source,
            "room_type": self.room_type,
            "lens_mm": self.lens_mm,
            "sampling": {
                "room_type": self.room_type_spec,
                "lens_mm": lens_spec,
            },
        }


def _table(document: dict[str, object], name: str) -> dict[str, object]:
    value = document.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"[{name}] table is required")
    return value


def _stages(value: object, allowed: tuple[str, ...], label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or any(
        not isinstance(item, str) for item in value
    ):
        raise ValueError(f"{label} must be a nonempty string array")
    result = tuple(value)
    if len(set(result)) != len(result) or any(item not in allowed for item in result):
        raise ValueError(f"{label} contains an unsupported or duplicate stage")
    positions = tuple(allowed.index(item) for item in result)
    if positions != tuple(sorted(positions)):
        raise ValueError(f"{label} must follow pipeline order")
    return result


def _paths(
    table: dict[str, object],
    *,
    expected: set[str],
    base: Path,
    label: str,
) -> dict[str, Path]:
    if set(table) != expected:
        missing = sorted(expected - set(table))
        extra = sorted(set(table) - expected)
        detail = ", ".join([*missing, *extra])
        raise ValueError(f"{label} must contain exactly: {detail}")
    result: dict[str, Path] = {}
    for name, value in table.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"{label}.{name} must be a path string")
        path = (base / value).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        result[name] = path
    return result


def _modal_resources(document: dict[str, object]) -> dict[str, str] | None:
    modal = document.get("modal")
    if modal is None:
        return None
    if not isinstance(modal, dict) or set(modal) != {"resources"}:
        raise ValueError("[modal] must contain exactly resources")
    resources = modal["resources"]
    if not isinstance(resources, dict) or set(resources) != set(MODAL_RESOURCE_STAGES):
        raise ValueError("[modal.resources] must define every pipeline stage")
    result = {str(stage): str(resource) for stage, resource in resources.items()}
    for stage, resource in result.items():
        if stage in _CPU_MODAL_STAGES:
            if resource != "cpu":
                raise ValueError(f"modal.resources.{stage} must be 'cpu'")
        elif resource not in MODAL_GPU_TYPES:
            raise ValueError(f"modal.resources.{stage} must name a supported Modal GPU")
    return result


_DATASET_FIELDS = {
    "frame_count",
    "actor_count",
    "view_count",
    "seed",
    "room_type",
    "room_area_m2",
    "lens_mm",
    "image_width",
    "image_height",
    "render_samples",
    "points_per_view",
    "actor_fraction",
}
_LEGACY_DATASET_PATHS = {
    "indoor.seed": "seed",
    "indoor.room_type": "room_type",
    "indoor.room_area_m2": "room_area_m2",
    "adam_route.actor_count": "actor_count",
    "adam_route.seed": "seed",
    "actor.seed": "seed",
    "camera.seed": "seed",
    "camera.lens_mm": "lens_mm",
    "camera.image_width": "image_width",
    "camera.image_height": "image_height",
    "render.width": "image_width",
    "render.height": "image_height",
    "render.samples": "render_samples",
    "tracking.points_per_view": "points_per_view",
    "tracking.actor_fraction": "actor_fraction",
    "tracking.seed": "seed",
}


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"pipeline.{name} must be a positive integer")
    return value


def _dataset_settings(pipeline: dict[str, object]) -> dict[str, object]:
    values: dict[str, object] = {
        name: pipeline.get(name) for name in _DATASET_FIELDS
    }
    for name in (
        "frame_count",
        "actor_count",
        "view_count",
        "image_width",
        "image_height",
        "render_samples",
        "points_per_view",
    ):
        values[name] = _positive_integer(values[name], name)
    seed = values["seed"]
    seed_source = "random" if seed in (None, "random") else "explicit"
    if seed_source == "random":
        seed = random_master_seed()
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed <= MAX_SEED
    ):
        raise ValueError(
            f"pipeline.seed must be an integer in [0, {MAX_SEED}] or 'random'"
        )
    values["seed"] = seed
    values["seed_source"] = seed_source
    room_type = values["room_type"]
    if room_type is not None and room_type not in (*ROOM_TYPES, "random"):
        choices = ", ".join((*ROOM_TYPES, "random"))
        raise ValueError(f"pipeline.room_type must be one of: {choices}")
    values["room_type_spec"] = room_type
    if room_type == "random":
        room_seed = derive_seed(seed, "manifest", "room_type")
        room_type = random.Random(room_seed).choice(ROOM_TYPES)
    values["room_type"] = room_type
    room_area = values["room_area_m2"]
    if room_area is not None:
        if room_type is None:
            raise ValueError("pipeline.room_area_m2 requires pipeline.room_type")
        room_area = float(room_area)
        if not math.isfinite(room_area) or room_area <= 0:
            raise ValueError("pipeline.room_area_m2 must be positive")
    values["room_area_m2"] = room_area
    lens_value = values["lens_mm"]
    if isinstance(lens_value, (list, tuple)):
        if len(lens_value) != 2 or any(isinstance(item, bool) for item in lens_value):
            raise ValueError("pipeline.lens_mm range must be [min, max]")
        try:
            lens_min, lens_max = (float(item) for item in lens_value)
        except (TypeError, ValueError) as error:
            raise ValueError("pipeline.lens_mm range must be [min, max]") from error
        if (
            not math.isfinite(lens_min)
            or not math.isfinite(lens_max)
            or lens_min <= 0
            or lens_min >= lens_max
        ):
            raise ValueError(
                "pipeline.lens_mm range must contain positive min < max"
            )
        lens_spec: float | tuple[float, float] = (lens_min, lens_max)
        lens_seed = derive_seed(seed, "manifest", "lens_mm")
        lens = random.Random(lens_seed).uniform(lens_min, lens_max)
    else:
        if isinstance(lens_value, bool):
            raise ValueError("pipeline.lens_mm must be positive or [min, max]")
        try:
            lens = float(lens_value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "pipeline.lens_mm must be positive or [min, max]"
            ) from error
        if not math.isfinite(lens) or lens <= 0:
            raise ValueError("pipeline.lens_mm must be positive or [min, max]")
        lens_spec = lens
    values["lens_mm"] = lens
    values["lens_mm_spec"] = lens_spec
    fraction = float(values["actor_fraction"])
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("pipeline.actor_fraction must be in (0, 1)")
    values["actor_fraction"] = fraction
    return values


def load_manifest(
    path: str | Path,
    *,
    config_base: str | Path | None = None,
) -> IndoorManifest:
    """Load one indoor manifest without interpreting any stage configuration."""

    source = Path(path).expanduser().resolve(strict=True)
    base = (
        source.parent
        if config_base is None
        else Path(config_base).expanduser().resolve(strict=True)
    )
    document = tomllib.loads(source.read_text(encoding="utf-8"))
    if set(document) - {"pipeline", "stages", "postprocess", "inputs", "modal"}:
        raise ValueError("indoor manifest has unsupported tables")
    pipeline = _table(document, "pipeline")
    required = {
        "kind",
        "name",
        "scene_stages",
        "post_stages",
        *(_DATASET_FIELDS - {"seed"}),
    } - {"room_type", "room_area_m2"}
    if not required <= set(pipeline) or set(pipeline) - required - {
        "seed",
        "room_type",
        "room_area_m2",
    }:
        raise ValueError("indoor [pipeline] has unsupported settings")
    if pipeline.get("kind") != "indoor":
        raise ValueError("indoor manifest requires pipeline.kind = 'indoor'")
    name = pipeline.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("pipeline.name must be a nonempty string")
    dataset = _dataset_settings(pipeline)
    scene_stages = _stages(pipeline.get("scene_stages"), SCENE_STAGES, "scene_stages")
    post_value = pipeline.get("post_stages")
    post_stages = () if post_value == [] else _stages(post_value, POST_STAGES, "post_stages")
    if post_stages != tuple(stage for stage in POST_STAGES if stage in post_stages):
        raise ValueError("post_stages must follow render, track order")
    if post_stages and scene_stages[-1] != "package":
        raise ValueError("indoor post-processing requires package as the final scene stage")
    stage_table = _table(document, "stages")
    required_stages = set(scene_stages) - {"package"}
    available_stages = set(SCENE_STAGES) - {"package"}
    if not required_stages <= set(stage_table) or set(stage_table) - available_stages:
        raise ValueError("[stages] must provide selected stages and only known stage configs")
    stage_configs = _paths(
        stage_table,
        expected=set(stage_table),
        base=base,
        label="[stages]",
    )
    postprocess = _paths(
        _table(document, "postprocess"),
        expected={POSTPROCESS_CONFIGS[stage] for stage in post_stages},
        base=base,
        label="[postprocess]",
    )
    inputs = dict(document.get("inputs", {}))
    if not isinstance(inputs, dict):
        raise ValueError("[inputs] must be a table")
    if any(name not in {"environment", "route", "actor"} or not isinstance(value, str) or not value for name, value in inputs.items()):
        raise ValueError("[inputs] contains an unsupported or empty path")
    return IndoorManifest(
        source=source,
        config_base=base,
        name=name,
        **dataset,
        scene_stages=scene_stages,
        post_stages=post_stages,
        stage_configs=stage_configs,
        postprocess=postprocess,
        inputs=dict(inputs),
        modal_resources=_modal_resources(document),
    )


def apply_pipeline_overrides(
    manifest: IndoorManifest,
    overrides: tuple[str, ...],
) -> tuple[IndoorManifest, tuple[str, ...]]:
    """Apply run-owned settings and return the remaining stage overrides."""

    values = {name: getattr(manifest, name) for name in _DATASET_FIELDS}
    values["room_type"] = manifest.room_type_spec
    values["lens_mm"] = manifest.lens_mm_spec
    remaining: list[str] = []
    for override in overrides:
        key = override.partition("=")[0]
        if key in _LEGACY_DATASET_PATHS:
            raise ValueError(
                f"{key} is run-owned; use pipeline.{_LEGACY_DATASET_PATHS[key]}"
            )
        if not override.startswith("pipeline."):
            remaining.append(override)
            continue
        key, separator, value_text = override.partition("=")
        name = key.removeprefix("pipeline.")
        if not separator or name not in _DATASET_FIELDS:
            raise ValueError(f"unsupported pipeline override: {override!r}")
        if name == "seed" and value_text == "random":
            values[name] = "random"
            continue
        try:
            values[name] = tomllib.loads(f"value = {value_text}")["value"]
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"invalid TOML override value for {key!r}") from error
    if len(remaining) == len(overrides):
        return manifest, tuple(remaining)
    validated = _dataset_settings(values)
    if not any(
        override.partition("=")[0] == "pipeline.seed" for override in overrides
    ):
        validated["seed_source"] = manifest.seed_source
    return replace(manifest, **validated), tuple(remaining)


__all__ = [
    "IndoorManifest",
    "MODAL_GPU_TYPES",
    "MODAL_RESOURCE_STAGES",
    "POST_STAGES",
    "ROOM_TYPES",
    "SCENE_STAGES",
    "apply_pipeline_overrides",
    "load_manifest",
]
