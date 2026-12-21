from __future__ import annotations

import importlib
from collections import Counter
from pathlib import Path

import pytest

from perpetua.pipelines.indoor import manifest as manifest_module
from perpetua.pipelines.indoor.config import (
    load_indoor_manifest_config,
)
from perpetua.pipelines.indoor.manifest import (
    ROOM_TYPES,
    apply_pipeline_overrides,
    load_manifest,
)
from perpetua.pipelines.indoor.seeds import IndoorSeedPlan


def _sampling_manifest(
    tmp_path: Path,
    *,
    seed: int = 731,
    room_type: str = '"random"',
    lens_mm: str = "[35.0, 50.0]",
) -> tuple[Path, Path]:
    source = Path("configs/runs/indoor/single-room-full.toml").resolve()
    text = source.read_text(encoding="utf-8")
    text = text.replace('seed = "random"', f"seed = {seed}")
    text = text.replace('room_type = "LivingRoom"', f"room_type = {room_type}")
    text = text.replace("lens_mm = 50.0", f"lens_mm = {lens_mm}")
    manifest = tmp_path / "sampling.toml"
    manifest.write_text(text, encoding="utf-8")
    return manifest, source.parent


def test_manifest_sampling_is_deterministic_and_preserves_specs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, config_base = _sampling_manifest(tmp_path)

    first = load_manifest(source, config_base=config_base)
    second = load_manifest(source, config_base=config_base)

    assert first.room_type == second.room_type
    assert first.lens_mm == second.lens_mm
    assert first.room_type in ROOM_TYPES
    assert 35.0 <= first.lens_mm <= 50.0
    assert first.room_type_spec == "random"
    assert first.lens_mm_spec == (35.0, 50.0)
    assert first.resolved_settings_document() == {
        "schema_version": 1,
        "master_seed": 731,
        "seed_source": "explicit",
        "room_type": first.room_type,
        "lens_mm": first.lens_mm,
        "sampling": {
            "room_type": "random",
            "lens_mm": [35.0, 50.0],
        },
    }
    monkeypatch.setenv("PERPETUA_DATA_ROOT", str(tmp_path / "data"))
    config = load_indoor_manifest_config(
        first,
        run_root=tmp_path / "run",
    )
    assert config.camera is not None
    assert config.camera.view_count == 4
    assert config.camera.lens_mm == first.lens_mm


@pytest.mark.parametrize("room_type", ROOM_TYPES)
def test_manifest_accepts_each_canonical_room_and_scalar_lens(
    tmp_path: Path,
    room_type: str,
) -> None:
    source, config_base = _sampling_manifest(
        tmp_path,
        room_type=f'"{room_type}"',
        lens_mm="42.0",
    )

    manifest = load_manifest(source, config_base=config_base)

    assert manifest.room_type == room_type
    assert manifest.room_type_spec == room_type
    assert manifest.lens_mm == 42.0
    assert manifest.lens_mm_spec == 42.0


@pytest.mark.parametrize("room_type", ['"Office"', '"living-room"', '""'])
def test_manifest_rejects_noncanonical_rooms(
    tmp_path: Path,
    room_type: str,
) -> None:
    source, config_base = _sampling_manifest(tmp_path, room_type=room_type)

    with pytest.raises(ValueError, match="pipeline.room_type must be one of"):
        load_manifest(source, config_base=config_base)


@pytest.mark.parametrize(
    "lens_mm",
    ("[50.0, 35.0]", "[35.0]", "[0.0, 50.0]", "[35.0, 50.0, 65.0]"),
)
def test_manifest_rejects_invalid_lens_ranges(
    tmp_path: Path,
    lens_mm: str,
) -> None:
    source, config_base = _sampling_manifest(tmp_path, lens_mm=lens_mm)

    with pytest.raises(ValueError, match="pipeline.lens_mm range"):
        load_manifest(source, config_base=config_base)


def test_random_room_sampling_is_statistically_uniform(tmp_path: Path) -> None:
    source, config_base = _sampling_manifest(tmp_path, seed=0)
    manifest = load_manifest(source, config_base=config_base)

    counts = Counter(
        apply_pipeline_overrides(manifest, (f"pipeline.seed={seed}",))[0].room_type
        for seed in range(5_000)
    )

    assert set(counts) == set(ROOM_TYPES)
    assert all(850 <= counts[room_type] <= 1_150 for room_type in ROOM_TYPES)


def test_sampling_resolves_again_when_master_seed_is_overridden(
    tmp_path: Path,
) -> None:
    source, config_base = _sampling_manifest(tmp_path)
    manifest = load_manifest(source, config_base=config_base)

    first, _ = apply_pipeline_overrides(manifest, ("pipeline.seed=991",))
    second, _ = apply_pipeline_overrides(manifest, ("pipeline.seed=991",))

    assert first.room_type == second.room_type
    assert first.lens_mm == second.lens_mm
    assert first.room_type_spec == "random"
    assert first.lens_mm_spec == (35.0, 50.0)


def test_manifest_random_seed_and_overrides_resolve_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = Path("configs/runs/indoor/single-room-full.toml").resolve()
    monkeypatch.setattr(manifest_module, "random_master_seed", lambda: 111)
    manifest = load_manifest(source)

    assert manifest.seed == 111
    assert manifest.seed_source == "random"

    explicit, remaining = apply_pipeline_overrides(
        manifest, ("pipeline.seed=42",)
    )
    assert remaining == ()
    assert explicit.seed == 42
    assert explicit.seed_source == "explicit"

    monkeypatch.setattr(manifest_module, "random_master_seed", lambda: 222)
    randomised, remaining = apply_pipeline_overrides(
        explicit, ("pipeline.seed=random",)
    )
    assert remaining == ()
    assert randomised.seed == 222
    assert randomised.seed_source == "random"


def test_omitted_manifest_seed_defaults_to_random(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = Path("configs/runs/indoor/single-room-full.toml").resolve()
    manifest_text = source.read_text(encoding="utf-8").replace(
        'seed = "random"\n', ""
    )
    copy = tmp_path / "run.toml"
    copy.write_text(manifest_text, encoding="utf-8")
    monkeypatch.setattr(manifest_module, "random_master_seed", lambda: 333)

    manifest = load_manifest(copy, config_base=source.parent)

    assert manifest.seed == 333
    assert manifest.seed_source == "random"


def test_manifest_composes_indoor_components_and_typed_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data"
    monkeypatch.setenv("PERPETUA_DATA_ROOT", str(data_root))
    (tmp_path / "environment.toml").write_text(
        """
[indoor]
mode = "single_room"
use_stock_doors = true
""",
        encoding="utf-8",
    )
    (tmp_path / "route.toml").write_text(
        "[route]\n\n[adam_route]\niterations = 20\n",
        encoding="utf-8",
    )
    (tmp_path / "actor.toml").write_text(
        """
[actor]
prompt_frames = 120
""",
        encoding="utf-8",
    )
    (tmp_path / "camera-base.toml").write_text("lens_mm = 35.0\n", encoding="utf-8")
    (tmp_path / "camera.toml").write_text(
        '[camera]\ndefaults_file = "camera-base.toml"\ndevice = "cuda:0"\n',
        encoding="utf-8",
    )
    (tmp_path / "render.toml").write_text("[render]\n", encoding="utf-8")
    (tmp_path / "tracking.toml").write_text("[tracking]\n", encoding="utf-8")
    manifest = tmp_path / "single-room-full.toml"
    manifest.write_text(
        """
[pipeline]
kind = "indoor"
name = "single-room-full"
frame_count = 120
actor_count = 3
view_count = 2
seed = 99
room_type = "LivingRoom"
room_area_m2 = 80.0
lens_mm = 42.0
image_width = 520
image_height = 520
render_samples = 16
points_per_view = 4096
actor_fraction = 0.4
scene_stages = ["environment", "route", "actor", "camera", "package"]
post_stages = ["render", "track"]

[stages]
environment = "environment.toml"
route = "route.toml"
actor = "actor.toml"
camera = "camera.toml"

[postprocess]
render = "render.toml"
tracking = "tracking.toml"
""",
        encoding="utf-8",
    )

    module = importlib.import_module(
        "perpetua.pipelines.indoor.config"
    )
    loader = getattr(module, "load_indoor_manifest_config", None)
    assert callable(loader), "load_indoor_manifest_config is not implemented"

    config = loader(
        manifest,
        run_root=tmp_path / "runs" / "single-room-a",
        overrides=(),
    )

    seeds = IndoorSeedPlan.from_master(99, source="explicit")
    assert config.indoor.seed == seeds.environment
    assert config.indoor.room_type == "LivingRoom"
    assert config.indoor.room_area_m2 == 80.0
    assert config.frame_count == 120
    assert config.run.stages == ("environment", "route", "actor", "camera", "package")
    assert config.adam_route.total_frames == 120
    assert config.adam_route.actor_count == 3
    assert config.adam_route.seed == seeds.route
    assert config.actor.seed == seeds.actor
    assert config.camera.start_frame == 1
    assert config.camera.end_frame == 120
    assert config.camera.view_count == 2
    assert config.camera.seed == seeds.camera
    assert config.camera.lens_mm == 42.0
    assert config.camera.resolution == (520, 520)
    assert config.run.output_dir == (tmp_path / "runs" / "single-room-a" / "scene")
    assert config.run.work_dir == (tmp_path / "runs" / "single-room-a" / "scene-work")
    assert config.runtime.blender == Path("/opt/blender/blender")
    assert config.runtime.smplx_addon_zip == (
        data_root / "assets/smplx/smplx-models.zip"
    )


def test_manifest_rejects_route_owned_frame_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PERPETUA_DATA_ROOT", str(tmp_path / "data"))
    (tmp_path / "environment.toml").write_text(
        '[indoor]\nmode = "single_room"\nseed = 1\nroom_type = "LivingRoom"\n',
        encoding="utf-8",
    )
    (tmp_path / "route.toml").write_text(
        "[route]\n\n[adam_route]\ntotal_frames = 60\n",
        encoding="utf-8",
    )
    (tmp_path / "actor.toml").write_text("[actor]\n", encoding="utf-8")
    manifest = tmp_path / "run.toml"
    manifest.write_text(
        """
[pipeline]
kind = "indoor"
name = "route-only"
frame_count = 120
actor_count = 4
view_count = 4
seed = 1
room_type = "LivingRoom"
room_area_m2 = 100.0
lens_mm = 50.0
image_width = 520
image_height = 520
render_samples = 16
points_per_view = 5120
actor_fraction = 0.3
scene_stages = ["route"]
post_stages = []

[stages]
environment = "environment.toml"
route = "route.toml"
actor = "actor.toml"

[postprocess]

[inputs]
environment = "environment"
""",
        encoding="utf-8",
    )
    environment = tmp_path / "environment"
    environment.mkdir()
    with pytest.raises(ValueError, match="frame_count"):
        load_indoor_manifest_config(
            manifest,
            run_root=tmp_path / "run",
            overrides=(),
        )
