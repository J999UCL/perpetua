from __future__ import annotations

from pathlib import Path

import pytest


def _write(path: Path, text: str = "[stage]\n") -> None:
    path.write_text(text, encoding="utf-8")


def test_indoor_manifest_owns_its_stage_configurations(tmp_path: Path) -> None:
    from perpetua.pipelines.indoor.manifest import load_manifest

    for name in ("environment", "route", "actor", "camera", "render", "tracking"):
        _write(tmp_path / f"{name}.toml")
    manifest = tmp_path / "run.toml"
    manifest.write_text(
        """
[pipeline]
kind = "indoor"
name = "single-room"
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

[modal.resources]
environment = "cpu"
route = "T4"
actor = "A10"
camera = "T4"
package = "cpu"
render_track = "A10"
""",
        encoding="utf-8",
    )

    loaded = load_manifest(manifest)

    assert loaded.kind == "indoor"
    assert set(loaded.stage_configs) == {"environment", "route", "actor", "camera"}
    assert loaded.postprocess["render"] == tmp_path / "render.toml"
    assert loaded.modal_resources["render_track"] == "A10"


def test_indoor_manifest_requires_package_before_postprocessing(tmp_path: Path) -> None:
    from perpetua.pipelines.indoor.manifest import load_manifest

    for name in ("camera", "render"):
        _write(tmp_path / f"{name}.toml")
    manifest = tmp_path / "run.toml"
    manifest.write_text(
        """
[pipeline]
kind = "indoor"
name = "camera-preview"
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
scene_stages = ["camera"]
post_stages = ["render"]

[stages]
camera = "camera.toml"

[postprocess]
render = "render.toml"
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="package"):
        load_manifest(manifest)


def test_indoor_modal_resources_require_combined_render_track_stage(
    tmp_path: Path,
) -> None:
    from perpetua.pipelines.indoor.manifest import load_manifest

    for name in ("environment", "route", "actor", "camera", "render", "tracking"):
        _write(tmp_path / f"{name}.toml")
    manifest = tmp_path / "run.toml"
    manifest.write_text(
        """
[pipeline]
kind = "indoor"
name = "single-room"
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

[modal.resources]
environment = "cpu"
route = "T4"
actor = "A10"
camera = "T4"
package = "cpu"
render = "A10"
track = "cpu"
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="define every pipeline stage"):
        load_manifest(manifest)


def test_indoor_manifest_can_resolve_configs_from_deployed_source(
    tmp_path: Path,
) -> None:
    from perpetua.pipelines.indoor.manifest import load_manifest

    _write(tmp_path / "camera.toml")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    manifest = runtime / "submitted-manifest.toml"
    manifest.write_text(
        """
[pipeline]
kind = "indoor"
name = "camera-only"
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
scene_stages = ["camera"]
post_stages = []

[stages]
camera = "camera.toml"

[postprocess]
""",
        encoding="utf-8",
    )

    loaded = load_manifest(manifest, config_base=tmp_path)

    assert loaded.source == manifest
    assert loaded.config_base == tmp_path
    assert loaded.stage_configs["camera"] == tmp_path / "camera.toml"


def test_run_rejects_unsupported_pipeline_kind(tmp_path: Path) -> None:
    from perpetua.pipelines.run import _load_manifest

    manifest = tmp_path / "run.toml"
    manifest.write_text('[pipeline]\nkind = "outdoor"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="must be 'indoor'"):
        _load_manifest(manifest)
