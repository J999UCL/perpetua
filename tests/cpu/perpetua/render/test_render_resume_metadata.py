from __future__ import annotations

from pathlib import Path

import pytest

from perpetua.pipelines.shared.render.metadata import (
    atomic_write_json,
    config_record,
    prepare_manifest,
    record_digest,
)


def _request(*, package_sha: str, samples: int = 16) -> dict[str, object]:
    return {
        "schema_version": 2,
        "scene_package": {"path": "/run/scene/scene_package.json", "sha256": package_sha},
        "scene_path": "/run/scene/scene.blend",
        "scene_sha256": "1" * 64,
        "camera_names": ["Camera_View0"],
        "start_frame": 1,
        "end_frame": 240,
        "fps": 30.0,
        "output_fps": 30,
        "width": 512,
        "height": 512,
        "samples": samples,
        "min_samples": 1,
        "exr_reader_python": "/opt/python",
        "device_type": "CUDA",
        "denoise_mode": "OPTIX",
        "displacement_mode": "BUMP_ONLY",
        "chunk_size": 120,
        "output_passes": ["Image", "Depth", "IndexOB"],
        "encode_mpeg4": True,
        "ffmpeg_path": "/usr/bin/ffmpeg",
        "mpeg4_quality": 18,
        "persistent_data": True,
        "static_preprocess": True,
        "static_culling": True,
        "culling_margin_m": 1.0,
        "capture_actor_surfaces": True,
    }


class _Config:
    def __init__(self, root: Path) -> None:
        self.output_root = root
        self.overwrite = False
        self.resume = True
        self.chunks = ((1, 120), (121, 240))
        self.camera_names = ("Camera_View0",)
        self.capture_actor_surfaces = True


def _manifest(config: _Config, request: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": 2,
        "status": "complete",
        "config": request,
        "completed_chunks": ["000001-000120", "000121-000240"],
        "finalized_cameras": ["Camera_View0"],
        "actor_surfaces": {"path": "actor_surfaces/manifest.json", "sha256": "2" * 64},
    }


def test_resume_uses_stored_config_when_only_provenance_hashes_change(tmp_path: Path) -> None:
    config = _Config(tmp_path)
    original = _request(package_sha="a" * 64)
    atomic_write_json(tmp_path / "render_manifest.json", _manifest(config, original))

    loaded = prepare_manifest(config, _request(package_sha="b" * 64))

    assert loaded["config"] == original
    assert record_digest(loaded["config"]) == record_digest(original)


def test_resume_rejects_semantic_render_change(tmp_path: Path) -> None:
    config = _Config(tmp_path)
    original = _request(package_sha="a" * 64)
    atomic_write_json(tmp_path / "render_manifest.json", _manifest(config, original))

    with pytest.raises(ValueError, match="resume configuration"):
        prepare_manifest(config, _request(package_sha="b" * 64, samples=32))


def test_resume_config_record_does_not_hash_provenance(tmp_path: Path, monkeypatch) -> None:
    from perpetua.pipelines.shared.render import metadata
    from perpetua.pipelines.shared.render.config import RenderConfig

    scene = tmp_path / "scene.blend"
    scene.write_bytes(b"scene")
    package = tmp_path / "scene_package.json"
    package.write_text("{}", encoding="utf-8")
    python = tmp_path / "python"
    python.write_text("", encoding="utf-8")
    python.chmod(0o755)
    config = RenderConfig(
        scene_path=scene,
        scene_package_manifest=package,
        output_root=tmp_path / "render",
        camera_names=("Camera_View0",),
        start_frame=1,
        end_frame=2,
        fps=30,
        width=512,
        height=512,
        samples=1,
        exr_reader_python=python,
        resume=True,
    )
    monkeypatch.setattr(
        metadata,
        "file_sha256",
        lambda _path: pytest.fail("resume hashed provenance"),
    )

    record = config_record(config, include_provenance=False)

    assert "scene_sha256" not in record
    assert record["scene_package"] == {"path": str(package)}
