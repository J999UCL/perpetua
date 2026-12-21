"""Deterministic render request, chunk, and resume metadata."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

from .config import RenderConfig

MANIFEST_NAME = "render_manifest.json"
CHUNKS_NAME = ".render-chunks"
CHUNK_MANIFEST_NAME = "chunk.json"
SCHEMA_VERSION = 2


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_record(
    config: RenderConfig,
    *,
    include_provenance: bool = True,
) -> dict[str, object]:
    if not config.scene_path.is_file():
        raise FileNotFoundError(config.scene_path)
    record = {
        "schema_version": SCHEMA_VERSION,
        "scene_package": (
            None
            if config.scene_package_manifest is None
            else {
                "path": str(config.scene_package_manifest),
                **(
                    {"sha256": file_sha256(config.scene_package_manifest)}
                    if include_provenance
                    else {}
                ),
            }
        ),
        "scene_path": str(config.scene_path),
        "camera_names": list(config.camera_names),
        "start_frame": config.start_frame,
        "end_frame": config.end_frame,
        "fps": config.fps,
        "output_fps": config.output_fps,
        "width": config.width,
        "height": config.height,
        "samples": config.samples,
        "min_samples": config.min_samples,
        "exr_reader_python": str(config.exr_reader_python),
        "device_type": config.device_type,
        "denoise_mode": config.denoise_mode.name,
        "displacement_mode": config.displacement_mode.name,
        "chunk_size": config.effective_chunk_size,
        "output_passes": list(config.output_passes),
        "encode_mpeg4": config.encode_mpeg4,
        "ffmpeg_path": config.ffmpeg_path,
        "mpeg4_quality": config.mpeg4_quality,
        "persistent_data": config.persistent_data,
        "static_preprocess": config.static_preprocess,
        "static_culling": config.static_culling,
        "culling_margin_m": config.culling_margin_m,
        "capture_actor_surfaces": config.capture_actor_surfaces,
    }
    if include_provenance:
        record["scene_sha256"] = file_sha256(config.scene_path)
    return record


def record_digest(record: dict[str, object]) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def resume_identity(record: dict[str, object]) -> dict[str, object]:
    """Return the settings that affect rendered output, excluding provenance hashes."""

    identity = dict(record)
    identity.pop("scene_sha256", None)
    scene_package = identity.get("scene_package")
    if isinstance(scene_package, dict):
        scene_package = dict(scene_package)
        scene_package.pop("sha256", None)
        identity["scene_package"] = scene_package
    return identity


def atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid render metadata at {path}: {exc}") from exc


def chunk_name(start_frame: int, end_frame: int) -> str:
    return f"{start_frame:06d}-{end_frame:06d}"


def chunk_root(config: RenderConfig, start_frame: int, end_frame: int) -> Path:
    return config.output_root / CHUNKS_NAME / chunk_name(start_frame, end_frame)


def chunk_config(
    config: RenderConfig,
    start_frame: int,
    end_frame: int,
) -> RenderConfig:
    return replace(
        config,
        output_root=chunk_root(config, start_frame, end_frame),
        start_frame=start_frame,
        end_frame=end_frame,
        chunk_size=None,
        resume=False,
        overwrite=False,
        encode_mpeg4=False,
    )


def chunk_marker(
    config: RenderConfig,
    config_digest: str,
    *,
    actor_surfaces_sha256: str | None,
) -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "config_digest": config_digest,
        "start_frame": config.start_frame,
        "end_frame": config.end_frame,
        "camera_names": list(config.camera_names),
        "actor_surfaces_sha256": actor_surfaces_sha256,
    }


def managed_paths(config: RenderConfig) -> list[Path]:
    paths = [
        config.output_root / MANIFEST_NAME,
        config.output_root / CHUNKS_NAME,
        config.output_root / "actor_surfaces",
    ]
    for camera_name in config.camera_names:
        paths.extend(
            [
                config.output_root / camera_name,
                config.output_root / f".{camera_name}.finalizing",
            ]
        )
    return paths


def remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def prepare_manifest(
    config: RenderConfig,
    request: dict[str, object],
) -> dict[str, object]:
    config.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = config.output_root / MANIFEST_NAME
    if config.overwrite:
        for path in managed_paths(config):
            remove_path(path)

    if manifest_path.exists():
        if not config.resume:
            raise FileExistsError(
                f"render manifest already exists at {manifest_path}; "
                "use --resume or --overwrite"
            )
        manifest = read_json(manifest_path)
        stored_config = manifest.get("config") if isinstance(manifest, dict) else None
        if (
            not isinstance(stored_config, dict)
            or resume_identity(stored_config) != resume_identity(request)
        ):
            raise ValueError(f"resume configuration does not match {manifest_path}")
        expected_keys = {
            "schema_version",
            "status",
            "config",
            "completed_chunks",
            "finalized_cameras",
            "actor_surfaces",
        }
        if (
            set(manifest) != expected_keys
            or manifest["schema_version"] != SCHEMA_VERSION
        ):
            raise ValueError(f"render manifest schema mismatch at {manifest_path}")
        if manifest["status"] not in {"rendering", "complete"}:
            raise ValueError(f"invalid render status in {manifest_path}")
        completed = manifest["completed_chunks"]
        finalized = manifest["finalized_cameras"]
        if (
            not isinstance(completed, list)
            or not all(isinstance(name, str) for name in completed)
            or len(completed) != len(set(completed))
        ):
            raise ValueError(f"invalid completed_chunks in {manifest_path}")
        if (
            not isinstance(finalized, list)
            or not all(isinstance(name, str) for name in finalized)
            or len(finalized) != len(set(finalized))
        ):
            raise ValueError(f"invalid finalized_cameras in {manifest_path}")
        expected_chunks = {chunk_name(start, end) for start, end in config.chunks}
        if not set(completed).issubset(expected_chunks):
            raise ValueError(f"unknown completed chunk in {manifest_path}")
        if not set(finalized).issubset(config.camera_names):
            raise ValueError(f"unknown finalized camera in {manifest_path}")
        if manifest["status"] == "complete" and (
            set(completed) != expected_chunks
            or set(finalized) != set(config.camera_names)
            or bool(manifest["actor_surfaces"]) != config.capture_actor_surfaces
        ):
            raise ValueError(f"incomplete contents marked complete in {manifest_path}")
        return manifest

    if config.resume:
        raise FileNotFoundError(
            f"cannot resume without render manifest {manifest_path}"
        )
    conflicts = [path for path in managed_paths(config)[1:] if path.exists()]
    if conflicts:
        raise FileExistsError(
            "managed render output exists without a manifest: "
            + ", ".join(str(path) for path in conflicts)
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "rendering",
        "config": request,
        "completed_chunks": [],
        "finalized_cameras": [],
        "actor_surfaces": None,
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def update_manifest(config: RenderConfig, manifest: dict[str, object]) -> None:
    atomic_write_json(config.output_root / MANIFEST_NAME, manifest)


__all__ = [
    "CHUNK_MANIFEST_NAME",
    "MANIFEST_NAME",
    "SCHEMA_VERSION",
    "atomic_write_json",
    "chunk_config",
    "chunk_marker",
    "chunk_name",
    "config_record",
    "file_sha256",
    "prepare_manifest",
    "read_json",
    "record_digest",
    "remove_path",
    "resume_identity",
    "update_manifest",
]
