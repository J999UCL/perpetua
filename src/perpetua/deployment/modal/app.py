"""Deployed Modal application for the indoor point-tracking pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import modal

from .image import (
    APP_NAME,
    ASSET_SECRET_NAME,
    DATA_ROOT,
    PIPELINE_ROOT,
    REGISTRY_SECRET_NAME,
    VOLUME_NAME,
    build_runtime_image,
    image_name,
    required_source_commits,
)
from .resources import stage_resource
from .runtime import activate_runtime, run_container_command, run_render_track_command
from .state import ModalRunSpec, ModalRunState

PIPELINE_COMMIT, INFINIGEN_COMMIT = required_source_commits()
IMAGE_NAME = image_name(PIPELINE_COMMIT, INFINIGEN_COMMIT)

app = modal.App(APP_NAME, tags={"owner": "perpetua", "project": "perpetua", "purpose": "evaluation"})
volume = modal.Volume.from_name(VOLUME_NAME)
registry_secret = modal.Secret.from_name(
    REGISTRY_SECRET_NAME,
    required_keys=["REGISTRY_USERNAME", "REGISTRY_PASSWORD"],
)
asset_secret = modal.Secret.from_name(ASSET_SECRET_NAME, required_keys=["HF_TOKEN"])
runtime_image = build_runtime_image(modal)
volume_mount = {str(DATA_ROOT): volume}


def _options(stage: str) -> dict[str, Any]:
    return {
        **stage_resource(stage).function_options(),
        "image": runtime_image,
        "volumes": volume_mount,
        "include_source": False,
    }


def _execute(command: Sequence[str], log_path: str) -> int:
    volume.reload()
    returncode = run_container_command(command, log_path)
    volume.commit()
    return returncode


@app.function(name="environment-stage", **_options("environment"))
def environment_stage(command: list[str], log_path: str) -> int:
    return _execute(command, log_path)


@app.function(name="route-stage", **_options("route"))
def route_stage(command: list[str], log_path: str) -> int:
    return _execute(command, log_path)


@app.function(name="actor-stage", **_options("actor"))
def actor_stage(command: list[str], log_path: str) -> int:
    return _execute(command, log_path)


@app.function(name="camera-stage", **_options("camera"))
def camera_stage(command: list[str], log_path: str) -> int:
    return _execute(command, log_path)


@app.function(name="package-stage", **_options("package"))
def package_stage(command: list[str], log_path: str) -> int:
    return _execute(command, log_path)


@app.function(name="render-track-stage", **_options("render_track"))
def render_track_stage(command: list[str], log_path: str) -> int:
    volume.reload()
    returncode = run_render_track_command(command, log_path)
    volume.commit()
    return returncode


@app.function(
    name="setup-assets",
    secrets=[registry_secret, asset_secret],
    **_options("assets"),
)
def setup_assets() -> dict[str, Any]:
    volume.reload()
    activate_runtime()
    from .assets import materialize_assets

    result = materialize_assets()
    volume.commit()
    return result


def _same_run(left: ModalRunSpec, right: ModalRunSpec) -> bool:
    left_document = left.as_dict()
    right_document = right.as_dict()
    ignored = {"resume", "upgrade_source"}
    if right.upgrade_source:
        ignored.update({"pipeline_commit", "infinigen_commit", "image_name"})
    for field in ignored:
        left_document.pop(field)
        right_document.pop(field)
    return left_document == right_document


def _controller(spec_document: dict[str, Any]) -> dict[str, str | None]:
    spec = ModalRunSpec.from_dict(spec_document)
    if spec.pipeline_commit != PIPELINE_COMMIT or spec.infinigen_commit != INFINIGEN_COMMIT:
        raise ValueError("run source revisions differ from the deployed Modal image")
    if spec.image_name != IMAGE_NAME:
        raise ValueError("run image name differs from the deployed Modal image")
    volume.reload()
    activate_runtime()
    from perpetua.deployment.modal.assets import require_assets_present
    from perpetua.pipelines.indoor.manifest import load_manifest
    from perpetua.pipelines.run import run_manifest

    state_path = spec.run_root / "modal-run.json"
    if state_path.is_file():
        state = ModalRunState.load(state_path)
        if not spec.resume or not _same_run(state.spec, spec):
            raise ValueError("Modal run directory already belongs to another submission")
        state.spec = spec
    else:
        if spec.resume:
            raise FileNotFoundError(state_path)
        state = ModalRunState(spec=spec)
    manifest = spec.run_root / "submitted-manifest.toml"
    if manifest.is_file():
        if manifest.read_text(encoding="utf-8") != spec.manifest_content:
            raise ValueError("submitted manifest differs from the durable run input")
    else:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(spec.manifest_content, encoding="utf-8")
    manifest_config_base = PIPELINE_ROOT / Path(spec.manifest_relative_path).parent
    submitted = load_manifest(manifest, config_base=manifest_config_base)
    if submitted.modal_resources != spec.stage_resources:
        raise ValueError("submitted manifest resources differ from the run specification")
    state.status = "running"
    state.error = None
    state.write()
    volume.commit()
    try:
        require_assets_present()
    except BaseException as error:
        state.status = "failed"
        state.error = str(error)
        state.write()
        volume.commit()
        raise

    if spec.upgrade_source and state.stages["package"].status == "complete":
        from perpetua.pipelines.shared.contracts.scene_package import (
            migrate_scene_package_v3,
        )

        migrate_scene_package_v3(spec.run_root / "scene")
        volume.commit()

    handles: dict[str, Callable[..., Any]] = {
        "environment": environment_stage,
        "route": route_stage,
        "actor": actor_stage,
        "camera": camera_stage,
        "package": package_stage,
        "render_track": render_track_stage,
    }

    def command_runner(stage: str, command: Sequence[str], log_path: Path) -> int:
        state.start(stage)
        state.write()
        volume.commit()
        started = time.monotonic()
        worker = handles[stage]
        resource = spec.stage_resources[stage]
        if resource != "cpu":
            worker = worker.with_options(gpu=resource)
        returncode = int(worker.remote(list(command), str(log_path)))
        elapsed = time.monotonic() - started
        volume.reload()
        if returncode:
            state.fail(stage, f"worker exited {returncode}", elapsed)
        else:
            state.complete(stage, elapsed)
        state.write()
        volume.commit()
        return returncode

    overrides = list(spec.overrides)
    if spec.resume:
        overrides.append("run.resume=true")
    try:
        result = run_manifest(
            manifest,
            run_root=spec.run_root,
            overrides=tuple(overrides),
            runtime_profile="deployed",
            dashboard=False,
            command_runner=command_runner,
            postprocess_resume=spec.resume,
            reuse_completed_scene_package=(
                spec.upgrade_source
                and state.stages["package"].status == "complete"
            ),
            manifest_config_base=manifest_config_base,
            resolved_seed_source=spec.seed_source,
        )
    except BaseException as error:
        stage = state.active_stage or "package"
        if state.stages[stage].status != "failed":
            state.fail(stage, str(error))
        state.write()
        volume.commit()
        raise
    if state.stages["package"].status != "complete":
        state.complete("package")
    response = {
        "run_root": str(result.run_root),
        "scene_package": None if result.scene_package is None else str(result.scene_package.root),
        "render_root": None if result.render_root is None else str(result.render_root),
        "tracking_root": None if result.tracking_root is None else str(result.tracking_root),
    }
    artifacts = spec.run_root / "render-track-artifacts.json"
    if artifacts.is_file():
        response.update(json.loads(artifacts.read_text()))
        response.update(render_root=None, tracking_root=None)
    state.finish(response)
    state.write()
    volume.commit()
    return response


@app.function(name="run-indoor", **_options("orchestrator"))
def run_indoor(spec_document: dict[str, Any]) -> dict[str, str | None]:
    return _controller(spec_document)


__all__ = [
    "IMAGE_NAME",
    "app",
    "run_indoor",
    "runtime_image",
    "setup_assets",
]
