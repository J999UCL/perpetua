#!/usr/bin/env python3
"""Build, deploy, and control the indoor pipeline on Modal."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import secrets
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
DEFAULT_BATCH_MANIFEST = (
    REPOSITORY_ROOT
    / "configs"
    / "runs"
    / "indoor"
    / "single-room-pointtracking-4actors-240.toml"
)
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from perpetua.deployment.modal.batch_contract import (  # noqa: E402
    BATCH_APP_NAME,
    BATCH_FUNCTION_NAME,
    RUN_VOLUME_NAME,
)
from perpetua.deployment.modal.image import (  # noqa: E402
    APP_NAME,
    ASSET_SECRET_NAME,
    REGISTRY_SECRET_NAME,
    VOLUME_NAME,
    image_name,
)
from perpetua.deployment.modal.state import (  # noqa: E402
    ModalRunSpec,
    ModalRunState,
)
from perpetua.pipelines.indoor.manifest import (  # noqa: E402
    apply_pipeline_overrides,
    load_manifest,
)


def _modal() -> Any:
    try:
        import modal
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Modal support is not installed; run with `uv run --extra modal`"
        ) from error
    return modal


def _run(command: Sequence[str], *, env: dict[str, str] | None = None) -> str:
    completed = subprocess.run(
        list(command),
        cwd=REPOSITORY_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"command failed ({' '.join(command)}): {detail}")
    return completed.stdout.strip()


def _git(*arguments: str) -> str:
    return _run(("git", *arguments))


def _source_revisions(
    *,
    require_clean: bool,
    runtime_manifest: str | None = None,
) -> tuple[str, str]:
    pipeline_commit = _git("rev-parse", "HEAD")
    if require_clean:
        arguments = ["status", "--porcelain", "--untracked-files=all"]
        if runtime_manifest is not None:
            arguments.extend(("--", ".", f":(exclude,top){runtime_manifest}"))
        status = _git(*arguments)
        if status:
            raise RuntimeError("Modal source submission requires a clean worktree")
        branch = _git("symbolic-ref", "--short", "HEAD")
        remote_commit = _git("ls-remote", "origin", f"refs/heads/{branch}").partition("\t")[0]
        if remote_commit != pipeline_commit:
            raise RuntimeError("current pipeline commit must be pushed before Modal deployment")
    infinigen_commit = _git("rev-parse", "HEAD:third_party/infinigen")
    return pipeline_commit, infinigen_commit


def _source_environment(*, require_clean: bool) -> tuple[dict[str, str], str, str]:
    pipeline_commit, infinigen_commit = _source_revisions(require_clean=require_clean)
    pipeline_branch = _git("symbolic-ref", "--short", "HEAD")
    environment = os.environ.copy()
    environment.update(
        PERPETUA_MODAL_PIPELINE_COMMIT=pipeline_commit,
        PERPETUA_MODAL_INFINIGEN_COMMIT=infinigen_commit,
        PERPETUA_MODAL_PIPELINE_REF=f"refs/heads/{pipeline_branch}",
        PYTHONPATH=str(SOURCE_ROOT),
    )
    return environment, pipeline_commit, infinigen_commit


def _volume_path(run_id: str, name: str) -> str:
    return f"runs/indoor/{run_id}/{name}"


def _read_volume_json(run_id: str, name: str) -> dict[str, Any]:
    payload = _run(("modal", "volume", "get", VOLUME_NAME, _volume_path(run_id, name), "-"))
    document, _end = json.JSONDecoder().raw_decode(payload.lstrip())
    if not isinstance(document, dict):
        raise ValueError(f"{name} does not contain a JSON object")
    return document


def _write_call_record(run_id: str, call: Any) -> None:
    modal = _modal()
    volume = modal.Volume.from_name(VOLUME_NAME)
    document = {
        "schema_version": 1,
        "function_call_id": call.object_id,
        "dashboard_url": call.get_dashboard_url(),
        "submitted_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    payload = io.BytesIO((json.dumps(document, sort_keys=True) + "\n").encode())
    with volume.batch_upload(force=True) as batch:
        batch.put_file(payload, "/" + _volume_path(run_id, "modal-call.json"))


def _spawn(spec: ModalRunSpec) -> Any:
    modal = _modal()
    function = modal.Function.from_name(APP_NAME, "run-indoor")
    call = function.spawn(spec.as_dict())
    _write_call_record(spec.run_id, call)
    return call


def _write_batch_call_record(batch_name: str, call: Any) -> None:
    modal = _modal()
    volume = modal.Volume.from_name(RUN_VOLUME_NAME)
    document = {
        "schema_version": 1,
        "function_call_id": call.object_id,
        "dashboard_url": call.get_dashboard_url(),
        "submitted_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    payload = io.BytesIO((json.dumps(document, sort_keys=True) + "\n").encode())
    with volume.batch_upload(force=True) as batch:
        batch.put_file(payload, f"/perpetua/calls/{batch_name}.json")


def _spawn_batch(spec: dict[str, Any]) -> Any:
    modal = _modal()
    function = modal.Function.from_name(BATCH_APP_NAME, BATCH_FUNCTION_NAME)
    call = function.spawn(spec)
    _write_batch_call_record(str(spec["batch_name"]), call)
    return call


def _command_setup(_arguments: argparse.Namespace) -> None:
    modal = _modal()
    modal.Volume.from_name(VOLUME_NAME).hydrate()
    modal.Secret.from_name(
        REGISTRY_SECRET_NAME,
        required_keys=["REGISTRY_USERNAME", "REGISTRY_PASSWORD"],
    ).hydrate()
    modal.Secret.from_name(ASSET_SECRET_NAME, required_keys=["HF_TOKEN"]).hydrate()
    print(json.dumps({"status": "ok", "volume": VOLUME_NAME, "secrets": [REGISTRY_SECRET_NAME, ASSET_SECRET_NAME]}))


def _command_build_image(_arguments: argparse.Namespace) -> None:
    modal = _modal()
    environment, pipeline_commit, infinigen_commit = _source_environment(require_clean=True)
    os.environ.update(environment)
    from perpetua.deployment.modal.app import runtime_image

    build_app = modal.App.lookup("perpetua-indoor-image-build", create_if_missing=True)
    with modal.enable_output():
        runtime_image.build(build_app)
        name = image_name(pipeline_commit, infinigen_commit)
        runtime_image.publish(name)
    print(json.dumps({"status": "ok", "image": name, "environment": {"PYTHONPATH": environment["PYTHONPATH"]}}))


def _command_deploy(_arguments: argparse.Namespace) -> None:
    environment, pipeline_commit, infinigen_commit = _source_environment(require_clean=True)
    _run(
        (
            "modal",
            "deploy",
            "-m",
            "perpetua.deployment.modal.app",
            "--name",
            APP_NAME,
        ),
        env=environment,
    )
    print(json.dumps({"status": "ok", "app": APP_NAME, "image": image_name(pipeline_commit, infinigen_commit)}))


def _command_batch_deploy(_arguments: argparse.Namespace) -> None:
    environment, pipeline_commit, infinigen_commit = _source_environment(require_clean=True)
    _run(
        (
            "modal",
            "deploy",
            "-m",
            "perpetua.deployment.modal.batch_app",
            "--name",
            BATCH_APP_NAME,
        ),
        env=environment,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "app": BATCH_APP_NAME,
                "image": image_name(pipeline_commit, infinigen_commit),
            }
        )
    )


def _command_submit(arguments: argparse.Namespace) -> None:
    manifest_path = arguments.manifest.expanduser().resolve(strict=True)
    try:
        relative = manifest_path.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError as error:
        raise ValueError("Modal manifests must be inside the pipeline repository") from error
    manifest = load_manifest(manifest_path)
    if manifest.modal_resources is None:
        raise ValueError("Modal submission requires [modal.resources] in the run manifest")
    manifest, _remaining = apply_pipeline_overrides(manifest, tuple(arguments.overrides))
    overrides = tuple(
        value for value in arguments.overrides if not value.startswith("pipeline.seed=")
    ) + (f"pipeline.seed={manifest.seed}",)
    pipeline_commit, infinigen_commit = _source_revisions(
        require_clean=True,
        runtime_manifest=relative,
    )
    run_id = arguments.name or (
        f"{manifest.name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
        f"{secrets.token_hex(3)}"
    )
    manifest_content = manifest_path.read_text(encoding="utf-8")
    spec = ModalRunSpec(
        run_id=run_id,
        manifest_relative_path=relative,
        manifest_content=manifest_content,
        manifest_sha256=hashlib.sha256(manifest_content.encode("utf-8")).hexdigest(),
        stage_resources=manifest.modal_resources,
        overrides=overrides,
        resolved_seed=manifest.seed,
        seed_source=manifest.seed_source,
        pipeline_commit=pipeline_commit,
        infinigen_commit=infinigen_commit,
        image_name=image_name(pipeline_commit, infinigen_commit),
    )
    call = _spawn(spec)
    print(json.dumps({"status": "submitted", "run_id": run_id, "function_call_id": call.object_id, "seed": manifest.seed}))


def _command_batch_submit(arguments: argparse.Namespace) -> None:
    if arguments.count < 1:
        raise ValueError("batch count must be positive")
    if arguments.parallel < 1:
        raise ValueError("batch parallelism must be positive")
    manifest_path = arguments.manifest.expanduser().resolve(strict=True)
    try:
        relative = manifest_path.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError as error:
        raise ValueError("Modal manifests must be inside the pipeline repository") from error
    pipeline_commit, infinigen_commit = _source_revisions(
        require_clean=True,
        runtime_manifest=relative,
    )
    batch_name = arguments.name or (
        f"perpetua-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
        f"{secrets.token_hex(3)}"
    )
    if not batch_name or Path(batch_name).name != batch_name:
        raise ValueError("batch name must be one path-safe name")
    manifest_content = manifest_path.read_text(encoding="utf-8")
    spec = {
        "schema_version": 1,
        "batch_name": batch_name,
        "count": arguments.count,
        "parallel": arguments.parallel,
        "manifest_relative_path": relative,
        "manifest_config_base": Path(relative).parent.as_posix(),
        "manifest_content": manifest_content,
        "manifest_sha256": hashlib.sha256(manifest_content.encode("utf-8")).hexdigest(),
        "pipeline_commit": pipeline_commit,
        "infinigen_commit": infinigen_commit,
        "image_name": image_name(pipeline_commit, infinigen_commit),
    }
    call = _spawn_batch(spec)
    print(
        json.dumps(
            {
                "status": "submitted",
                "batch_name": batch_name,
                "count": arguments.count,
                "parallel": arguments.parallel,
                "function_call_id": call.object_id,
            }
        )
    )


def _command_resume(arguments: argparse.Namespace) -> None:
    state = ModalRunState.load_from_dict(_read_volume_json(arguments.run_id, "modal-run.json"))
    document = state.spec.as_dict()
    document["resume"] = True
    document["upgrade_source"] = arguments.upgrade_source
    if arguments.upgrade_source:
        pipeline_commit, infinigen_commit = _source_revisions(require_clean=True)
        document["pipeline_commit"] = pipeline_commit
        document["infinigen_commit"] = infinigen_commit
        document["image_name"] = image_name(pipeline_commit, infinigen_commit)
    spec = ModalRunSpec.from_dict(document)
    call = _spawn(spec)
    print(json.dumps({"status": "resumed", "run_id": spec.run_id, "function_call_id": call.object_id}))


def _command_status(arguments: argparse.Namespace) -> None:
    state = _read_volume_json(arguments.run_id, "modal-run.json")
    try:
        state["call"] = _read_volume_json(arguments.run_id, "modal-call.json")
    except RuntimeError:
        state["call"] = None
    print(json.dumps(state, indent=2, sort_keys=True))


def _command_fetch(arguments: argparse.Namespace) -> None:
    destination = arguments.destination.expanduser().resolve()
    _run(("modal", "volume", "get", VOLUME_NAME, f"runs/indoor/{arguments.run_id}", str(destination)))
    print(json.dumps({"status": "ok", "run_id": arguments.run_id, "destination": str(destination)}))


def _command_cancel(arguments: argparse.Namespace) -> None:
    modal = _modal()
    record = _read_volume_json(arguments.run_id, "modal-call.json")
    modal.FunctionCall.from_id(record["function_call_id"]).cancel()
    print(json.dumps({"status": "cancelled", "run_id": arguments.run_id}))


def _command_clean(arguments: argparse.Namespace) -> None:
    if not arguments.yes:
        raise ValueError("clean requires --yes")
    _run(("modal", "volume", "rm", "-r", VOLUME_NAME, f"runs/indoor/{arguments.run_id}"))
    print(json.dumps({"status": "deleted", "run_id": arguments.run_id}))


def _command_setup_assets(_arguments: argparse.Namespace) -> None:
    modal = _modal()
    call = modal.Function.from_name(APP_NAME, "setup-assets").spawn()
    print(json.dumps({"status": "submitted", "function_call_id": call.object_id}))


def _command_batch_setup_assets(_arguments: argparse.Namespace) -> None:
    modal = _modal()
    call = modal.Function.from_name(BATCH_APP_NAME, "setup-assets").spawn()
    print(json.dumps({"status": "submitted", "function_call_id": call.object_id}))


def _tracking_batch_scenes(
    index: Path, *, exclude: Sequence[str], scenes: Sequence[str] = (),
    capture_actor_surfaces_for: Sequence[str] = (),
) -> list[dict[str, Any]]:
    entries = json.loads(index.read_text(encoding="utf-8"))["scenes"]
    excluded = set(exclude)
    selected = set(scenes)
    result = [
        {
            "name": entry["run_id"],
            "scene_run": entry["source_run_id"],
            "seed": int(entry["seed"]),
        }
        for entry in entries
        if entry["run_id"] not in excluded
        and (not selected or entry["run_id"] in selected)
    ]
    if not result:
        raise ValueError("no scenes selected for tracking")
    for scene in result:
        if scene["name"] in capture_actor_surfaces_for:
            scene["capture_actor_surfaces"] = True
    return result


def _command_track(arguments: argparse.Namespace) -> None:
    """Run the existing tracking stage from an exact local Git commit."""
    modal = _modal()
    from perpetua.deployment.modal.resources import stage_resource

    commit = _git("rev-parse", f"{arguments.source_commit}^{{commit}}")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = arguments.name
    if not name or Path(name).name != name:
        raise ValueError("tracking name must be one path-safe name")
    spec = {
        "source_commit": commit,
        "image": arguments.image,
        "name": name,
        "archive": (
            f"inputs/{name}/{timestamp}/tracking-inputs.tar"
            if arguments.command == "track-prepare"
            else f"{name}/{timestamp}/tracking.tar"
        ),
        "operation": arguments.command,
        "check": arguments.command == "track-check",
        "test_nodes": getattr(arguments, "test_nodes", []),
        "scene_run": getattr(arguments, "scene_run", None),
        "inputs_archive": getattr(arguments, "inputs_archive", None),
        "inputs_volume": getattr(arguments, "inputs_volume", None),
        "points_per_view": getattr(arguments, "points_per_view", 5120),
        "actor_fraction": getattr(arguments, "actor_fraction", 0.30),
        "actor_oversample_factor": getattr(arguments, "actor_oversample_factor", 2.0),
        "seed": getattr(arguments, "seed", 0),
    }
    if arguments.command == "track-batch":
        spec.pop("archive")
        spec["visibility_method"] = arguments.visibility_method
        spec["batch_root"] = f"batches/{name}-{timestamp}"
        spec["copy_workers"] = arguments.copy_workers
        spec["scenes"] = _tracking_batch_scenes(
            arguments.index, exclude=arguments.exclude, scenes=arguments.scenes,
            capture_actor_surfaces_for=arguments.capture_actor_surfaces_for,
        )
    elif arguments.command == "track-raycast":
        index = json.loads(arguments.index.read_text(encoding="utf-8"))
        scene = next(scene for scene in index["scenes"] if scene["run_id"] == arguments.scene)
        spec.update(
            scene=scene["run_id"], scene_run=scene["source_run_id"],
            source_volume=index["source_volume"], annotation_volume=index["output_volume"],
            annotation_archive=scene["archive"],
            archive=f"raycast/{name}-{timestamp}/ray-trial.tar",
        )
    elif arguments.command == "track-audit":
        index = json.loads(arguments.index.read_text(encoding="utf-8"))
        spec.pop("archive")
        spec.update(
            audit_root=f"audits/{name}-{timestamp}",
            annotation_volume=index["output_volume"],
            copy_workers=128, check_workers=2, load_workers=2,
            scenes=[
                {"name": scene["run_id"], "scene_run": scene["source_run_id"],
                 "archive": scene["archive"], "seed": scene["seed"]}
                for scene in index["scenes"]
                if not arguments.scenes or scene["run_id"] in arguments.scenes
            ],
        )
    output_volume = modal.Volume.from_name("perpetua-tracking-reruns", create_if_missing=True)
    annotation_volume = output_volume
    volumes = {"/mnt/perpetua-tracking-reruns": output_volume}
    if arguments.command in {"track-prepare", "track-batch", "track-io-check", "track-audit", "track-raycast"}:
        volumes["/mnt/perpetua-data"] = modal.Volume.from_name(spec.get("source_volume", VOLUME_NAME)).with_mount_options(read_only=True)
    elif arguments.command == "track":
        inputs_mount = "/mnt/perpetua-tracking-reruns"
        if arguments.inputs_volume != "perpetua-tracking-reruns":
            inputs_mount = "/mnt/perpetua-tracking-inputs"
            volumes[inputs_mount] = modal.Volume.from_name(arguments.inputs_volume).with_mount_options(read_only=True)
        spec["inputs_path"] = str(Path(inputs_mount) / arguments.inputs_archive.lstrip("/"))
    if arguments.command in {"track-audit", "track-raycast"} and spec["annotation_volume"] != "perpetua-tracking-reruns":
        annotation_volume = modal.Volume.from_name(spec["annotation_volume"]).with_mount_options(read_only=True)
        volumes["/mnt/perpetua-tracking-annotations"] = annotation_volume
    app = modal.App(APP_NAME, tags={
        "owner": "perpetua", "project": "perpetua",
        "purpose": "profiling" if arguments.command == "track-io-check" else "evaluation",
    })
    with tempfile.TemporaryDirectory(prefix="perpetua-modal-source-") as directory:
        snapshot = Path(directory) / "source.tar"
        _git("archive", "--format=tar", f"--output={snapshot}", commit)
        image = modal.Image.from_name(arguments.image)
        raycast = arguments.command == "track-raycast" or spec.get("visibility_method") == "raycast"
        if raycast:
            image = image.entrypoint([])
        image = image.add_local_file(
            snapshot, "/tmp/perpetua-source.tar",
        )
        resource_stage = {
            "track-prepare": "tracking_prepare", "track-audit": "tracking_audit",
            "track-raycast": "tracking_raycast",
        }.get(arguments.command, "tracking")
        if raycast:
            resource_stage = "tracking_raycast"

        @app.function(
            name="tracking-stage", image=image, serialized=True, include_source=False,
            **stage_resource(resource_stage).function_options(),
            max_containers=1, volumes=volumes, region="us-east",
        )
        def tracking_stage(document: dict) -> dict:
            import json
            import os
            import subprocess
            import sys
            import tarfile
            import tempfile
            from pathlib import Path

            scratch = Path(tempfile.mkdtemp(prefix="perpetua-tracking-", dir="/tmp"))
            checkout = scratch / "source"
            checkout.mkdir()
            with tarfile.open("/tmp/perpetua-source.tar") as source:
                source.extractall(checkout)
            output = scratch / "output"
            environment = os.environ.copy()
            environment.update(
                PYTHONPATH=f"{checkout}/src:/opt/perpetua/lib/python3.11/site-packages",
                PYTHONUNBUFFERED="1", PERPETUA_PIPELINE_SOURCE_ROOT=str(checkout),
                PYTHONPYCACHEPREFIX=str(scratch / "pycache"),
                MPLCONFIGDIR=str(scratch / "matplotlib"),
                WANDB_MODE="offline", WANDB_DIR=str(output),
            )
            if document["operation"] == "track-audit":
                environment.update({name: "1" for name in (
                    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                )})
            if document["operation"] in {"track-batch", "track-io-check", "track-audit", "track-raycast"}:
                os.environ.update(environment)
                sys.path[:0] = [str(checkout / "src"), "/opt/perpetua/lib/python3.11/site-packages"]
                if document["operation"] == "track-raycast":
                    from perpetua.deployment.modal.runtime import run_tracking_raycast

                    run_tracking_raycast(
                        document, checkout, output,
                        read_file=volumes["/mnt/perpetua-data"].read_file,
                        read_archive=annotation_volume.read_file, commit=output_volume.commit,
                    )
                elif document["operation"] == "track-audit":
                    from perpetua.deployment.modal.tracking_audit import (
                        run_tracking_audit,
                    )

                    run_tracking_audit(
                        document, checkout, output,
                        read_file=volumes["/mnt/perpetua-data"].read_file,
                        read_archive=annotation_volume.read_file, commit=output_volume.commit,
                    )
                elif document["operation"] == "track-io-check":
                    from perpetua.deployment.modal.runtime import run_tracking_io_check

                    run_tracking_io_check(
                        document, checkout, output,
                        read_file=volumes["/mnt/perpetua-data"].read_file, commit=output_volume.commit,
                    )
                else:
                    from perpetua.deployment.modal.runtime import run_tracking_batch

                    run_tracking_batch(
                        document, checkout, output,
                        read_file=volumes["/mnt/perpetua-data"].read_file, commit=output_volume.commit,
                    )
            else:
                command = [
                    "/opt/perpetua/bin/python", "-c",
                    "import json,sys; from pathlib import Path; "
                    "from perpetua.deployment.modal.runtime import run_tracking_stage; "
                    "run_tracking_stage(json.loads(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))",
                    json.dumps(document), str(checkout), str(output),
                ]
                subprocess.run(command, cwd=checkout, env=environment, check=True)
            if document["operation"] != "track-raycast":
                output_volume.commit()
            return json.loads((output / "report.json").read_text())

        with modal.enable_output(), app.run(detach=True):
            call = tracking_stage.spawn(spec)
            submission = {
                "status": "submitted", "source_commit": commit,
                "function_call_id": call.object_id,
                "dashboard_url": call.get_dashboard_url(),
            }
            if arguments.command in {"track-batch", "track-audit"}:
                root = spec["audit_root"] if arguments.command == "track-audit" else spec["batch_root"]
                submission.update(
                    scene_count=len(spec["scenes"]),
                    report=f"perpetua-tracking-reruns/{root}/report.json",
                )
            elif arguments.command == "track-io-check":
                submission["report"] = f"perpetua-tracking-reruns/{Path(spec['archive']).parent}/report.json"
            else:
                submission["archive"] = f"perpetua-tracking-reruns/{spec['archive']}"
            print(json.dumps(submission), flush=True)
            if not arguments.detach:
                report = call.get()
                print(json.dumps(report, indent=2), flush=True)
                if report["status"] != "complete":
                    message = "tracking batch partially completed" if arguments.command == "track-batch" else "tracking stage failed"
                    raise RuntimeError(report.get("error", message))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (
        ("setup", _command_setup),
        ("build-image", _command_build_image),
        ("deploy", _command_deploy),
        ("batch-deploy", _command_batch_deploy),
        ("setup-assets", _command_setup_assets),
        ("batch-setup-assets", _command_batch_setup_assets),
    ):
        command = commands.add_parser(name)
        command.set_defaults(handler=handler)
    submit = commands.add_parser("submit")
    submit.add_argument("manifest", type=Path)
    submit.add_argument("--name")
    submit.add_argument("--set", dest="overrides", action="append", default=[])
    submit.set_defaults(handler=_command_submit)
    batch_submit = commands.add_parser("batch-submit")
    batch_submit.add_argument("--count", required=True, type=int)
    batch_submit.add_argument("--parallel", default=5, type=int)
    batch_submit.add_argument("--manifest", type=Path, default=DEFAULT_BATCH_MANIFEST)
    batch_submit.add_argument("--name")
    batch_submit.set_defaults(handler=_command_batch_submit)
    resume = commands.add_parser("resume")
    resume.add_argument("run_id")
    resume.add_argument("--upgrade-source", action="store_true")
    resume.set_defaults(handler=_command_resume)
    for name, handler in (
        ("status", _command_status),
        ("cancel", _command_cancel),
    ):
        command = commands.add_parser(name)
        command.add_argument("run_id")
        command.set_defaults(handler=handler)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("run_id")
    fetch.add_argument("destination", type=Path)
    fetch.set_defaults(handler=_command_fetch)
    clean = commands.add_parser("clean")
    clean.add_argument("run_id")
    clean.add_argument("--yes", action="store_true")
    clean.set_defaults(handler=_command_clean)
    for name in ("track", "track-batch", "track-prepare", "track-check", "track-io-check", "track-audit", "track-raycast"):
        track = commands.add_parser(name)
        track.add_argument("--source-commit", default="HEAD")
        track.add_argument("--image", required=True, help="Named Modal image printed by build-image")
        track.add_argument("--name", required=True)
        track.add_argument("--detach", action="store_true")
        if name == "track":
            track.add_argument("--inputs-archive", required=True, help="Prepared archive path inside --inputs-volume")
            track.add_argument("--inputs-volume", default="perpetua-tracking-reruns")
            track.add_argument("--seed", type=int, required=True)
        if name in {"track", "track-batch"}:
            track.add_argument("--points-per-view", type=int, default=5120)
            track.add_argument("--actor-fraction", type=float, default=0.30)
            track.add_argument("--actor-oversample-factor", type=float, default=2.0)
        if name in {"track-batch", "track-audit"}:
            track.add_argument("--index", type=Path, required=True)
            track.add_argument("--scenes", nargs="+", default=[], help="Track only these scene names, in index order")
        if name == "track-raycast":
            track.add_argument("--index", type=Path, required=True)
            track.add_argument("--scene", required=True)
        if name == "track-batch":
            track.add_argument("--visibility-method", choices=("depth", "raycast"), default="depth")
            track.add_argument("--exclude", nargs="+", default=[])
            track.add_argument("--copy-workers", type=int, default=128)
            track.add_argument("--capture-actor-surfaces-for", nargs="+", default=[],
                               help="Capture actor surfaces from saved Blender scenes for these scene names")
        elif name in {"track-prepare", "track-io-check"}:
            track.add_argument("--scene-run", required=True)
        elif name == "track-check":
            track.add_argument("test_nodes", nargs="+")
        track.set_defaults(handler=_command_track)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        arguments.handler(arguments)
    except Exception as error:
        print(json.dumps({"status": "error", "error_type": type(error).__name__, "message": str(error)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
