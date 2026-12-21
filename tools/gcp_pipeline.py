#!/usr/bin/env python3
"""Build the immutable GCP worker image and submit complete Batch runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from perpetua.deployment.gcp.batch import (  # noqa: E402
    BatchJobSpec,
    build_batch_job,
)
from perpetua.deployment.gcp.image import (  # noqa: E402
    OUTPUT_BUCKET,
    PROJECT,
    REGION,
    ImageIdentity,
    ImageProvisioningPlan,
)
from perpetua.pipelines.indoor.manifest import (  # noqa: E402
    apply_pipeline_overrides,
    load_manifest,
)
from tools.perpetua_deploy.secrets import load_dotenv  # noqa: E402

LOCK_PATH = REPOSITORY_ROOT / "runtime" / "deployment-lock.toml"
SERVICE_ACCOUNT_NAME = "perpetua-batch-runner"
GPU_INSTALLER_URL = "https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz"
BATCH_BASE_IMAGE_FAMILY = "batch-debian-12-official"
_RUN_NAME = re.compile(r"[a-z]([-a-z0-9]{0,61}[a-z0-9])?")


class GcpDeploymentError(RuntimeError):
    """One strict GCP deployment contract was not satisfied."""


def _gcloud_path() -> str:
    found = shutil.which("gcloud")
    fallback = Path.home() / "google-cloud-sdk/bin/gcloud"
    if found:
        return found
    if fallback.is_file():
        return str(fallback)
    raise GcpDeploymentError("gcloud is not installed")


def _run(
    command: Sequence[str],
    *,
    input_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        list(command),
        cwd=REPOSITORY_ROOT,
        text=True,
        input=input_text,
        capture_output=True,
        check=False,
    )
    if check and completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise GcpDeploymentError(
            f"command failed ({shlex.join(command)}): {detail}"
        )
    return completed


def _gcloud(*arguments: str, input_text: str | None = None) -> str:
    completed = _run((_gcloud_path(), *arguments), input_text=input_text)
    return completed.stdout.strip()


def _json_output(*arguments: str) -> dict[str, Any]:
    source = _gcloud(*arguments, "--format=json")
    try:
        document = json.loads(source)
    except json.JSONDecodeError as error:
        raise GcpDeploymentError("gcloud returned malformed JSON") from error
    if not isinstance(document, dict):
        raise GcpDeploymentError("gcloud did not return a JSON object")
    return document


def _exists(*arguments: str) -> bool:
    return _run((_gcloud_path(), *arguments), check=False).returncode == 0


def _git(repository: Path, *arguments: str) -> str:
    return _run(("git", "-C", str(repository), *arguments)).stdout.strip()


def _source_commit(repository: Path) -> str:
    """Return HEAD after checking that it is clean and pushed."""

    if _git(repository, "status", "--porcelain", "--untracked-files=no"):
        raise GcpDeploymentError(f"source checkout has tracked modifications: {repository}")
    branch = _git(repository, "branch", "--show-current")
    commit = _git(repository, "rev-parse", "HEAD")
    remote = _git(repository, "ls-remote", "origin", f"refs/heads/{branch}").partition("\t")[0]
    if remote != commit:
        raise GcpDeploymentError(f"source commit is not pushed to origin/{branch}")
    return commit


def _identity() -> tuple[ImageIdentity, dict[str, Any]]:
    lock_bytes = LOCK_PATH.read_bytes()
    lock = tomllib.loads(lock_bytes.decode())
    pipeline_commit = _source_commit(REPOSITORY_ROOT)
    infinigen_commit = _git(REPOSITORY_ROOT, "rev-parse", "HEAD:third_party/infinigen")
    return (
        ImageIdentity(
            pipeline_commit=pipeline_commit,
            infinigen_commit=infinigen_commit,
            deployment_lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
        ),
        lock,
    )


def _active_project() -> str:
    return _gcloud("config", "get-value", "project").strip()


def _require_project(project: str) -> None:
    if _active_project() != project:
        raise GcpDeploymentError(
            f"active gcloud project must be {project}; found {_active_project()}"
        )
    billing = _json_output("billing", "projects", "describe", project)
    if billing.get("billingEnabled") is not True:
        raise GcpDeploymentError(f"billing is not enabled for {project}")


def _enable_services(project: str) -> None:
    _gcloud(
        "services",
        "enable",
        "compute.googleapis.com",
        "batch.googleapis.com",
        "storage.googleapis.com",
        "logging.googleapis.com",
        "--project",
        project,
    )


def _ensure_bucket(project: str, region: str, bucket: str) -> None:
    if _exists("storage", "buckets", "describe", bucket, "--project", project):
        document = _json_output("storage", "buckets", "describe", bucket, "--project", project)
        location = str(document.get("location", "")).lower()
        uniform = document.get("uniform_bucket_level_access")
        public_access = document.get("public_access_prevention")
        if location != region or uniform is not True or public_access != "enforced":
            raise GcpDeploymentError("existing output bucket has unexpected configuration")
        return
    _gcloud(
        "storage",
        "buckets",
        "create",
        bucket,
        "--project",
        project,
        "--location",
        region,
        "--uniform-bucket-level-access",
        "--public-access-prevention",
    )


def _ensure_service_account(project: str, bucket: str) -> str:
    email = f"{SERVICE_ACCOUNT_NAME}@{project}.iam.gserviceaccount.com"
    if not _exists("iam", "service-accounts", "describe", email, "--project", project):
        _gcloud(
            "iam",
            "service-accounts",
            "create",
            SERVICE_ACCOUNT_NAME,
            "--project",
            project,
            "--display-name",
            "Perpetua Batch runner",
        )
    member = f"serviceAccount:{email}"
    _gcloud(
        "storage",
        "buckets",
        "add-iam-policy-binding",
        bucket,
        "--member",
        member,
        "--role",
        "roles/storage.objectAdmin",
    )
    for role in ("roles/batch.agentReporter", "roles/logging.logWriter"):
        _gcloud(
            "projects",
            "add-iam-policy-binding",
            project,
            "--member",
            member,
            "--role",
            role,
            "--condition=None",
        )
    submitter = _gcloud("config", "get-value", "account")
    _gcloud(
        "projects", "add-iam-policy-binding", project,
        "--member", f"user:{submitter}",
        "--role", "roles/batch.jobsEditor",
        "--condition=None",
    )
    _gcloud(
        "iam", "service-accounts", "add-iam-policy-binding", email,
        "--project", project,
        "--member", f"user:{submitter}",
        "--role", "roles/iam.serviceAccountUser",
    )
    return email


def _runtime_reference(lock: dict[str, Any]) -> tuple[str, str]:
    runtime = lock["runtime_image"]
    reference = (
        f"{runtime['registry']}/{runtime['repository']}@{runtime['manifest_digest']}"
    )
    return reference, str(runtime["docker_config_digest"])


def _base_image(project: str = "batch-custom-image") -> str:
    document = _json_output(
        "compute", "images", "describe-from-family", BATCH_BASE_IMAGE_FAMILY, "--project", project
    )
    name = document.get("name")
    if not isinstance(name, str) or not name:
        raise GcpDeploymentError("could not resolve the exact Batch base image")
    return f"projects/{project}/global/images/{name}"


def _ssh(
    instance: str,
    command: str,
    *,
    project: str,
    zone: str,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return _run(
        (
            _gcloud_path(),
            "compute", "ssh", instance,
            "--project", project,
            "--zone", zone,
            "--command", command,
        ),
        check=check,
    )


def _wait_for_ssh(instance: str, *, project: str, zone: str) -> None:
    consecutive = 0
    for _ in range(60):
        if _ssh(instance, "true", project=project, zone=zone, check=False).returncode == 0:
            consecutive += 1
            if consecutive == 2:
                return
        else:
            consecutive = 0
        time.sleep(10)
    raise GcpDeploymentError(f"instance did not become reachable after reboot: {instance}")


def _install_gpu_driver(instance: str, *, project: str, zone: str) -> None:
    download = shlex.join(
        ("curl", "-fsSL", GPU_INSTALLER_URL, "-o", "/tmp/cuda_installer.pyz")
    )
    install = "sudo python3 /tmp/cuda_installer.pyz install_driver --installation-mode=repo --installation-branch=prod --ignore-no-gpu"
    for _ in range(3):
        _wait_for_ssh(instance, project=project, zone=zone)
        _ssh(instance, download, project=project, zone=zone)
        result = _ssh(instance, install, project=project, zone=zone, check=False)
        if result.returncode == 0:
            break
        time.sleep(15)
        _wait_for_ssh(instance, project=project, zone=zone)
    else:
        detail = result.stderr.strip() or result.stdout.strip()
        raise GcpDeploymentError(f"GPU driver installation failed: {detail}")
    _ssh(instance, "sudo reboot", project=project, zone=zone, check=False)
    time.sleep(10)
    _wait_for_ssh(instance, project=project, zone=zone)
    _ssh(instance, "test -d /usr/lib/x86_64-linux-gnu", project=project, zone=zone)


def _delete_instance(name: str, *, project: str, zone: str) -> None:
    _run(
        (
            _gcloud_path(),
            "compute",
            "instances",
            "delete",
            name,
            "--project",
            project,
            "--zone",
            zone,
            "--quiet",
        ),
        check=False,
    )


def _build_image(arguments: argparse.Namespace) -> None:
    assets = arguments.assets_dir.expanduser().resolve(strict=True)
    values = load_dotenv(
        arguments.env_file.expanduser(),
        allowed=("GITHUB_TOKEN", "HF_TOKEN"),
    )
    github = values.get("GITHUB_TOKEN")
    hf = values.get("HF_TOKEN")
    if not github or not hf:
        raise GcpDeploymentError(".env must provide GITHUB_TOKEN and HF_TOKEN")
    identity, lock = _identity()
    plan = ImageProvisioningPlan(identity=identity, project=arguments.project)
    _require_project(plan.project)
    _enable_services(plan.project)
    if not _exists("compute", "networks", "describe", "default", "--project", plan.project):
        raise GcpDeploymentError("the project default network is unavailable")
    _ensure_bucket(plan.project, plan.region, plan.output_bucket)
    service_account = _ensure_service_account(plan.project, plan.output_bucket)
    if _exists("compute", "images", "describe", plan.image_name, "--project", plan.project):
        raise GcpDeploymentError(f"immutable image already exists: {plan.image_name}")

    runtime_image, runtime_config_digest = _runtime_reference(lock)
    base_image = _base_image()
    builder = f"perpetua-image-build-{identity.deployment_lock_sha256[:8]}"
    if _exists("compute", "instances", "describe", builder, "--project", plan.project, "--zone", plan.zone):
        raise GcpDeploymentError(f"builder instance already exists: {builder}")

    _gcloud(
        "compute",
        "instances",
        "create",
        builder,
        "--project",
        plan.project,
        "--zone",
        plan.zone,
        "--machine-type",
        plan.machine_type,
        "--image",
        base_image,
        "--boot-disk-size",
        f"{plan.boot_disk_size_gb}GB",
        "--boot-disk-type",
        plan.boot_disk_type,
        "--no-service-account",
        "--no-scopes",
        "--max-run-duration",
        "4h",
        "--instance-termination-action",
        "DELETE",
    )
    image_created = False
    try:
        _install_gpu_driver(builder, project=plan.project, zone=plan.zone)
        with tempfile.TemporaryDirectory(prefix="perpetua-gcp-image-") as directory:
            private = Path(directory)
            github_file = private / "github-token"
            hf_file = private / "hf-token"
            github_file.write_text(github, encoding="utf-8")
            hf_file.write_text(hf, encoding="utf-8")
            github_file.chmod(0o600)
            hf_file.chmod(0o600)
            _gcloud(
                "compute",
                "scp",
                str(REPOSITORY_ROOT / "scripts/gcp-provision-image"),
                str(github_file),
                str(hf_file),
                f"{builder}:/tmp/",
                "--project",
                plan.project,
                "--zone",
                plan.zone,
            )
            _gcloud(
                "compute",
                "scp",
                "--recurse",
                str(assets),
                f"{builder}:/tmp/perpetua-assets",
                "--project",
                plan.project,
                "--zone",
                plan.zone,
            )
            remote_command = shlex.join(
                (
                    "sudo",
                    "bash",
                    "/tmp/gcp-provision-image",
                    identity.pipeline_commit,
                    identity.infinigen_commit,
                    identity.deployment_lock_sha256,
                    runtime_image,
                    runtime_config_digest,
                    base_image,
                    "/tmp/github-token",
                    "/tmp/hf-token",
                    "/tmp/perpetua-assets",
                    str(lock["sources"]["pipeline"]),
                )
            )
            _gcloud(
                "compute",
                "ssh",
                builder,
                "--project",
                plan.project,
                "--zone",
                plan.zone,
                "--command",
                remote_command,
            )
        _gcloud(
            "compute",
            "instances",
            "stop",
            builder,
            "--project",
            plan.project,
            "--zone",
            plan.zone,
        )
        description = json.dumps(
            {
                "pipeline_commit": identity.pipeline_commit,
                "infinigen_commit": identity.infinigen_commit,
                "deployment_lock_sha256": identity.deployment_lock_sha256,
                "runtime_image": runtime_image,
                "base_image": base_image,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        _gcloud(
            "compute",
            "images",
            "create",
            plan.image_name,
            "--project",
            plan.project,
            "--source-disk",
            builder,
            "--source-disk-zone",
            plan.zone,
            "--family",
            plan.family,
            "--storage-location",
            "eu",
            "--description",
            description,
            "--labels",
            f"pipeline={identity.pipeline_commit[:12]},infinigen={identity.infinigen_commit[:12]},lock={identity.deployment_lock_sha256[:12]}",
        )
        image_created = True
    finally:
        _delete_instance(builder, project=plan.project, zone=plan.zone)
    if not image_created:
        raise GcpDeploymentError("custom image creation did not complete")
    print(
        json.dumps(
            {
                "status": "ok",
                "image": f"projects/{plan.project}/global/images/{plan.image_name}",
                "family": plan.family,
                "bucket": plan.output_bucket,
                "service_account": service_account,
                "gpu_validation": "deferred",
            },
            sort_keys=True,
        )
    )


def _image_status(arguments: argparse.Namespace) -> None:
    identity, _lock = _identity()
    plan = ImageProvisioningPlan(identity=identity, project=arguments.project)
    document = _json_output(
        "compute", "images", "describe", plan.image_name, "--project", plan.project
    )
    print(json.dumps(document, indent=2, sort_keys=True))


def _run_id(name: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S").lower()
    suffix = secrets.token_hex(2)
    value = f"{normalized[:35]}-{timestamp}-{suffix}"
    if _RUN_NAME.fullmatch(value) is None:
        raise GcpDeploymentError("run name cannot form a valid GCP job identifier")
    return value


def _exact_image_uri(project: str, explicit: str | None) -> str:
    identity, _lock = _identity()
    if explicit is None:
        image_project = project
        name = identity.image_name
    else:
        match = re.fullmatch(r"projects/([a-z][a-z0-9-]{4,28}[a-z0-9])/global/images/([a-z]([-a-z0-9]*[a-z0-9])?)", explicit)
        if match is None:
            raise GcpDeploymentError("--image must be an exact projects/.../global/images/... URI")
        image_project, name = match.group(1), match.group(2)
    document = _json_output("compute", "images", "describe", name, "--project", image_project)
    expected = {
        "pipeline_commit": identity.pipeline_commit,
        "infinigen_commit": identity.infinigen_commit,
        "deployment_lock_sha256": identity.deployment_lock_sha256,
    }
    try:
        description = json.loads(str(document.get("description", "")))
    except json.JSONDecodeError as error:
        raise GcpDeploymentError("image description does not contain its source identity") from error
    if document.get("name") != name or any(description.get(key) != value for key, value in expected.items()):
        raise GcpDeploymentError("resolved image identity differs from local source")
    return f"projects/{image_project}/global/images/{name}"


def _submit_run(arguments: argparse.Namespace) -> None:
    source = arguments.manifest.expanduser().resolve(strict=True)
    expected_parent = REPOSITORY_ROOT / "configs/runs/indoor"
    if source.parent != expected_parent:
        raise GcpDeploymentError(
            f"manifest must be directly inside {expected_parent} so relative configs remain valid"
        )
    manifest = load_manifest(source)
    manifest, _remaining = apply_pipeline_overrides(manifest, tuple(arguments.overrides))
    resolved_overrides = tuple(
        value for value in arguments.overrides if not value.startswith("pipeline.seed=")
    ) + (f"pipeline.seed={manifest.seed}",)
    run_id = _run_id(arguments.name or manifest.name)
    bucket = arguments.bucket.rstrip("/")
    manifest_uri = f"{bucket}/inputs/{run_id}/submitted-manifest.toml"
    output_uri = f"{bucket}/runs/{run_id}"
    image_uri = _exact_image_uri(arguments.project, arguments.image)
    service_account = f"{SERVICE_ACCOUNT_NAME}@{arguments.project}.iam.gserviceaccount.com"
    spec = BatchJobSpec(
        image_uri=image_uri,
        service_account=service_account,
        manifest_uri=manifest_uri,
        output_uri=output_uri,
        run_id=run_id,
        seed=manifest.seed,
        overrides=resolved_overrides,
    )
    job = build_batch_job(spec)
    submission = {
        "schema_version": 1,
        "run_id": run_id,
        "seed": manifest.seed,
        "manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "overrides": list(resolved_overrides),
        "image": image_uri,
        "output": output_uri,
        "submitted_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    if arguments.dry_run:
        print(json.dumps({"submission": submission, "job": job}, indent=2, sort_keys=True))
        return
    _gcloud("storage", "cp", str(source), manifest_uri)
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as stream:
        json.dump(submission, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        _gcloud(
            "storage",
            "cp",
            stream.name,
            f"{bucket}/inputs/{run_id}/submission.json",
        )
    response = _gcloud(
        "batch",
        "jobs",
        "submit",
        run_id,
        "--project",
        arguments.project,
        "--location",
        arguments.region,
        "--config=-",
        input_text=json.dumps(job, separators=(",", ":")),
    )
    print(
        json.dumps(
            {
                "status": "submitted",
                **submission,
                "gcloud": response,
                "describe": f"gcloud batch jobs describe {run_id} --location {arguments.region} --project {arguments.project}",
                "cancel": f"gcloud batch jobs delete {run_id} --location {arguments.region} --project {arguments.project}",
                "download": f"gcloud storage cp --recursive {output_uri} .",
            },
            sort_keys=True,
        )
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-image")
    build.add_argument("--env-file", type=Path, default=REPOSITORY_ROOT / ".env")
    build.add_argument("--project", default=PROJECT)
    build.add_argument(
        "--assets-dir",
        type=Path,
        required=True,
        help="Local assets directory laid out as in docs/assets.md",
    )
    build.set_defaults(handler=_build_image)
    status = commands.add_parser("image-status")
    status.add_argument("--project", default=PROJECT)
    status.set_defaults(handler=_image_status)
    run = commands.add_parser("run")
    run.add_argument("manifest", type=Path)
    run.add_argument("--name")
    run.add_argument("--project", default=PROJECT)
    run.add_argument("--region", default=REGION)
    run.add_argument("--image")
    run.add_argument("--bucket", default=OUTPUT_BUCKET)
    run.add_argument("--set", dest="overrides", action="append", default=[])
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(handler=_submit_run)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    arguments.handler(arguments)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GcpDeploymentError, FileNotFoundError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
