"""Pure construction of Google Cloud Batch v1 job documents."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from typing import Any

_IMAGE_URI = re.compile(
    r"^projects/[a-z][a-z0-9-]{4,28}[a-z0-9]/global/images/"
    r"[a-z]([-a-z0-9]{0,61}[a-z0-9])?$"
)
_SERVICE_ACCOUNT = re.compile(
    r"^[a-z][a-z0-9-]{4,28}[a-z0-9]@[a-z][a-z0-9-]{4,28}[a-z0-9]\.iam\.gserviceaccount\.com$"
)
_RUN_ID = re.compile(r"^[a-z]([-a-z0-9]{0,61}[a-z0-9])?$")
_GCS_URI = re.compile(r"^gs://[a-z0-9][a-z0-9._-]{1,221}[a-z0-9](?:/[^\s]*)?$")


@dataclass(frozen=True)
class BatchJobSpec:
    """Inputs that vary for a single immutable-image Batch run."""

    image_uri: str
    service_account: str
    manifest_uri: str
    output_uri: str
    run_id: str
    seed: int
    overrides: tuple[str, ...] = ()
    worker_command: str = "/opt/perpetua-image/bin/run-batch-task"
    uploader_command: str = "/opt/perpetua-image/bin/upload-batch-task"

    def __post_init__(self) -> None:
        if not _IMAGE_URI.fullmatch(self.image_uri):
            raise ValueError(
                "image_uri must name an exact Compute Engine image as "
                "projects/PROJECT/global/images/IMAGE"
            )
        if not _SERVICE_ACCOUNT.fullmatch(self.service_account):
            raise ValueError("service_account must be a Google service-account email")
        for name, uri in (
            ("manifest_uri", self.manifest_uri),
            ("output_uri", self.output_uri),
        ):
            if not _GCS_URI.fullmatch(uri):
                raise ValueError(f"{name} must be a gs:// URI")
        if not _RUN_ID.fullmatch(self.run_id):
            raise ValueError("run_id must be a lowercase GCP resource name")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        for name, command in (
            ("worker_command", self.worker_command),
            ("uploader_command", self.uploader_command),
        ):
            if not command.startswith("/") or any(
                character.isspace() for character in command
            ):
                raise ValueError(f"{name} must be an absolute path without whitespace")
        for override in self.overrides:
            key, separator, value = override.partition("=")
            if not separator or not key or not value:
                raise ValueError("overrides must use non-empty KEY=VALUE syntax")

    def worker_argv(self) -> tuple[str, ...]:
        """Return the exact host command invoked by the Batch runnable."""

        arguments = [
            self.worker_command,
            "--manifest-uri",
            self.manifest_uri,
            "--output-uri",
            self.output_uri,
            "--run-id",
            self.run_id,
            "--seed",
            str(self.seed),
        ]
        for override in self.overrides:
            arguments.extend(("--set", override))
        return tuple(arguments)

    def uploader_argv(self) -> tuple[str, ...]:
        """Return the uploader command that runs after success or failure."""

        return (
            self.uploader_command,
            "--output-uri",
            self.output_uri,
            "--run-id",
            self.run_id,
        )

    def to_job(self) -> dict[str, Any]:
        """Build a deterministic Google Cloud Batch v1 Job JSON document."""

        return {
            "taskGroups": [
                {
                    "taskCount": 1,
                    "parallelism": 1,
                    "taskSpec": {
                        "runnables": [
                            {
                                "displayName": "run-pipeline",
                                "script": {"text": shlex.join(self.worker_argv())},
                            },
                            {
                                "displayName": "upload-results",
                                "alwaysRun": True,
                                "script": {"text": shlex.join(self.uploader_argv())},
                            },
                        ],
                        "maxRunDuration": "14400s",
                        "maxRetryCount": 0,
                    },
                }
            ],
            "allocationPolicy": {
                "instances": [
                    {
                        "policy": {
                            "machineType": "n1-standard-4",
                            "provisioningModel": "STANDARD",
                            "accelerators": [
                                {"type": "nvidia-tesla-v100", "count": 1}
                            ],
                            "bootDisk": {
                                "image": self.image_uri,
                                "type": "pd-balanced",
                                "sizeGb": 150,
                            },
                        }
                    }
                ],
                "serviceAccount": {"email": self.service_account},
            },
            "logsPolicy": {"destination": "CLOUD_LOGGING"},
        }


def build_batch_job(spec: BatchJobSpec) -> dict[str, Any]:
    """Build the Batch v1 JSON document for ``spec``."""

    return spec.to_job()
