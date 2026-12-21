import json

import pytest

from perpetua.deployment.gcp.batch import (
    BatchJobSpec,
    build_batch_job,
)


def _spec(**changes) -> BatchJobSpec:
    values = {
        "image_uri": "projects/your-gcp-project/global/images/perpetua-worker-abc123",
        "service_account": (
            "perpetua-batch-runner@your-gcp-project.iam.gserviceaccount.com"
        ),
        "manifest_uri": "gs://your-perpetua-runs/submissions/run-01.toml",
        "output_uri": "gs://your-perpetua-runs/runs/run-01/",
        "run_id": "run-01",
        "seed": 123456,
        "overrides": ("pipeline.room_type=Living Room", "pipeline.actor_count=4"),
    }
    values.update(changes)
    return BatchJobSpec(**values)


def test_build_batch_job_emits_one_exact_v100_task() -> None:
    job = build_batch_job(_spec())

    assert job == {
        "taskGroups": [
            {
                "taskCount": 1,
                "parallelism": 1,
                "taskSpec": {
                    "runnables": [
                        {
                            "displayName": "run-pipeline",
                            "script": {
                                "text": (
                                    "/opt/perpetua-image/bin/run-batch-task "
                                    "--manifest-uri "
                                    "gs://your-perpetua-runs/submissions/run-01.toml "
                                    "--output-uri gs://your-perpetua-runs/runs/run-01/ "
                                    "--run-id run-01 --seed 123456 "
                                    "--set 'pipeline.room_type=Living Room' "
                                    "--set pipeline.actor_count=4"
                                )
                            },
                        },
                        {
                            "displayName": "upload-results",
                            "alwaysRun": True,
                            "script": {
                                "text": (
                                    "/opt/perpetua-image/bin/upload-batch-task "
                                    "--output-uri gs://your-perpetua-runs/runs/run-01/ "
                                    "--run-id run-01"
                                )
                            },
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
                            "image": (
                                "projects/your-gcp-project/global/images/"
                                "perpetua-worker-abc123"
                            ),
                            "type": "pd-balanced",
                            "sizeGb": 150,
                        },
                    }
                }
            ],
            "serviceAccount": {
                "email": (
                    "perpetua-batch-runner@your-gcp-project.iam.gserviceaccount.com"
                )
            },
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


def test_batch_job_json_is_deterministic() -> None:
    spec = _spec()

    first = json.dumps(build_batch_job(spec), sort_keys=True, separators=(",", ":"))
    second = json.dumps(build_batch_job(spec), sort_keys=True, separators=(",", ":"))

    assert first == second


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "image_uri",
            "projects/your-gcp-project/global/images/family/perpetua-worker",
            "exact Compute Engine image",
        ),
        ("image_uri", "perpetua-worker", "exact Compute Engine image"),
        ("service_account", "default", "service-account email"),
        ("manifest_uri", "https://example.com/run.toml", "gs:// URI"),
        ("output_uri", "gs://bad bucket/run", "gs:// URI"),
        ("run_id", "Run_01", "lowercase GCP resource name"),
        ("seed", -1, "non-negative integer"),
        ("seed", True, "non-negative integer"),
        ("worker_command", "run-batch-task", "absolute path"),
        ("uploader_command", "upload-batch-task", "absolute path"),
        ("overrides", ("pipeline.seed",), "KEY=VALUE"),
    ],
)
def test_batch_job_spec_rejects_invalid_inputs(field, value, message) -> None:
    with pytest.raises(ValueError, match=message):
        _spec(**{field: value})


def test_worker_argv_preserves_override_order() -> None:
    assert _spec(overrides=("a=1", "b=two words")).worker_argv()[-4:] == (
        "--set",
        "a=1",
        "--set",
        "b=two words",
    )


def test_uploader_always_runs_without_masking_pipeline_failure() -> None:
    runnables = build_batch_job(_spec())["taskGroups"][0]["taskSpec"]["runnables"]

    assert "alwaysRun" not in runnables[0]
    assert runnables[1]["alwaysRun"] is True
    assert "ignoreExitStatus" not in runnables[0]
    assert "ignoreExitStatus" not in runnables[1]
