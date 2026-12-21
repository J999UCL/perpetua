"""Optional run bookkeeping shared by the public pipeline commands."""

from __future__ import annotations

import os
from pathlib import Path


def log_stage_completion(job_type: str, result: str | Path) -> None:
    """Record one completed public stage when ``WANDB_PROJECT`` is configured."""

    project = os.environ.get("WANDB_PROJECT")
    if not project:
        return
    import wandb

    run = wandb.init(project=project, job_type=job_type)
    try:
        run.log({"pipeline/stage_complete": 1})
        run.summary["pipeline/result"] = str(result)
        run.summary["pipeline/status"] = "complete"
    finally:
        run.finish()


__all__ = ["log_stage_completion"]
