"""Command line for bounded concurrent full-pipeline batches."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path

from .batch import run_batch
from .batch_telemetry import monitor_resources


def _default_manifest() -> Path:
    return Path(__file__).resolve().parents[3] / "configs/runs/indoor/single-room-pointtracking-4actors-240.toml"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="perpetua batch",
        description="Run and asynchronously publish independent pipeline attempts.",
    )
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--parallel", default=5, type=int)
    parser.add_argument("--manifest", type=Path, default=_default_manifest())
    parser.add_argument("--batch-name")
    parser.add_argument("--work-root", required=True, type=Path)
    parser.add_argument("--publish-root", required=True, type=Path)
    parser.add_argument("--runtime-profile", default="deployed")
    parser.add_argument("--manifest-config-base", type=Path)
    arguments = parser.parse_args(argv)
    stop = threading.Event()
    with tempfile.TemporaryDirectory(prefix="perpetua-batch-telemetry-") as directory:
        telemetry_root = Path(directory)

        def collect_resources() -> None:
            try:
                monitor_resources(
                    telemetry_root,
                    stop,
                    scratch_root=arguments.work_root,
                )
            except Exception as error:
                (telemetry_root / "resource-telemetry-error.json").write_text(
                    json.dumps(
                        {
                            "error_type": type(error).__name__,
                            "message": str(error),
                        },
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )

        monitor = threading.Thread(
            target=collect_resources,
            name="batch-resource-telemetry",
        )
        monitor.start()
        try:
            result = run_batch(
                count=arguments.count,
                parallel=arguments.parallel,
                manifest=arguments.manifest,
                batch_name=arguments.batch_name,
                work_root=arguments.work_root,
                publish_root=arguments.publish_root,
                runtime_profile=arguments.runtime_profile,
                manifest_config_base=arguments.manifest_config_base,
            )
        finally:
            stop.set()
            monitor.join()
        for source in telemetry_root.iterdir():
            shutil.copy2(source, result.batch_root / source.name)
    print(json.dumps(result.as_dict(), sort_keys=True))
    return 0


__all__ = ["main"]
