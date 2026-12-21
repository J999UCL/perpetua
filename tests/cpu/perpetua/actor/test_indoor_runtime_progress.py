import json
import queue
import threading
from collections import deque
from io import StringIO
from types import SimpleNamespace

from perpetua.pipelines.indoor.actor import runtime_io
from perpetua.pipelines.indoor.actor.runtime_io import (
    _parse_kimodo_progress_line,
)
from perpetua.pipelines.shared.kimodo.runtime import (
    RUNTIME_RESPONSE_PREFIX,
)


def test_kimodo_progress_parser_distinguishes_loading_and_inference() -> None:
    assert _parse_kimodo_progress_line(
        "Loading weights: 12%|##        | 36/290 [00:01<00:05, 50.0it/s]"
    ) == ("kimodo_model_loading", 36, 290)
    assert _parse_kimodo_progress_line(
        " 50%|#####     | 50/100 [00:02<00:02, 25.0it/s]"
    ) == ("kimodo_inference", 50, 100)


def test_kimodo_progress_parser_ignores_non_progress_output() -> None:
    assert _parse_kimodo_progress_line("WARNING: generated 12/100 frames") is None


def test_runtime_worker_forwards_kimodo_progress(tmp_path) -> None:
    manifest = tmp_path / "runtime_manifest.json"
    manifest.write_text('{"completed_candidate_count": 1}', encoding="utf-8")
    response = json.dumps(
        {"status": "ok", "runtime_manifest_path": str(manifest)}
    )
    worker = object.__new__(runtime_io._KimodoRuntimeWorker)
    worker.process = SimpleNamespace(
        poll=lambda: None,
        stdin=StringIO(),
        stdout=iter(
            (
                "Loading weights: 12%|##        | 36/290 [00:01<00:05, 50.0it/s]\n",
                f"{RUNTIME_RESPONSE_PREFIX}{response}\n",
            )
        ),
    )
    worker._pending = deque()
    worker._results = queue.Queue()
    events = []

    # Submit before starting the reader thread: the canned stdout below has
    # its response available immediately (unlike a real subprocess, which
    # can't answer before it receives the request), so starting the reader
    # first could race ahead of _pending.append() inside submit().
    worker.submit(
        tmp_path / "request.json",
        tmp_path / "runtime.log",
        progress_callback=events.append,
        progress_details={"attempt": 2},
    )
    worker._reader_thread = threading.Thread(
        target=worker._read_responses, daemon=True
    )
    worker._reader_thread.start()

    assert worker.wait_one() == manifest.resolve()

    event = events.pop()
    assert event.pop("elapsed_seconds") >= 0.0
    assert event == {
        "kind": "actor",
        "phase": "kimodo_model_loading",
        "completed": 36,
        "total": 290,
        "runtime_progress_label": "kimodo_model_loading",
        "attempt": 2,
    }
