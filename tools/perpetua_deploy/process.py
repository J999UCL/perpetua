"""Small fail-closed process and filesystem helpers for deployment."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Sequence


class DeploymentError(RuntimeError):
    """A deployment operation could not satisfy its declared contract."""


def require_command(name: str) -> str:
    """Return the absolute command path or fail without guessing alternatives."""

    path = shutil.which(name)
    if path is None:
        raise DeploymentError(f"required command is unavailable: {name}")
    return path


def run(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    input_text: str | None = None,
    capture: bool = True,
    timeout: int | None = None,
) -> str:
    """Run one non-shell command and report a bounded, reproducible failure."""

    completed = subprocess.run(
        list(command),
        cwd=cwd,
        env=env,
        input=input_text,
        text=True,
        capture_output=capture,
        timeout=timeout,
        check=False,
    )
    if completed.returncode:
        detail = ""
        if capture:
            detail = (completed.stderr or completed.stdout).strip()
        suffix = f"\n{detail}" if detail else ""
        raise DeploymentError(
            f"command failed with exit {completed.returncode}: "
            f"{shlex.join(command)}{suffix}"
        )
    return completed.stdout.rstrip() if capture else ""


def strict_json(source: str | bytes, *, label: str) -> object:
    """Decode JSON while rejecting duplicate object keys."""

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise DeploymentError(f"duplicate JSON key {key!r} in {label}")
            result[key] = value
        return result

    try:
        return json.loads(source, object_pairs_hook=unique)
    except DeploymentError:
        raise
    except (UnicodeError, json.JSONDecodeError) as error:
        raise DeploymentError(f"invalid JSON from {label}: {error}") from error


def atomic_write(path: Path, payload: bytes, *, mode: int = 0o644) -> None:
    """Atomically replace a file and fsync both file and parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        temporary = Path(name)
        with os.fdopen(descriptor, "wb") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        parent = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
