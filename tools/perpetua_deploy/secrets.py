"""Explicit secret sources that never place values in process arguments."""

from __future__ import annotations

import re
import shlex
import stat
from pathlib import Path
from typing import Iterable

from .process import DeploymentError

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def load_dotenv(path: str | Path, *, allowed: Iterable[str]) -> dict[str, str]:
    """Read a strict dotenv file and return only explicitly allowlisted keys."""

    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise DeploymentError(f"secrets file must not be a symbolic link: {candidate}")
    try:
        resolved = candidate.resolve(strict=True)
        source = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise DeploymentError(
            f"could not read secrets file {candidate}: {error}"
        ) from error
    if not resolved.is_file():
        raise DeploymentError(f"secrets path must be a regular file: {resolved}")
    permissions = stat.S_IMODE(resolved.stat().st_mode)
    if permissions & 0o077:
        raise DeploymentError(
            f"secrets file must be private (chmod 600): {resolved} has mode {permissions:o}"
        )

    requested = frozenset(allowed)
    result: dict[str, str] = {}
    seen: set[str] = set()
    for line_number, raw_line in enumerate(source.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, raw_value = line.partition("=")
        key = key.strip()
        if not separator or _KEY.fullmatch(key) is None:
            raise DeploymentError(f"invalid dotenv assignment on line {line_number}")
        if key in seen:
            raise DeploymentError(f"duplicate dotenv key {key!r} on line {line_number}")
        seen.add(key)
        lexer = shlex.shlex(raw_value, posix=True)
        lexer.whitespace_split = True
        lexer.commenters = "#"
        try:
            tokens = list(lexer)
        except ValueError as error:
            raise DeploymentError(
                f"invalid quoted dotenv value for {key!r} on line {line_number}"
            ) from error
        if len(tokens) > 1:
            raise DeploymentError(
                f"unquoted whitespace in dotenv value for {key!r} on line {line_number}"
            )
        value = tokens[0] if tokens else ""
        if key in requested:
            if not value or any(ord(character) < 32 for character in value):
                raise DeploymentError(
                    f"secret {key} must be nonempty and contain no controls"
                )
            result[key] = value
    return result


def require_dotenv_secret(path: str | Path, key: str) -> str:
    values = load_dotenv(path, allowed=(key,))
    if key not in values:
        raise DeploymentError(
            f"required secret {key} is absent from {Path(path).expanduser()}"
        )
    return values[key]
