"""Strict byte-size and SHA-256 verification primitives."""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

_SHA256 = re.compile(r"[0-9a-f]{64}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024


class IntegrityError(ValueError):
    """An artifact does not satisfy its declared byte identity."""


@dataclass(frozen=True)
class FileVerification:
    """Observed identity of one verified regular file."""

    path: Path
    size_bytes: int
    sha256: str


def validate_sha256(value: object, label: str = "sha256") -> str:
    """Return a strict lowercase hexadecimal SHA-256 value."""

    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise IntegrityError(f"{label} must be 64 lowercase hexadecimal characters")
    return value


def validate_digest(value: object, label: str = "digest") -> str:
    """Return a strict ``sha256:<hex>`` digest."""

    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise IntegrityError(f"{label} must be sha256:<64 lowercase hex characters>")
    return value


def validate_size(
    value: object, label: str = "size_bytes", *, positive: bool = False
) -> int:
    """Validate a byte count without accepting booleans as integers."""

    minimum = 1 if positive else 0
    if type(value) is not int or value < minimum:
        qualifier = "positive" if positive else "non-negative"
        raise IntegrityError(f"{label} must be a {qualifier} integer byte count")
    return value


def sha256_stream(
    stream: BinaryIO, *, chunk_bytes: int = DEFAULT_CHUNK_BYTES
) -> tuple[int, str]:
    """Hash a binary stream and return ``(byte_count, lowercase_sha256)``."""

    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise IntegrityError("chunk_bytes must be a positive integer")
    digest = hashlib.sha256()
    size = 0
    while True:
        block = stream.read(chunk_bytes)
        if block == b"":
            break
        if not isinstance(block, bytes):
            raise IntegrityError("artifact stream must be opened in binary mode")
        size += len(block)
        digest.update(block)
    return size, digest.hexdigest()


def verify_stream(
    stream: BinaryIO,
    *,
    expected_size_bytes: int,
    expected_sha256: str,
    label: str = "artifact",
) -> tuple[int, str]:
    """Consume and verify a stream against its exact declared identity."""

    size = validate_size(expected_size_bytes, f"{label}.size_bytes")
    sha256 = validate_sha256(expected_sha256, f"{label}.sha256")
    actual_size, actual_sha256 = sha256_stream(stream)
    if actual_size != size:
        raise IntegrityError(
            f"{label} size mismatch: expected {size} bytes, observed {actual_size}"
        )
    if not hmac.compare_digest(actual_sha256, sha256):
        raise IntegrityError(
            f"{label} SHA-256 mismatch: expected {sha256}, observed {actual_sha256}"
        )
    return actual_size, actual_sha256


def verify_file(
    path: str | Path,
    *,
    expected_size_bytes: int,
    expected_sha256: str,
    label: str = "artifact",
) -> FileVerification:
    """Verify a non-symlink regular file and return its observed identity."""

    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise IntegrityError(f"{label} path must not be a symbolic link: {candidate}")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as error:
        raise IntegrityError(f"{label} is unavailable: {candidate}: {error}") from error
    if not resolved.is_file():
        raise IntegrityError(f"{label} must be a regular file: {resolved}")
    declared_size = validate_size(expected_size_bytes, f"{label}.size_bytes")
    observed_stat_size = resolved.stat().st_size
    if observed_stat_size != declared_size:
        raise IntegrityError(
            f"{label} size mismatch: expected {declared_size} bytes, observed {observed_stat_size}"
        )
    with resolved.open("rb") as stream:
        size, sha256 = verify_stream(
            stream,
            expected_size_bytes=declared_size,
            expected_sha256=expected_sha256,
            label=label,
        )
    return FileVerification(path=resolved, size_bytes=size, sha256=sha256)
