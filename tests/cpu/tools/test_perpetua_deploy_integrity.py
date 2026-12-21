import hashlib
import io

import pytest

from tools.perpetua_deploy.integrity import (
    IntegrityError,
    validate_digest,
    validate_sha256,
    verify_file,
    verify_stream,
)


def test_stream_and_file_verification_require_exact_size_and_sha256(tmp_path) -> None:
    payload = b"strict deployment artifact\n"
    sha256 = hashlib.sha256(payload).hexdigest()
    path = tmp_path / "artifact.bin"
    path.write_bytes(payload)

    assert verify_stream(
        io.BytesIO(payload),
        expected_size_bytes=len(payload),
        expected_sha256=sha256,
    ) == (len(payload), sha256)
    verified = verify_file(
        path,
        expected_size_bytes=len(payload),
        expected_sha256=sha256,
    )
    assert verified.path == path.resolve()
    assert verified.size_bytes == len(payload)
    assert verified.sha256 == sha256


@pytest.mark.parametrize(
    ("size_delta", "sha256", "message"),
    [
        (1, hashlib.sha256(b"data").hexdigest(), "size mismatch"),
        (0, "0" * 64, "SHA-256 mismatch"),
    ],
)
def test_stream_verification_rejects_mismatches(size_delta, sha256, message) -> None:
    with pytest.raises(IntegrityError, match=message):
        verify_stream(
            io.BytesIO(b"data"),
            expected_size_bytes=4 + size_delta,
            expected_sha256=sha256,
        )


def test_integrity_formats_are_strict_lowercase() -> None:
    assert validate_sha256("a" * 64) == "a" * 64
    assert validate_digest("sha256:" + "b" * 64) == "sha256:" + "b" * 64
    with pytest.raises(IntegrityError):
        validate_sha256("A" * 64)
    with pytest.raises(IntegrityError):
        validate_digest("b" * 64)


def test_file_verification_rejects_symbolic_links(tmp_path) -> None:
    target = tmp_path / "target"
    target.write_bytes(b"data")
    link = tmp_path / "link"
    link.symlink_to(target)

    with pytest.raises(IntegrityError, match="symbolic link"):
        verify_file(
            link,
            expected_size_bytes=4,
            expected_sha256=hashlib.sha256(b"data").hexdigest(),
        )
