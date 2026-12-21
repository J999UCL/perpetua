#!/usr/bin/env python3
"""Validate and build the dependency/native procedural tracking OCI image."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
if SOURCE.is_dir():
    sys.path.insert(0, str(SOURCE))

from perpetua_runtime_support.fingerprints import compute_image_contract  # noqa: E402

DEFAULT_LOCK = ROOT / "runtime" / "runtime-lock.toml"
DEFAULT_INFINIGEN = ROOT / "third_party" / "infinigen"
DEFAULT_KIMODO = ROOT / "third_party" / "kimodo"

_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_INPUT_FIELDS = {
    "runtime_support_sha256",
    "python_lock_sha256",
    "infinigen_native_sha256",
    "kimodo_input_sha256",
}
_LOCK_FIELDS = {
    "runtime": {
        "python",
        "python_abi",
        "blender",
        "blender_python_abi",
        "blender_sha256",
        "bpy",
        "bpy_wheel_metadata_tag",
        "cuda",
        "pytorch",
        "torch_index_url",
        "warp",
        "bvhio",
        "pip",
        "setuptools",
        "wheel",
        "cython",
    },
    "container": {"platform", "conda_base", "cuda_base"},
}
_BLENDER_EXTENSIONS = {
    "antlandscape": "ANTLANDSCAPE",
    "extra_mesh_objects": "EXTRA_MESH_OBJECTS",
    "real_snow": "REAL_SNOW",
}
_BLENDER_EXTENSION_FIELDS = {"version", "archive_sha256", "archive_url"}


class BuildConfigurationError(RuntimeError):
    """The dependency/native image cannot be built from supplied inputs."""


def _run(command: Sequence[str], *, cwd: Path | None = None) -> str:
    completed = subprocess.run(
        list(command),
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        rendered = " ".join(command)
        raise BuildConfigurationError(
            f"command failed with exit {completed.returncode}: {rendered}\n{detail}"
        )
    return completed.stdout.rstrip()


def _load_lock(path: Path) -> dict[str, Any]:
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        raise BuildConfigurationError(
            f"could not read runtime lock {path}: {error}"
        ) from error

    expected_root = {
        "schema_version",
        "native_sources",
        "blender_extensions",
        *_LOCK_FIELDS,
    }
    if set(document) != expected_root or document.get("schema_version") != 2:
        raise BuildConfigurationError(
            f"runtime lock root must be schema version 2 with fields {sorted(expected_root)}"
        )
    for section, fields in _LOCK_FIELDS.items():
        value = document.get(section)
        if not isinstance(value, dict) or set(value) != fields:
            actual = sorted(value) if isinstance(value, dict) else type(value).__name__
            raise BuildConfigurationError(
                f"runtime lock {section} fields must be {sorted(fields)}, got {actual}"
            )
        for field in fields:
            if not isinstance(value[field], str) or not value[field].strip():
                raise BuildConfigurationError(
                    f"runtime lock {section}.{field} must be a nonempty string"
                )
    native_sources = document.get("native_sources")
    if not isinstance(native_sources, dict) or set(native_sources) != {"kimodo"}:
        raise BuildConfigurationError(
            "runtime lock native_sources must contain only kimodo"
        )
    kimodo = native_sources["kimodo"]
    if not isinstance(kimodo, dict) or set(kimodo) != {"repository", "commit"}:
        raise BuildConfigurationError(
            "runtime lock native_sources.kimodo must contain repository and commit"
        )
    if any(not isinstance(value, str) or not value.strip() for value in kimodo.values()):
        raise BuildConfigurationError(
            "runtime lock native_sources.kimodo values must be nonempty strings"
        )
    blender_extensions = document.get("blender_extensions")
    if not isinstance(blender_extensions, dict) or set(blender_extensions) != set(
        _BLENDER_EXTENSIONS
    ):
        raise BuildConfigurationError(
            "runtime lock blender_extensions must contain exactly "
            f"{sorted(_BLENDER_EXTENSIONS)}"
        )
    for extension_id, extension in blender_extensions.items():
        if not isinstance(extension, dict) or set(extension) != _BLENDER_EXTENSION_FIELDS:
            actual = (
                sorted(extension)
                if isinstance(extension, dict)
                else type(extension).__name__
            )
            raise BuildConfigurationError(
                f"runtime lock blender_extensions.{extension_id} fields must be "
                f"{sorted(_BLENDER_EXTENSION_FIELDS)}, got {actual}"
            )
        if any(
            not isinstance(value, str) or not value.strip()
            for value in extension.values()
        ):
            raise BuildConfigurationError(
                f"runtime lock blender_extensions.{extension_id} values must be "
                "nonempty strings"
            )
        archive_sha256 = extension["archive_sha256"]
        if _HEX64.fullmatch(archive_sha256) is None:
            raise BuildConfigurationError(
                f"runtime lock blender_extensions.{extension_id}.archive_sha256 "
                "must be lowercase hex64"
            )
        expected_url_prefix = (
            "https://extensions.blender.org/download/"
            f"sha256:{archive_sha256}/add-on-"
        )
        if not extension["archive_url"].startswith(expected_url_prefix):
            raise BuildConfigurationError(
                f"runtime lock blender_extensions.{extension_id}.archive_url must be "
                "a checksum-addressed official Blender Extensions URL"
            )
    for field in ("conda_base", "cuda_base"):
        if "@sha256:" not in document["container"][field]:
            raise BuildConfigurationError(
                f"runtime lock container.{field} must be digest pinned"
            )
    if _COMMIT.fullmatch(kimodo["commit"]) is None:
        raise BuildConfigurationError(
            "runtime lock native_sources.kimodo.commit must be a full commit"
        )
    return document


def _git(repository: Path, *arguments: str) -> str:
    return _run(("git", "-C", str(repository), *arguments))


def _verify_checkout(
    name: str,
    repository: Path,
    *,
    expected_commit: str | None = None,
    require_submodules: bool = False,
) -> Path:
    try:
        resolved = repository.expanduser().resolve(strict=True)
    except OSError as error:
        raise BuildConfigurationError(
            f"{name} checkout is unavailable: {repository}"
        ) from error
    if not resolved.is_dir():
        raise BuildConfigurationError(f"{name} checkout is not a directory: {resolved}")
    top_level = Path(_git(resolved, "rev-parse", "--show-toplevel")).resolve()
    if top_level != resolved:
        raise BuildConfigurationError(
            f"{name} context must be a repository root: {resolved}"
        )
    commit = _git(resolved, "rev-parse", "HEAD")
    if _COMMIT.fullmatch(commit) is None:
        raise BuildConfigurationError(f"{name} HEAD is not a full commit")
    if expected_commit is not None and commit != expected_commit:
        raise BuildConfigurationError(
            f"{name} must be {expected_commit}; found {commit}"
        )
    status = _git(resolved, "status", "--porcelain", "--untracked-files=all")
    if status:
        raise BuildConfigurationError(f"{name} checkout is not clean:\n{status}")
    if require_submodules:
        submodules = _git(resolved, "submodule", "status", "--recursive")
        invalid = [
            line for line in submodules.splitlines() if line[:1] in {"-", "+", "U"}
        ]
        if invalid:
            raise BuildConfigurationError(
                f"{name} recursive submodules are not initialized at recorded revisions:\n"
                + "\n".join(invalid)
            )
    return resolved


def _validate_contract(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != {"runtime_spec_sha256", "inputs"}:
        raise BuildConfigurationError(
            "image contract must contain exactly runtime_spec_sha256 and inputs"
        )
    runtime_spec = value.get("runtime_spec_sha256")
    inputs = value.get("inputs")
    if not isinstance(runtime_spec, str) or _HEX64.fullmatch(runtime_spec) is None:
        raise BuildConfigurationError("runtime_spec_sha256 must be bare lowercase hex64")
    if not isinstance(inputs, dict) or set(inputs) != _INPUT_FIELDS:
        raise BuildConfigurationError(
            f"image contract inputs must be {sorted(_INPUT_FIELDS)}"
        )
    for name, digest in inputs.items():
        if not isinstance(digest, str) or _HEX64.fullmatch(digest) is None:
            raise BuildConfigurationError(f"image contract {name} must be lowercase hex64")
    return {"runtime_spec_sha256": runtime_spec, "inputs": dict(inputs)}


def _compute_contract(pipeline: Path, infinigen: Path, kimodo: Path) -> dict[str, object]:
    try:
        value = compute_image_contract(pipeline, infinigen, kimodo)
    except (OSError, RuntimeError, ValueError) as error:
        raise BuildConfigurationError(f"could not compute image contract: {error}") from error
    return _validate_contract(value)


def _build_arguments(
    lock: Mapping[str, Any], contract: Mapping[str, object]
) -> list[tuple[str, str]]:
    runtime = lock["runtime"]
    inputs = contract["inputs"]
    if not isinstance(inputs, Mapping):
        raise BuildConfigurationError("image contract inputs are invalid")
    arguments = [
        ("CONDA_BASE", lock["container"]["conda_base"]),
        ("CUDA_BASE", lock["container"]["cuda_base"]),
        ("PYTHON_VERSION", runtime["python"]),
        ("PYTHON_ABI", runtime["python_abi"]),
        ("BLENDER_PYTHON_ABI", runtime["blender_python_abi"]),
        ("PIP_VERSION", runtime["pip"]),
        ("SETUPTOOLS_VERSION", runtime["setuptools"]),
        ("WHEEL_VERSION", runtime["wheel"]),
        ("CYTHON_VERSION", runtime["cython"]),
        ("TORCH_VERSION", runtime["pytorch"]),
        ("TORCH_INDEX_URL", runtime["torch_index_url"]),
        ("CUDA_VERSION", runtime["cuda"]),
        ("WARP_VERSION", runtime["warp"]),
        ("BVHIO_VERSION", runtime["bvhio"]),
        ("BLENDER_VERSION", runtime["blender"]),
        ("BLENDER_SHA256", runtime["blender_sha256"]),
        ("BPY_VERSION", runtime["bpy"]),
        ("BPY_WHEEL_METADATA_TAG", runtime["bpy_wheel_metadata_tag"]),
        ("PERPETUA_RUNTIME_SPEC_SHA256", str(contract["runtime_spec_sha256"])),
        ("PERPETUA_RUNTIME_SUPPORT_SHA256", str(inputs["runtime_support_sha256"])),
        ("PERPETUA_PYTHON_LOCK_SHA256", str(inputs["python_lock_sha256"])),
        ("PERPETUA_INFINIGEN_NATIVE_SHA256", str(inputs["infinigen_native_sha256"])),
        ("PERPETUA_KIMODO_INPUT_SHA256", str(inputs["kimodo_input_sha256"])),
    ]
    for extension_id, prefix in _BLENDER_EXTENSIONS.items():
        extension = lock["blender_extensions"][extension_id]
        arguments.extend(
            (
                (f"{prefix}_VERSION", extension["version"]),
                (f"{prefix}_SHA256", extension["archive_sha256"]),
                (f"{prefix}_URL", extension["archive_url"]),
            )
        )
    return arguments


def _build_command(
    *,
    lock: Mapping[str, Any],
    contract: Mapping[str, object],
    pipeline: Path,
    infinigen: Path,
    kimodo: Path,
    tag: str,
    metadata: Path,
    push: bool,
) -> list[str]:
    command = [
        "docker",
        "buildx",
        "build",
        "--platform",
        lock["container"]["platform"],
        "--build-context",
        f"infinigen={infinigen}",
        "--build-context",
        f"kimodo={kimodo}",
        "--metadata-file",
        str(metadata),
        "--tag",
        tag,
        "--push" if push else "--load",
    ]
    for name, value in _build_arguments(lock, contract):
        command.extend(("--build-arg", f"{name}={value}"))
    command.append(str(pipeline))
    return command


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="Explicit local or registry image tag")
    parser.add_argument("--infinigen", type=Path, default=DEFAULT_INFINIGEN)
    parser.add_argument("--kimodo", type=Path, default=DEFAULT_KIMODO)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument(
        "--push",
        action="store_true",
        help="Push the result instead of loading it into the local image store",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Emit the validated image contract without invoking Docker",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.check_only and not args.tag:
        raise BuildConfigurationError("--tag is required unless --check-only is used")
    if args.check_only and args.push:
        raise BuildConfigurationError("--push cannot be used with --check-only")

    lock_path = args.lock.expanduser().resolve(strict=True)
    lock = _load_lock(lock_path)
    pipeline = _verify_checkout("pipeline", ROOT)
    infinigen = _verify_checkout(
        "Infinigen fork", args.infinigen, require_submodules=True
    )
    kimodo = _verify_checkout(
        "Kimodo",
        args.kimodo,
        expected_commit=lock["native_sources"]["kimodo"]["commit"],
    )
    contract = _compute_contract(pipeline, infinigen, kimodo)

    if args.check_only:
        print(json.dumps(contract, sort_keys=True))
        return 0

    with tempfile.TemporaryDirectory(prefix="perpetua-build-") as temporary:
        metadata = Path(temporary) / "metadata.json"
        command = _build_command(
            lock=lock,
            contract=contract,
            pipeline=pipeline,
            infinigen=infinigen,
            kimodo=kimodo,
            tag=args.tag,
            metadata=metadata,
            push=args.push,
        )
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            raise BuildConfigurationError(
                f"Docker build failed with exit {completed.returncode}"
            )
        try:
            result = json.loads(metadata.read_text(encoding="utf-8"))
            digest = result["containerimage.digest"]
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError) as error:
            raise BuildConfigurationError(
                f"Docker did not write an image digest to {metadata}"
            ) from error
        if not isinstance(digest, str) or _DIGEST.fullmatch(digest) is None:
            raise BuildConfigurationError(
                f"Docker returned an invalid image digest: {digest!r}"
            )
    print(f"PERPETUA_IMAGE_DIGEST={digest}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (BuildConfigurationError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
