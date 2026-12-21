"""Pinned Hugging Face model specifications and snapshot selection checks."""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterable

_REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_REVISION = re.compile(r"[0-9a-f]{40}")


class HuggingFaceSpecError(ValueError):
    """A model pin or selected snapshot path is unsafe or unpinned."""


def _validate_pattern(pattern: object, label: str) -> str:
    if not isinstance(pattern, str) or not pattern:
        raise HuggingFaceSpecError(f"{label} must be a nonempty string")
    if (
        pattern.startswith("/")
        or "\\" in pattern
        or any(ord(char) < 32 for char in pattern)
    ):
        raise HuggingFaceSpecError(f"{label} must be a safe relative POSIX pattern")
    if any(part in ("", ".", "..") for part in pattern.split("/")):
        raise HuggingFaceSpecError(f"{label} contains an unsafe path component")
    return pattern


def _validate_patterns(patterns: object, label: str) -> tuple[str, ...]:
    if not isinstance(patterns, tuple):
        raise HuggingFaceSpecError(f"{label} must be a tuple")
    values = tuple(
        _validate_pattern(value, f"{label}[{index}]")
        for index, value in enumerate(patterns)
    )
    if len(set(values)) != len(values):
        raise HuggingFaceSpecError(f"{label} contains duplicate patterns")
    return values


def validate_repo_path(path: object, label: str = "snapshot path") -> str:
    """Validate one relative POSIX repository path."""

    if not isinstance(path, str) or not path:
        raise HuggingFaceSpecError(f"{label} must be a nonempty string")
    if path.startswith("/") or "\\" in path or any(ord(char) < 32 for char in path):
        raise HuggingFaceSpecError(f"{label} must be a safe relative POSIX path")
    candidate = PurePosixPath(path)
    if any(part in ("", ".", "..") for part in candidate.parts):
        raise HuggingFaceSpecError(f"{label} contains an unsafe path component")
    if candidate.as_posix() != path:
        raise HuggingFaceSpecError(f"{label} must be normalized POSIX text")
    return path


@dataclass(frozen=True)
class HuggingFaceModelSpec:
    """One immutable, byte-budgeted Hugging Face snapshot selection."""

    repo_id: str
    revision: str
    selected_bytes: int
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.repo_id, str)
            or _REPO_ID.fullmatch(self.repo_id) is None
        ):
            raise HuggingFaceSpecError("repo_id must be exactly owner/repository")
        if (
            not isinstance(self.revision, str)
            or _REVISION.fullmatch(self.revision) is None
        ):
            raise HuggingFaceSpecError(
                f"{self.repo_id} revision must be one full lowercase 40-character commit"
            )
        if type(self.selected_bytes) is not int or self.selected_bytes <= 0:
            raise HuggingFaceSpecError(
                f"{self.repo_id} selected_bytes must be positive"
            )
        includes = _validate_patterns(self.include, f"{self.repo_id}.include")
        excludes = _validate_patterns(self.exclude, f"{self.repo_id}.exclude")
        if set(includes).intersection(excludes):
            raise HuggingFaceSpecError(
                f"{self.repo_id} includes and excludes the same pattern"
            )

    def selects(self, path: str) -> bool:
        """Return whether the configured filters select a safe repository path."""

        value = validate_repo_path(path)
        included = not self.include or any(
            fnmatch.fnmatchcase(value, pattern) for pattern in self.include
        )
        excluded = any(fnmatch.fnmatchcase(value, pattern) for pattern in self.exclude)
        return included and not excluded

    def snapshot_download_kwargs(
        self, *, local_files_only: bool = False
    ) -> dict[str, object]:
        """Return pinned non-secret arguments for ``snapshot_download``."""

        arguments: dict[str, object] = {
            "repo_id": self.repo_id,
            "revision": self.revision,
            "local_files_only": local_files_only,
        }
        if self.include:
            arguments["allow_patterns"] = list(self.include)
        if self.exclude:
            arguments["ignore_patterns"] = list(self.exclude)
        return arguments


@dataclass(frozen=True)
class HuggingFaceRepoFile:
    """Path and byte size reported for one file in a pinned repository tree."""

    path: str
    size_bytes: int

    def __post_init__(self) -> None:
        validate_repo_path(self.path, "repository file path")
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise HuggingFaceSpecError(
                "repository file size_bytes must be non-negative"
            )


PINNED_HUGGINGFACE_MODELS = (
    HuggingFaceModelSpec(
        repo_id="nvidia/Kimodo-SMPLX-RP-v1",
        revision="1419ba56b734c48bbafb41fefa84088ca94583b5",
        selected_bytes=1_131_248_849,
    ),
    HuggingFaceModelSpec(
        repo_id="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
        revision="31474e395ada192e8ed1586db6be79fb3b70c9c0",
        selected_bytes=176_986_997,
    ),
    HuggingFaceModelSpec(
        repo_id="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
        revision="baa8ebf04a1c2500e61288e7dad65e8ae42601a7",
        selected_bytes=167_894_567,
    ),
    HuggingFaceModelSpec(
        repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
        revision="8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
        selected_bytes=16_069_770_785,
        exclude=("original/**",),
    ),
)


def validate_pinned_models(
    models: Iterable[HuggingFaceModelSpec],
) -> tuple[HuggingFaceModelSpec, ...]:
    """Require the exact audited model list, revisions, filters, sizes, and order."""

    values = tuple(models)
    if values != PINNED_HUGGINGFACE_MODELS:
        raise HuggingFaceSpecError(
            "Hugging Face model specifications differ from the audited pins"
        )
    return values


def validate_snapshot_paths(
    spec: HuggingFaceModelSpec, paths: Iterable[str]
) -> tuple[str, ...]:
    """Require a nonempty, duplicate-free set of paths selected by ``spec``."""

    values = tuple(validate_repo_path(path) for path in paths)
    if not values:
        raise HuggingFaceSpecError(f"{spec.repo_id} snapshot selection is empty")
    if len(set(values)) != len(values):
        raise HuggingFaceSpecError(
            f"{spec.repo_id} snapshot selection has duplicate paths"
        )
    rejected = tuple(path for path in values if not spec.selects(path))
    if rejected:
        raise HuggingFaceSpecError(
            f"{spec.repo_id} snapshot contains paths excluded by the lock: {list(rejected)}"
        )
    return values


def validate_repo_file_selection(
    spec: HuggingFaceModelSpec, files: Iterable[HuggingFaceRepoFile]
) -> tuple[HuggingFaceRepoFile, ...]:
    """Select remote metadata and require its total to equal the audited byte count."""

    values = tuple(files)
    paths = tuple(item.path for item in values)
    if len(set(paths)) != len(paths):
        raise HuggingFaceSpecError(
            f"{spec.repo_id} repository metadata has duplicate paths"
        )
    selected = tuple(item for item in values if spec.selects(item.path))
    if not selected:
        raise HuggingFaceSpecError(f"{spec.repo_id} repository selection is empty")
    selected_bytes = sum(item.size_bytes for item in selected)
    if selected_bytes != spec.selected_bytes:
        raise HuggingFaceSpecError(
            f"{spec.repo_id} selected byte total differs from the audited lock: "
            f"expected {spec.selected_bytes}, observed {selected_bytes}"
        )
    return selected
