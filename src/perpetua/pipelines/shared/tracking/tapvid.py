# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Compatibility facade for strict, Blender-free TAPVid packaging."""

from perpetua.pipelines.shared.tracking.tapvid_media import (
    pack_jpeg_bytes,
    write_jpeg_bytes_array,
)
from perpetua.pipelines.shared.tracking.tapvid_types import (
    FORBIDDEN_RAW_NAME_TOKENS,
    FORBIDDEN_RAW_SUFFIXES,
    QUERY_SELECTION_SEED,
    ROOT_ARRAY_FILES,
    VIEW_ARRAY_FILES,
    TAPVidSequenceInfo,
    TAPVidValidationError,
    TAPVidView,
    select_queries_xytv,
)
from perpetua.pipelines.shared.tracking.tapvid_validator import (
    validate_tapvid_sequence,
)
from perpetua.pipelines.shared.tracking.tapvid_writer import (
    TAPVidSequenceWriter,
    write_tapvid_sequence,
)

__all__ = [
    "FORBIDDEN_RAW_NAME_TOKENS",
    "FORBIDDEN_RAW_SUFFIXES",
    "QUERY_SELECTION_SEED",
    "ROOT_ARRAY_FILES",
    "TAPVidSequenceInfo",
    "TAPVidSequenceWriter",
    "TAPVidValidationError",
    "TAPVidView",
    "VIEW_ARRAY_FILES",
    "pack_jpeg_bytes",
    "select_queries_xytv",
    "validate_tapvid_sequence",
    "write_jpeg_bytes_array",
    "write_tapvid_sequence",
]
