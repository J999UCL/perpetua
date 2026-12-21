#!/usr/bin/env bash
set -euo pipefail

export PERPETUA_BUILD_MANIFEST="${PERPETUA_BUILD_MANIFEST:-/opt/perpetua-runtime/build-manifest.json}"
export PERPETUA_PIPELINE_SOURCE_ROOT="${PERPETUA_PIPELINE_SOURCE_ROOT:-/workspace/perpetua}"
export PERPETUA_INFINIGEN_SOURCE_ROOT="${PERPETUA_INFINIGEN_SOURCE_ROOT:-/workspace/perpetua/third_party/infinigen}"
export PERPETUA_INFINIGEN_DEV_SOURCE="${PERPETUA_INFINIGEN_DEV_SOURCE:-${PERPETUA_INFINIGEN_SOURCE_ROOT}/src}"
export PERPETUA_INFINIGEN_NATIVE_ROOT="${PERPETUA_INFINIGEN_NATIVE_ROOT:-/opt/perpetua-native/infinigen}"
export PERPETUA_RUNTIME_TEMP_ROOT="${PERPETUA_RUNTIME_TEMP_ROOT:-/run/perpetua}"
export PERPETUA_RUNTIME_IDENTITY="${PERPETUA_RUNTIME_IDENTITY:-${PERPETUA_RUNTIME_TEMP_ROOT}/runtime-identity.json}"

if [[ ! -d "${PERPETUA_RUNTIME_TEMP_ROOT}" || ! -w "${PERPETUA_RUNTIME_TEMP_ROOT}" ]]; then
    echo "runtime temp root must be a writable directory: ${PERPETUA_RUNTIME_TEMP_ROOT}" >&2
    exit 1
fi

PYTHONPATH="${PERPETUA_PIPELINE_SOURCE_ROOT}/src:/opt/perpetua/lib/python3.11/site-packages" \
    /opt/perpetua/bin/python -m perpetua_runtime_support.bootstrap

infinigen_overlay="$(dirname "${PERPETUA_RUNTIME_IDENTITY}")/infinigen-overlay"
export PYTHONPATH="${infinigen_overlay}:${PERPETUA_PIPELINE_SOURCE_ROOT}/src:/opt/perpetua/lib/python3.11/site-packages${PYTHONPATH:+:${PYTHONPATH}}"
export PATH="${PERPETUA_PIPELINE_SOURCE_ROOT}/bin:${PATH}"

exec "$@"
