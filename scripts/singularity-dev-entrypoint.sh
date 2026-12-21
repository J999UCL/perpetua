#!/usr/bin/env bash
set -euo pipefail

case "${PERPETUA_RUNTIME_ARTIFACT_FORMAT:-}" in
    sif|sandbox) ;;
    *)
        echo "Singularity development entrypoint requires a sif or sandbox runtime artifact" >&2
        exit 1
        ;;
esac

exec /workspace/perpetua/scripts/container-dev-entrypoint.sh "$@"
