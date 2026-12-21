#!/usr/bin/env bash
set -euo pipefail

exec /usr/local/bin/docker-entrypoint \
    /opt/perpetua-runtime/scripts/container-dev-entrypoint.sh "$@"
