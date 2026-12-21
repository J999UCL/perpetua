#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: install-container.sh --root PATH --hf-token-file PATH --gpu INDEX

Initialise the Infinigen submodule, then install the Singularity runtime recorded
in runtime/deployment-lock.toml. Place SMPL-X and BEDLAM below
PATH/perpetua-data/assets first; see docs/assets.md.
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
git -C "$root" submodule update --init --recursive

runs="$root/configs/runs/indoor"
if test ! -e "$runs/single-room-pointtracking-4actors-240.toml"; then
    cp -- "$runs/single-room-pointtracking-4actors-240.example.toml" \
        "$runs/single-room-pointtracking-4actors-240.toml"
fi

exec python3 "$root/tools/local_container.py" install "$@"
