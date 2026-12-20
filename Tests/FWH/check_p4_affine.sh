#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
python3 "$root/Tools/incremental_build.py" "$1" lbm3d_p4_affine
"$1/lbm3d_p4_affine"
