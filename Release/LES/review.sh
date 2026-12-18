#!/usr/bin/env bash
# Reconstruct the analysis workspace without modifying the archived data.
set -euo pipefail
cd "$(dirname "$0")/../.."
repo=$PWD
e=$repo/Benchmarks/ChannelWMLES
sha256sum -c "$e/A5_20261218.sha256"
for d in "$e/w22_20261217" "$e/w22_20261217/closure"; do
    (cd "$d" && sha256sum -c --quiet archive.sha256)
done
python3 -B Release/LES/review_tgv.py
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ln -s "$repo"/Release/LES/reference/v{31,32} "$tmp/"
ln -s "$e/h48_20261217" "$tmp/w21h"
mkdir "$tmp/w21long"
cd "$tmp/w21long"
for a in long_20261217 paired_20261217; do
    cp -R "$e/$a/." .
done
cp "$e/w22_20261217/review.py" .
export PYTHONPATH="$e${PYTHONPATH:+:$PYTHONPATH}"
OPENBLAS_NUM_THREADS=1 python3 -B review.py
cmp profiles.json "$e/w22_20261217/profiles.json"
echo "W2.2 profile and margin replay passed"
