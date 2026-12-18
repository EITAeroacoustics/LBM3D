#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
build=${1:?absolute build directory}
prefix=${2:?absolute unused install prefix}
[[ "$build" == /* && "$prefix" == /* && ! -e "$prefix" ]] ||
    { echo "Use absolute paths and an unused prefix" >&2; exit 2; }
for target in cpu gpu; do
    cmake --install "$build/$target" --component Runtime --prefix "$prefix"
done
for tool in exaflow exaflow_preprocess lbm3d_layout; do
    test -x "$prefix/bin/$tool"
done
cp -R Release/LES/{inputs,check.py,expected.json,RUNTIME.md,notices} "$prefix/"
cp Release/LES/VERSION "$prefix/"
cd "$prefix"
find bin share inputs notices -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS
sha256sum VERSION check.py expected.json RUNTIME.md >>SHA256SUMS
sha256sum --quiet -c SHA256SUMS
