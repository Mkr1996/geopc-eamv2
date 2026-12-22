#!/usr/bin/env bash
# Reconstruct the exact patched experiment in a fresh directory. No scheduler calls.
set -eo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
patch="$root/capacity-control/patches/capacity_control.patch"
dest=$(mktemp -d "${GEOPC_WORK_PARENT:-$HOME}/geopc-capacity.XXXXXX")
cp -R "$root/geopc-research" "$dest/"
cd "$dest"
git apply --check "$patch"
git apply "$patch"
printf '%s\n' "$dest/geopc-research"
