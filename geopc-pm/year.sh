#!/usr/bin/env bash
# Known EAMv2 AI archive. Inventory and data preparation only.
set -eo pipefail
cd "$(dirname "$0")"
export ACCOUNT=m5289 START_YEAR=12 MOISTURE=QT PERIOD=1y
export REGION="${REGION:-8}" TARGETS_PER_TIME="${TARGETS_PER_TIME:-4}"
export WALL_MINUTES="${WALL_MINUTES:-60}"
unset FINAL_TEST
bash run.sh "${1:-pilot}"
