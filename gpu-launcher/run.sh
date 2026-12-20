#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
p=/global/common/software/nersc9/pytorch/2.13.0/bin/python
if [[ ! -x "$p" ]]; then p=$(command -v python3); fi
exec "$p" -u next.py "$@"

