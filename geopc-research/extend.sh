#!/usr/bin/env bash
# Explicit, opt-in follow-up using the original manifest-driven geopc-pm preparer.
set -eo pipefail
umask 077
[[ "${NERSC_HOST:-}" == perlmutter && -n "${PSCRATCH:-}" ]] || exit 2
cd "$(dirname "$0")"
case "${1:-}" in
  5y) prior=0012-QT ;;
  10y) prior=0012-QT-5y ;;
  20y) prior=0012-QT-10y ;;
  *) echo 'Use bash extend.sh 5y prepare, prep-status, pilot, world, or status'; exit 2 ;;
esac
export PERIOD=$1 START_YEAR=12 MOISTURE=QT REGION=8 TARGETS_PER_TIME=4
shift
[[ $# -gt 0 ]] || exit 2
if [[ "$1" != status && "$1" != prep-status ]]; then
  prev="$PSCRATCH/geopc-research/$prior/r08/status.json"
  [[ -f "$prev" ]] && grep -q '"stage": "COMPLETE"' "$prev" ||
    { echo "Finish the previous pilot before scaling. See $prev"; exit 2; }
fi
case "$1" in
  prepare|prep-status)
    [[ -f "$HOME/geopc-pm/run.sh" ]] || { echo 'Original geopc-pm preparer missing'; exit 2; }
    export WALL_MINUTES=${WALL_MINUTES:-300}
    if [[ "$1" == prepare ]]; then bash "$HOME/geopc-pm/run.sh" pilot
    else bash "$HOME/geopc-pm/run.sh" status; fi
    ;;
  status|pilot|validate|world|gpu|bench)
    export GEOPC_PERIOD="$PERIOD"
    bash run.sh "$@" ;;
  *) exit 2 ;;
esac
