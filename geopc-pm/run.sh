#!/usr/bin/env bash
# Invoke from a Perlmutter login node. Default action only discovers sources and reads a header.
set -eo pipefail
umask 077
[[ "${NERSC_HOST:-}" == perlmutter && -n "${PSCRATCH:-}" ]] || {
  echo 'Use a Perlmutter login node with PSCRATCH set.' >&2
  exit 2
}
cd "$(dirname "$0")"
export CODE_DIR="$PWD"
export ACCOUNT="${ACCOUNT:-m5289}"
export PERIOD="${PERIOD:-30d}"
export MOISTURE="${MOISTURE:-Q}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
stage=${1:-probe}
source "$CODE_DIR/env.sh"
base=$(python "$CODE_DIR/locate.py" path)
echo "Output directory: $base"
case "$stage" in
  probe)
    iris | awk -v a="$ACCOUNT" 'NR<3 || $1==a || $1==a"_g"' || true
    python -u "$CODE_DIR/probe.py" 2>&1 | tee "$base/logs/probe.log"
    ;;
  status)
    test -f "$base/logs/jobs.txt" && tail -5 "$base/logs/jobs.txt"
    if [[ -s "$base/logs/jobs.txt" ]]; then
      last=$(tail -1 "$base/logs/jobs.txt" | awk '{print $1}')
      sacct -X -j "$last" --format=JobID,State,Elapsed,ExitCode
      if [[ -f "$base/logs/$last.out" ]]; then tail -14 "$base/logs/$last.out"; fi
    fi
    if [[ -f "$base/pilot_status.json" ]]; then
      cat "$base/pilot_status.json"; echo
      ls -lh "$base"/geopc-report-*.zip 2>/dev/null || true
    elif [[ -f "$base/inventory/summary.json" ]]; then cat "$base/inventory/summary.json"; echo; fi
    ;;
  inventory|prepare|samples|pilot)
    if [[ "$stage" == inventory || "$stage" == pilot ]]; then
      python "$CODE_DIR/locate.py"
      python -c 'from common import work; from locate import match; match(*work())'
    else
      python -c 'from common import work,verify_inventory; verify_inventory(*work())'
    fi
    if [[ "$stage" == samples ]]; then
      python -c 'from prepare import verified; from common import work; verified(*work())'
    fi
    wall=${WALL_MINUTES:-30}
    [[ "$wall" =~ ^[1-9][0-9]{0,2}$ ]] || { echo 'Specify WALL_MINUTES between 1 and 999'; exit 2; }
    [[ "$ACCOUNT" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
    iris > "$base/logs/iris.txt"
    awk -v a="$ACCOUNT" 'NR<3 || $1==a || $1==a"_g"' "$base/logs/iris.txt"
    python "$CODE_DIR/balance.py" "$base/logs/iris.txt" "$ACCOUNT" "$wall"
    showquota > "$base/logs/quota.txt"
    grep -Ei 'pscratch|file system|home' "$base/logs/quota.txt" || true
    args=(-N 1 -C cpu -A "$ACCOUNT" -q regular -t "$wall" --ntasks=1 --cpus-per-task=16
          --licenses=cfs,scratch --job-name="geopc-$stage" --output="$base/logs/%j.out" --chdir="$CODE_DIR")
    sbatch --test-only "${args[@]}" "$CODE_DIR/cpu.sbatch" "$stage" "$base"
    job=$(sbatch --parsable "${args[@]}" "$CODE_DIR/cpu.sbatch" "$stage" "$base")
    job=${job%%;*}
    echo "$job $stage" | tee -a "$base/logs/jobs.txt"
    echo "Submitted $job. Log: $base/logs/$job.out"
    ;;
  *) echo 'Usage: bash run.sh [probe|inventory|prepare|samples|pilot|status]' >&2; exit 2 ;;
esac
