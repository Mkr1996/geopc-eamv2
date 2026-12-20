#!/usr/bin/env bash
set -eo pipefail
umask 077
[[ "$NERSC_HOST" == perlmutter && -n "$SLURM_JOB_ID" && -n "$PSCRATCH" && $# -eq 8 ]] || exit 2
# Slurm's script lives in a spool directory. The submission uses --chdir.
nextdir="$PWD"
task="$1"; par="$2"; parent="$3"; input="$4"; dest="$5"; count="$6"; ver="$7"
export MEMSCALE_ROOT="$8"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
echo "Task $task in $SLURM_JOB_ID follows $par in $parent"
bash "$nextdir/run.sh" before "$task" "$par" "$parent" "$ver"
mkdir -p "$dest"
case "$task" in
  prep10)
    (
      export ACCOUNT=m5289 PERIOD=10y START_YEAR=12 MOISTURE=QT REGION=8 TARGETS_PER_TIME=4
      export CODE_DIR="$HOME/geopc-pm"
      unset MEMBER_REGEX EAM_ROOT P0_PA REFRESH FINAL_TEST
      export EAM_MANIFEST="$PSCRATCH/geopc-e3sm/1y-QT-12-3351bf21/raw_index/archive_contents"
      test -s "$EAM_MANIFEST"
      cd "$CODE_DIR"
      source "$CODE_DIR/env.sh"
      [[ "$(python locate.py path)" == "$input" && "$input" == "$dest" ]] || {
        echo 'Inconsistent 10y staging path'; exit 2; }
      exec 9>"$input/checkpoints/stage.lock"
      flock -n 9 || { echo 'This inventory is already active'; exit 2; }
      python locate.py
      srun -n 1 -c 16 --cpu-bind=cores python -u "$CODE_DIR/pilot.py"
    ) ;;
  pilot5|pilot10|world5|world10|gpu)
    export CODE_DIR="$HOME/geopc-research" GEO_BASE="$input" GEO_OUT="$dest" GEO_NODES=1
    case "$task" in
      gpu) export GEO_ACTION=gpu GEOPC_PERIOD=1y ;;
      pilot*) export GEO_ACTION=pilot GEOPC_PERIOD="${task#pilot}y" ;;
      world*) export GEO_ACTION=world GEOPC_PERIOD="${task#world}y" ;;
    esac
    bash "$CODE_DIR/compute.sbatch" ;;
  mpi[1248]|ext[1248])
    (
      export CODE_DIR="$HOME/geopc-research"
      world="$PSCRATCH/geopc-research/0012-QT/world"
      exec 9>"$world/compute.lock"
      flock -n 9 || { echo 'World directory is busy'; exit 2; }
      source "$CODE_DIR/env.sh"
      export PYTHONPATH="$CODE_DIR:$nextdir:${PYTHONPATH:-}"
      "$PY" -c "import importlib.util as i; assert i.find_spec('mpi4py')"
      backend=mpi
      if [[ "$task" == ext* ]]; then backend=external; fi
      srun -N "$count" -n "$count" --ntasks-per-node=1 -c 16 --cpu-bind=cores \
        --kill-on-bad-exit=1 "$PY" -u "$nextdir/benchmark.py" "$world" "$dest" "$MEMSCALE_ROOT" "$backend"
    ) ;;
  *) echo 'Unknown action'; exit 2 ;;
esac
bash "$nextdir/run.sh" after "$task" "$par" "$parent" "$ver"

