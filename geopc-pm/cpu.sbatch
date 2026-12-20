#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$CODE_DIR"
source "$CODE_DIR/env.sh"
[[ "$NERSC_HOST" == perlmutter && "$SLURM_JOB_ID" && "$(python locate.py path)" == "$2" ]] || exit 2
exec 9>"$2/checkpoints/stage.lock"
flock -n 9 || { echo 'A stage is already running for this configuration'; exit 1; }
case "$1" in
  inventory|prepare|samples|pilot) srun -n 1 -c 16 --cpu-bind=cores python -u "$CODE_DIR/$1.py" ;;
  *) exit 2 ;;
esac
