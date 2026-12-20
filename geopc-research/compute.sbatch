#!/usr/bin/env bash
set -eo pipefail
umask 077
[[ "${NERSC_HOST:-}" == perlmutter && -n "${SLURM_JOB_ID:-}" && -n "${GEO_OUT:-}" ]] || exit 2
cd "$CODE_DIR"
source "$CODE_DIR/env.sh"
exec 9>"$GEO_OUT/compute.lock"
flock -n 9 || { echo "Another computation owns this GeoPC directory"; exit 2; }
launch=(srun -N "$GEO_NODES" -n "$GEO_NODES" --ntasks-per-node=1 -c 16 --cpu-bind=cores --kill-on-bad-exit=1)
case "$GEO_ACTION" in
  pilot|validate|world)
    opts=()
    if [[ "$GEO_ACTION" == world ]]; then opts+=(--world); fi
    if [[ "$GEO_ACTION" == validate ]]; then opts+=(--validation-only); fi
    "${launch[@]}" "$PY" -u experiment.py "$GEO_BASE" "$GEO_OUT" "${opts[@]}"
    ;;
  gpu)
    "${launch[@]}" --gpus-per-task=1 "$PY" -u systems.py gpu "$GEO_OUT" ;;
  bench)
    export PYTHONPATH="${MEMSCALE_ROOT:-$HOME/memscale-e3sm}:${PYTHONPATH:-}"
    "${launch[@]}" "$PY" -u systems.py "$GEO_MODE" "$GEO_OUT" ;;
  *) exit 2 ;;
esac
# Keep a compact diagnostic copy and frozen weights outside scratch.
for report in "$GEO_OUT"/*-"$SLURM_JOB_ID".zip; do
  [[ -s "$report" ]] || continue
  if [[ "$GEO_ACTION" =~ ^(pilot|world)$ ]]; then "$PY" review.py "$report"; fi
  if mkdir -p "$HOME/geopc-results" && cp -p "$report" "$HOME/geopc-results/"; then
    echo "Report copied to $HOME/geopc-results/$(basename "$report")"
  else
    echo "Could not copy report to home. Retrieve $report from scratch."
  fi
done
if [[ "$GEO_ACTION" =~ ^(pilot|world)$ && -s "$GEO_OUT/frozen.json" ]]; then
  backup="$HOME/geopc-results/models-$GEO_ACTION-$SLURM_JOB_ID.tar.gz"
  if tar -C "$GEO_OUT" -czf "$backup.tmp" models frozen.json protocol.json checks history metrics/validation.csv mask_index.json development_index.json; then
    mv "$backup.tmp" "$backup" && echo "Frozen model archive $backup"
  else
    echo "Model backup failed. Keep $GEO_OUT and check home quota."
  fi
fi

