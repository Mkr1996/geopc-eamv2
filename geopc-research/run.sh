#!/usr/bin/env bash
# Submit only explicitly selected GeoPC jobs. Status never submits or cancels.
set -eo pipefail
umask 077
[[ "${NERSC_HOST:-}" == perlmutter && -n "${PSCRATCH:-}" ]] || {
  echo 'Use a Perlmutter login node with PSCRATCH set.' >&2; exit 2; }
cd "$(dirname "$0")"
export CODE_DIR="$PWD"
export GEO_BASE="$PSCRATCH/geopc-e3sm/1y-QT-12-3351bf21"
root="$PSCRATCH/geopc-research/0012-QT"
export GEOPC_PERIOD=${GEOPC_PERIOD:-1y}
case "$GEOPC_PERIOD" in
  1y) ;;
  5y|10y|20y)
    root="$root-$GEOPC_PERIOD"
    export GEO_BASE=$(python3 - "$GEO_BASE" "$GEOPC_PERIOD" <<'PYTHON'
import json,sys,hashlib,pathlib
b=pathlib.Path(sys.argv[1])
c=json.loads((b/'pilot_status.json').read_text())['config']
c['period']=sys.argv[2]
token=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:8]
print(b.parent/(c['period']+'-QT-12-'+token))
PYTHON
)
    [[ -n "$GEO_BASE" ]] || exit 2 ;;
  *) exit 2 ;;
esac
action=${1:-pilot}
case "$action" in
  status)
    [[ -s "$root/jobs.txt" ]] || { echo 'No research jobs submitted in this directory.'; exit 0; }
    read -r job stage scope < <(tail -1 "$root/jobs.txt")
    echo "Job $job $stage $scope"
    sacct -X -j "$job" --format=JobID,State,Elapsed,Timelimit,ExitCode || true
    squeue -h -j "$job" -o '%i %T %M %R' 2>/dev/null || true
    [[ ! -e "$root/logs/$job.out" ]] || tail -18 "$root/logs/$job.out"
    [[ ! -e "$root/$scope/status.json" ]] || cat "$root/$scope/status.json"
    echo
    ls -lh "$root/$scope"/*-"$job".zip "$HOME/geopc-results"/*-"$job".zip 2>/dev/null || true
    exit 0 ;;
  pilot|validate|world|gpu|bench) ;;
  *) echo 'Usage: bash run.sh [pilot|validate|world|gpu|bench N direct|bench N memscale|status]'; exit 2 ;;
esac
scope=r08
nodes=1
mode=direct
minutes=180
if [[ "$GEOPC_PERIOD" != 1y ]]; then minutes=600; fi
kind=cpu
account=${ACCOUNT:-m5289}
gpu=()
case "$action" in
  world)
    [[ -s "$root/r08/frozen.json" ]] && grep -q '"stage": "COMPLETE"' "$root/r08/status.json" ||
      { echo 'Finish the region 8 pilot before expanding.'; exit 2; }
    scope=world
    minutes=600 ;;
  gpu)
    minutes=30
    kind=gpu
    account=${GPU_ACCOUNT:-m5289_g}
    gpu=(--gpus-per-node=1) ;;
  bench)
    nodes=${2:-1}
    mode=${3:-direct}
    [[ "$nodes" =~ ^(1|2|4|8)$ && "$mode" =~ ^(direct|memscale)$ ]] || exit 2
    scope=world
    minutes=60
    if [[ "$mode" == memscale && -z "${MEMSCALE_FACTORY:-}" ]]; then
      echo 'Set MEMSCALE_FACTORY=your_module:create_client for the real KV runtime before requesting MemScale.'; exit 2
    fi ;;
esac
export GEO_OUT="$root/$scope"
export GEO_ACTION="$action" GEO_NODES="$nodes" GEO_MODE="$mode"
if [[ "$action" == gpu || "$action" == bench ]]; then
  [[ -s "$GEO_OUT/frozen.json" ]] && grep -q '"stage": "COMPLETE"' "$GEO_OUT/status.json" ||
    { echo "First complete the $scope CPU experiment."; exit 2; }
elif [[ -s "$GEO_OUT/status.json" ]] && grep -q '"stage": "COMPLETE"' "$GEO_OUT/status.json"; then
  if compgen -G "$GEO_OUT/geopc-*.zip" > /dev/null && [[ -s "$GEO_OUT/metrics/overall.csv" ]]; then
    echo "This experiment is complete. Check $GEO_OUT/metrics/overall.csv"
    exit 0
  fi
fi
[[ -s "$GEO_BASE/pilot_status.json" && -s "$PSCRATCH/geopc-e3sm/1y-QT-12-3351bf21/smoke_30d/preprocessed/provenance.json" ]] ||
  { echo "Check the 30-day preparation and selected inventory at $GEO_BASE"; exit 2; }
mkdir -p "$root/logs" "$GEO_OUT"
wall=${WALL_MINUTES:-$minutes}
[[ "$wall" =~ ^[1-9][0-9]{0,2}$ && "$account" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
exec 8>"$root/submit.lock"
flock -n 8 || { echo 'Another GeoPC submission is in progress.'; exit 2; }
if [[ -s "$root/jobs.txt" ]]; then
  prev=$(tail -1 "$root/jobs.txt" | awk '{print $1}')
  active=$(squeue -h -u "$USER" -o %i)
  if grep -Fxq "$prev" <<<"$active"; then echo "GeoPC job $prev is still active. Use bash run.sh status."; exit 2; fi
fi
source "$CODE_DIR/env.sh"
if [[ "$action" == bench ]]; then
  "$PY" -c "import importlib.util as i; assert i.find_spec('mpi4py'), 'Select a NERSC-compatible mpi4py environment'"
fi
"$PY" - "$GEO_BASE" <<'PY'
import json,sys,pathlib,os
base=pathlib.Path(sys.argv[1])
m=json.loads((base/'pilot_status.json').read_text())
period=os.environ['GEOPC_PERIOD']
assert m['status']=='COMPLETE' and m['config']['moisture']=='QT' and m['config'].get('period','1y')==period
if period=='1y': assert str(m['job'])=='63282295'
for tag,p in ([(period,base),('30d',base/'smoke_30d')] if period=='1y' else [(period,base)]):
    a=json.loads((p/'preprocessed/provenance.json').read_text())
    b=json.loads((base/m['phases'][tag]['masks']).read_text())
    assert a['status']==b['status']=='COMPLETE'
    for name in ['regional_blocks/layout.npz','inventory/records.csv','config/preprocessing.json']+[v['path'] for v in a['blocks']+b['blocks']]:
        if not (p/name).is_file(): raise FileNotFoundError(str(p/name))
    print(tag,len(a['blocks']),'source blocks and',len(b['blocks']),'development mask blocks located')
PY
iris > "$root/logs/iris.txt"
awk -v a="$account" 'NR<3 || $1==a' "$root/logs/iris.txt"
"$PY" "$CODE_DIR/balance.py" "$root/logs/iris.txt" "$account" "$((wall*nodes))"
showquota > "$root/logs/quota.txt"
grep -Ei 'pscratch|file system|home' "$root/logs/quota.txt" || true
args=(-N "$nodes" -C "$kind" -A "$account" -q regular -t "$wall" --ntasks-per-node=1 --cpus-per-task=16
      --licenses=cfs,scratch --job-name="geopc-$action" --output="$root/logs/%j.out" --chdir="$CODE_DIR" "${gpu[@]}")
echo "Output $GEO_OUT, requested $nodes $kind node(s) for up to $wall minutes"
sbatch --test-only "${args[@]}" "$CODE_DIR/compute.sbatch"
job=$(sbatch --parsable "${args[@]}" "$CODE_DIR/compute.sbatch")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Check squeue before retrying. Unexpected sbatch output $job"; exit 2; }
echo "$job $action $scope" | tee -a "$root/jobs.txt"
echo "Submitted $job. Log $root/logs/$job.out"
echo 'Check progress with bash "$HOME/geopc-research/run.sh" status'

