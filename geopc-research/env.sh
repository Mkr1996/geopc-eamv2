# Sourced from run.sh and the batch job. No user startup files are changed.
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ -n "${GEOPC_PYTHON:-}" ]]; then
  [[ -x "$GEOPC_PYTHON" ]] || { echo "GEOPC_PYTHON must point to Python"; exit 2; }
  PY="$GEOPC_PYTHON"
else
  if type module >/dev/null 2>&1; then
    module load "${GEOPC_MODULE:-pytorch}" || { echo "Try module avail pytorch or set GEOPC_PYTHON"; exit 2; }
  fi
  PY=$(command -v python)
fi
"$PY" - <<'PY'
import sys,importlib.util
assert sys.version_info >= (3,10), 'Python 3.10 or newer required'
for dep in ('torch','numpy','scipy'):
    if not importlib.util.find_spec(dep):
        raise ImportError('Missing '+dep+'. Use module avail pytorch, or set GEOPC_PYTHON.')
print('Selected Python',sys.executable)
PY

