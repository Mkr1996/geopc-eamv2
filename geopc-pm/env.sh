# Prefer an active E3SM environment. Otherwise load NERSC's E3SM Unified setup.
envfile=${EAM_ENV:-/global/common/software/e3sm/anaconda_envs/load_latest_e3sm_unified_pm-cpu.sh}
geopc_check_dependencies() {
  python -c 'import sys,xarray,netCDF4,cftime,numpy,scipy; assert sys.version_info >= (3,10)'
}
if [[ -n "${EAM_ENV:-}" ]] || ! geopc_check_dependencies >/dev/null 2>&1; then
  if [[ -r "$envfile" ]]; then
    source "$envfile"
  fi
fi
geopc_check_dependencies || {
  echo 'Need Python 3.10+, xarray, netCDF4, cftime, numpy, scipy. Activate those or set EAM_ENV.' >&2
  exit 2
}
