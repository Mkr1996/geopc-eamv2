"""Configuration for the MemScale-E3SM in-memory runtime.

Every knob that influences a persistence decision lives here, so the full
config can be hashed and written into the provenance log (reproducibility).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

# E3SM EAM 2-D history variables (h1/h2 streams, regridded to lat-lon).
DEFAULT_VARS = ["PSL", "TREFHT", "TMQ", "U850", "V850", "PRECT"]

# Real E3SM EAM output adds the vertically integrated water-vapour fluxes, so the
# atmospheric-river detector can use true IVT = |(TUQ, TVQ)| instead of a proxy.
E3SM_EAM_VARS = DEFAULT_VARS + ["TUQ", "TVQ"]

# EAMxx (C++ atmosphere) names -> runtime names.  Verified against E3SM master
# (diagnostics: SeaLevelPressure, VapWaterPath, <field>_at_<p>hPa,
# precip_<type>_surf_mass_flux, <Zonal|Meridional>VapFlux; T_2m from the
# surface-coupling importer).  PRECT is converted kg m-2 s-1 -> m s-1 on read.
EAMXX_RENAME = {
    "SeaLevelPressure": "PSL",
    "T_2m": "TREFHT",
    "VapWaterPath": "TMQ",
    "U_at_850hPa": "U850",
    "V_at_850hPa": "V850",
    "precip_total_surf_mass_flux": "PRECT",
    "ZonalVapFlux": "TUQ",
    "MeridionalVapFlux": "TVQ",
}

# Semantic (science-aware) prior importance of each variable (Idea 3).
DEFAULT_VAR_WEIGHTS = {
    "PSL": 1.00,     # cyclone centres / pressure systems
    "U850": 0.90,    # low-level jets, vorticity
    "V850": 0.90,
    "TMQ": 0.85,     # atmospheric rivers (precipitable water)
    "PRECT": 0.80,   # extremes / floods
    "TREFHT": 0.75,  # heat waves
    "TUQ": 0.85,     # water-vapour transport (real E3SM output only)
    "TVQ": 0.85,
}


# Science-aware coupling: which variables an event of each kind must keep at
# full resolution (the others are left to the rate-distortion allocator).
DEFAULT_EVENT_VARS = {
    "cyclone": ["PSL", "U850", "V850", "PRECT", "TMQ", "TUQ", "TVQ"],
    "ar": ["TMQ", "U850", "V850", "PRECT", "TUQ", "TVQ"],
    "heatwave": ["TREFHT", "PSL"],
    "precip": ["PRECT"],
}


@dataclass
class TierSpec:
    name: str
    capacity_bytes: int
    read_gbps: float   # modelled bandwidth, GB/s
    write_gbps: float
    latency_us: float = 0.0
    path: Optional[str] = None  # if set, the tier is a real directory (SSD/PFS)


def default_tiers(scale: float = 1.0) -> List[TierSpec]:
    """Perlmutter-GPU-node-like hierarchy (per rank), scaled for prototypes.

    Bandwidths roughly follow A100 HBM2e, DDR4, node-local NVMe and Lustre.
    Capacities are deliberately small so tiering decisions are exercised by
    the synthetic workload; scale them up for real runs.
    """
    mib = 1024 * 1024
    return [
        TierSpec("HBM", int(8 * mib * scale), 1500.0, 1500.0, 1.0),
        TierSpec("DDR", int(24 * mib * scale), 200.0, 200.0, 5.0),
        TierSpec("SSD", int(256 * mib * scale), 6.0, 3.0, 80.0),
        TierSpec("PFS", 1 << 62, 1.0, 1.0, 2000.0),
    ]


@dataclass
class MemScaleConfig:
    variables: List[str] = field(default_factory=lambda: list(DEFAULT_VARS))
    var_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_VAR_WEIGHTS))
    adaptive_var_weights: bool = True   # learn variable importance online (Idea 8)
    var_weight_lr: float = 0.05

    tile: int = 16                      # tile edge (grid points); must be divisible by 4

    # importance score = w_var * ((1-g)*squash(a*spatial + b*temporal) + g*event)
    alpha_spatial: float = 0.5
    beta_temporal: float = 0.5
    gamma_event: float = 0.0            # >0 blends events in softly instead of forcing L0
    stat_ema: float = 0.95              # EMA for running normalisation statistics

    # reduction policy
    policy: str = "budget"              # "budget" (rate-distortion greedy) | "threshold" | "fixed"
    mode: str = "memscale"              # "memscale" | "blind" (same allocator, uniform scores, no events)
    fixed_level: int = 1                # level used by policy="fixed" (uniform coarsening baseline)
    budget_fraction: float = 0.25       # bytes kept / raw bytes (budget policy)
    thresholds: List[float] = field(default_factory=lambda: [0.8, 0.6, 0.45, 0.3])  # threshold policy
    force_event_full_res: bool = True   # nominate marked variable-tiles for the finest level
    event_vars: Dict[str, List[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_EVENT_VARS.items()})
    # ... for the variables that event kind depends on (None in a run = all vars)
    event_dilation: int = 0             # promote neighbouring tiles of an event (ablation: 1)
    codec: str = "hybrid"               # level ladder: "hybrid" (ZFP + mean/plane floors) | "zfp" | "blockmean"
    zfp_rates: List[float] = field(default_factory=lambda: [16.0, 8.0, 4.0, 2.0])  # ZFP bits/value per level
    zfp_raw_top: bool = False           # prepend a raw float32 level (event tiles then stored bit-exact)
    zlib_level: int = 1                 # blockmean only: lossless pass on payloads
    budget_carryover: bool = True       # unused / overspent budget rolls to later steps

    # deferred persistence window (Idea 4): steps held in memory before commit
    window: int = 4

    # event detectors (anomalies are w.r.t. the zonal mean)
    cyclone_psl_anom: float = -1000.0   # Pa
    cyclone_vort: float = 4.0e-5        # 1/s, hemisphere-signed
    ar_ivt_anom: float = 250.0          # kg m-1 s-1 (TMQ*|V850| proxy)
    ar_min_abs_lat: float = 15.0
    heat_anom: float = 4.0              # K
    heat_persist: int = 2               # consecutive steps
    keep_margin: float = 0.8            # guard band: keep tiles within 80% of a threshold (1.0 = off)
    extreme_precip_q: float = 0.999     # running quantile of PRECT (0 disables)

    # tiered memory
    tier_policy: str = "semantic"       # "semantic" | "lru"
    tier_scale: float = 1.0

    output_dir: str = "out/memscale"
    seed: int = 0
    # Share of the nominal bytes above the cheapest encoding for all tiles
    # available for guaranteed L0 upgrades. None reproduces the uncapped policy.
    event_budget_share: Optional[float] = None

    def __post_init__(self):
        if self.event_budget_share is not None and not 0 <= self.event_budget_share <= 1:
            raise ValueError("event_budget_share must be between 0 and 1, or None")

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]
