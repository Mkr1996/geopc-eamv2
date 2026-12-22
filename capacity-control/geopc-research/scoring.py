"""Proper marginal and joint scores and explicitly unit-aware summaries."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri

from circuit import Prediction
from utils import FRACTIONS, GEOMETRIES, ORDER, merge, require, select

PROBS = np.array([0.025, 0.05, 0.95, 0.975])
METRICS = (
    "rmse",
    "mae",
    "ve",
    "joint_nll_per_dim_z",
    "marginal_nll_z",
    "crps_z",
    "coverage90",
    "width90_z",
    "coverage95",
    "width95_z",
)
DIMMETRICS = (
    "rmse",
    "mae",
    "ve",
    "marginal_nll_z",
    "crps_z",
    "coverage90",
    "width90_z",
    "coverage95",
    "width95_z",
)
STRATA = ("0-800", "800-1500", "1500-2500", "2500-3000", "no_anchor")
SEASONS = ("DJF", "MAM", "JJA", "SON")


def A(d, s):
    r = d / s
    return s * np.sqrt(2 / np.pi) * np.exp(-0.5 * r * r) + d * (2 * ndtr(r) - 1)


def crps(w, m, s, y):
    first = (w * A(m - y[..., None], s)).sum(2)
    if w.shape[2] == 1:
        return first - s[..., 0] / np.sqrt(np.pi)
    i, j = np.triu_indices(m.shape[-1])
    cross = A(m[..., i] - m[..., j], np.hypot(s[..., i], s[..., j]))
    return first - (cross * w[..., i] * w[..., j] * np.where(i == j, 0.5, 1.0)).sum(2)


def intervals(w, m, s):
    if w.shape[2] == 1:
        return m + s * ndtri(PROBS)
    # A mixture quantile is bracketed by the corresponding component quantiles.
    vals = []
    for q in PROBS:
        bounds = m + s * ndtri(q)
        lo = np.where(w > 0, bounds, np.inf).min(-1)
        hi = np.where(w > 0, bounds, -np.inf).max(-1)
        for _ in range(27):
            mid = (hi + lo) / 2
            less = (w * ndtr((mid[..., None] - m) / s)).sum(-1) < q
            lo = np.where(less, mid, lo)
            hi = np.where(less, hi, mid)
        vals.append((hi + lo) / 2)
    return np.stack(vals, -1)


def physical(z, mu, sd):
    v = z * sd + mu
    v[:, 24:32] = np.exp(v[:, 24:32]) - 1e-6
    return v


def evaluate(p, a, scale, mu, sd):
    """All likelihoods, CRPS and widths use preparation-standardized state z."""
    w, m, v, joint = [np.asarray(t, dtype=np.float64) for t in p]
    require(
        all(np.isfinite(t).all() for t in (w, m, v, joint))
        and np.all(v > 0)
        and np.all(w >= 0),
        "Nonfinite or invalid predictive law",
    )
    require(np.allclose(w.sum(-1), 1.0, atol=2e-5), "Mixture weights invalid")
    w = w / w.sum(-1, keepdims=True)
    c = a["center"].astype(float)
    y = a["y"] + c
    m = m * scale[None, :, None] + c[..., None]
    s = np.sqrt(v) * scale[None, :, None]
    # Drop inactive experts before pairwise operations.
    active = w.max(axis=(0, 1)) > 0
    w, m, s = (x[..., active] for x in (w, m, s))
    point = np.sum(w * m, 2)
    var = np.sum(w * (s * s + (m - point[..., None]) ** 2), 2)
    logw = np.full_like(w, -np.inf)
    np.log(w, out=logw, where=w > 0)
    marginal = -logsumexp(
        logw - np.log(s) - 0.5 * (((m - y[..., None]) / s) ** 2 + np.log(2 * np.pi)),
        axis=-1,
    )
    point_phys = physical(point, mu, sd)
    # For moisture use the mean of the shifted lognormal mixture, including
    # within-leaf variance. Do not simply exponentiate the mean of log(QT+eps).
    ix = np.s_[:, 24:32, :]
    logqt = (
        logw[ix]
        + m[ix] * sd[None, 24:32, None]
        + mu[None, 24:32, None]
        + 0.5 * (s[ix] * sd[None, 24:32, None]) ** 2
    )
    point_phys[:, 24:32] = np.exp(logsumexp(logqt, axis=2)) - 1.0e-6
    out = dict(
        truth_z=y,
        climate_z=c,
        mean_z=point,
        var_z=var,
        mean_physical=point_phys,
        bounds_z=intervals(w, m, s),
        crps_z=crps(w, m, s, y),
        marginal_nll_z=marginal,
        joint_nll_per_dim_z=(-joint + np.log(scale).sum()) / len(scale),
    )
    require(
        all(np.isfinite(v).all() for v in out.values()),
        "Invalid score or physical conversion",
    )
    require(np.min(out["crps_z"]) >= -1e-6, "Negative CRPS")
    return out


def score(p, a, scale, mu, sd, workers=1):
    chunk = 16 if p.weight.shape[-1] > 32 else 32

    def part(i):
        sl = slice(i, i + chunk)
        return evaluate(Prediction(*(t[sl] for t in p)), select(a, sl), scale, mu, sd)

    ids = range(0, len(a["y"]), chunk)
    if workers > 1 and p.weight.shape[-1] > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            scores = merge(list(pool.map(part, ids)))
    else:
        scores = merge([part(i) for i in ids])
    return {
        k: a[k]
        for k in (
            "record",
            "col",
            "region",
            "anchor",
            "g",
            "mask",
            "kind",
            "density",
            "month",
            "seed",
        )
    } | scores


def observations(a, mu, sd):
    y = a["truth_z"]
    q = a["bounds_z"]
    physical_y = physical(y, mu, sd)
    return dict(
        err=a["mean_z"] - y,
        ref=a["climate_z"] - y,
        physical_err=a["mean_physical"] - physical_y,
        physical_ref=physical(a["climate_z"], mu, sd) - physical_y,
        joint_nll_per_dim_z=a["joint_nll_per_dim_z"],
        marginal_nll_z=a["marginal_nll_z"],
        crps_z=a["crps_z"],
        coverage90=(q[:, :, 1] <= y) & (y <= q[:, :, 2]),
        coverage95=(q[:, :, 0] <= y) & (y <= q[:, :, 3]),
        width90_z=q[:, :, 2] - q[:, :, 1],
        width95_z=q[:, :, 3] - q[:, :, 0],
    )


def point_score(e, ref):
    mse = (e * e).mean(0)
    base = (ref * ref).mean(0)
    ve = 1.0 - np.divide(mse, base, out=np.full_like(mse, np.nan), where=base > 1e-20)
    return np.sqrt(mse), np.abs(e).mean(0), ve


def summarize(a, method, split, seed, mu, sd):
    # One row per nonempty stratum. Missing strata are never imputed with zero.
    groups = []
    levels = []
    o = observations(a, mu, sd)
    dist = np.where(a["mask"], a["g"][:, :, 0], np.inf).min(1)
    distance = np.searchsorted([800.0, 1500.0, 2500.0, 3000.0], dist)
    nobs = a["mask"].sum(1)
    seasons = (a["month"] % 12) // 3
    strata = [
        ("distance_km", distance, STRATA),
        ("slots", nobs, range(5)),
        ("region", a["region"], range(12)),
        ("season", seasons, SEASONS),
        ("month", a["month"] - 1, range(1, 13)),
    ]

    def stats(ix, base, category, level, channels=False):
        n = len(ix)
        if n == 0:
            return
        info = base | dict(stratum=category, level=str(level), n=n)
        vals = point_score(o["err"][ix].ravel(), o["ref"][ix].ravel())
        avg = {name: np.mean(o[name][ix], axis=0) for name in METRICS[3:]}
        groups.append(
            info
            | dict(zip(METRICS[:3], vals))
            | {name: v.mean() for name, v in avg.items()}
        )
        if channels:
            physical_scores = point_score(o["physical_err"][ix], o["physical_ref"][ix])
            for j, v in enumerate(ORDER):
                unit = ("K", "m/s", "m/s", "kg/kg", "Pa")[j // 8]
                levels.append(
                    base
                    | dict(channel=v, point_unit=unit, n=n)
                    | {k: s[j] for k, s in zip(DIMMETRICS[:3], physical_scores)}
                    | {k: avg[k][j] for k in DIMMETRICS[3:]}
                )

    for i, j in [(-1, -1)] + [(i, j) for i in range(3) for j in range(3)]:
        use = (
            np.ones(len(nobs), bool)
            if i < 0
            else ((a["kind"] == i) & (a["density"] == j))
        )
        base = dict(
            split=split,
            method=method,
            seed=int(seed),
            geometry="all" if i < 0 else GEOMETRIES[i],
            fraction="all" if j < 0 else str(FRACTIONS[j]),
        )
        idx = np.flatnonzero(use)
        stats(idx, base, "all", "all", True)
        for k, by, labels in strata:
            for z in np.unique(by[idx]):
                stats(idx[by[idx] == z], base, k, labels[z])
    return groups, levels


def average(rows, by_channel=False, paired=False):
    """Equal weight per mask seed. SD is the sample SD, not a time-series CI."""
    keys = DIMMETRICS if by_channel else METRICS
    grouped = defaultdict(dict)
    exclude = set(keys) | {"seed", "n", "split", "method"}
    for r in rows:
        if r["split"] != "test":
            continue
        g = tuple((k, v) for k, v in r.items() if k not in exclude)
        grouped[g].setdefault(r["method"], {})[int(r["seed"])] = [int(r["n"])] + [
            float(r[k]) for k in keys
        ]
    out = []
    contrasts = [
        ("geopc", "pc_value"),
        ("geopc", "pc_value_matched"),
        ("pc_value_matched", "pc_value"),
        ("geopc_geoleaf", "geopc"),
        ("geopc_geoleaf", "oi_joint"),
        ("regional_nearest", "geopc_geoleaf"),
        ("regional_mixture", "regional_nearest"),
    ]
    for g, methods in grouped.items():
        pairs = contrasts if paired else [(k, None) for k in methods]
        for a, b in pairs:
            if a not in methods or (b and b not in methods):
                continue
            seeds = sorted(methods[a])
            data = np.array([methods[a][s] for s in seeds], float)
            if b:
                ref = np.array([methods[b][s] for s in seeds])
                require(
                    np.array_equal(data[:, 0], ref[:, 0]),
                    "Unequal support for paired comparisons",
                )
                data[:, 1:] -= ref[:, 1:]
            row = dict(
                method=a if b is None else a + " minus " + b,
                **dict(g),
                seeds=len(seeds),
                n_total=int(data[:, 0].sum()),
            )
            for k, v in zip(keys, data[:, 1:].T):
                row[k + "_mean"] = v.mean()
                row[k + "_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
            out.append(row)
    return out
