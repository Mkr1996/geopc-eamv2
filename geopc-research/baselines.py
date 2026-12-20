"""Training-only anomaly baselines. OI solves spatial and channel eigensystems."""

from __future__ import annotations

import numpy as np

from circuit import Prediction

STAT = ("seasonal_climatology", "idw", "oi_independent", "oi_joint")


def idw(x, mask, g):
    w = np.where(mask, 1.0 / np.maximum(g[..., 0], 1.0e-5).astype(float) ** 2, 0.0)
    w = w / np.maximum(w.sum(1, keepdims=True), 1.0e-30)
    return (np.where(mask[..., None], x, 0.0) * w[..., None]).sum(1)


def fit(data, scale):
    y = data["y"].astype("f8") / scale
    x = data["x"].astype("f8") / scale
    g = data["g"]
    mask = data["mask"]
    cov = y.T @ y / len(y)
    # Shrink to an SPD estimate even in small pilots.
    cov = (
        0.93 * cov
        + 0.07 * np.diag(np.maximum(np.diag(cov), 0.01))
        + np.eye(33) * 1.0e-5
    )
    kg = g[:, :, 0][mask]
    anchor = x[mask]
    target = y[np.nonzero(mask)[0]]
    # Fit one spatial e-folding distance using paired training anomalies.
    lengths = np.array([150.0, 300.0, 500.0, 800.0, 1200.0, 1800.0, 2500.0, 4000.0])
    nugget = 0.05
    if len(kg):
        aa = np.mean(anchor**2, axis=1)
        ay = np.mean(anchor * target, axis=1)
        rho = np.exp(-kg[:, None] / lengths) / (1 + nugget)
        length = lengths[
            np.argmin(np.mean(aa[:, None] * rho**2 - 2 * rho * ay[:, None], axis=0))
        ]
    else:
        length = 800.0
    dist = np.where(mask, g[..., 0], np.inf).min(1)
    e = (y - idw(x, mask, g)) ** 2
    idx = np.searchsorted([800.0, 1500.0, 2500.0, 3000.0], dist)
    scales = np.stack(
        [
            (e[idx == i].sum(0) + 20 * e.mean(0)) / (np.sum(idx == i) + 20)
            for i in range(5)
        ]
    )
    return dict(
        cov=cov,
        length=np.array(length),
        nugget=np.array(nugget),
        idw_var=np.maximum(scales, 0.0025),
        scale=np.asarray(scale),
    )


def gaussian(y, m, var, basis=None):
    residual = y - m
    if basis is not None:
        residual = residual @ basis
    ll = -0.5 * (residual**2 / var + np.log(2 * np.pi * var)).sum(1)
    if basis is not None:
        var = var @ (basis**2).T
    return Prediction(np.ones_like(m[..., None]), m[..., None], var[..., None], ll)


def predict(which, a, stat):
    scale = stat["scale"]
    y = a["y"] / scale
    x = a["x"] / scale
    mask = a["mask"]
    geom = a["g"].astype("f8")
    if which == "seasonal_climatology":
        return gaussian(
            y, np.zeros_like(y), np.broadcast_to(np.diag(stat["cov"]), y.shape)
        )
    if which == "idw":
        dist = np.where(mask, geom[..., 0], np.inf).min(1)
        idx = np.searchsorted([800.0, 1500.0, 2500.0, 3000.0], dist)
        return gaussian(y, idw(x, mask, geom), stat["idw_var"][idx])
    if which not in ("oi_joint", "oi_independent"):
        raise ValueError(which)
    B = stat["cov"]
    lam, U = np.linalg.eigh(B if which == "oi_joint" else np.diag(np.diag(B)))
    length = float(stat["length"])
    # Independent isotropic measurement noise in common standardized units.
    noise = float(stat["nugget"])
    loc = geom[:, :, 1:4]
    chord = np.linalg.norm(loc[:, :, None, :] - loc[:, None, :, :], axis=-1)
    distances = 2 * 6371.0088 * np.arcsin(np.clip(chord / 2, 0, 1))
    spatial = np.exp(-distances / length) * mask[:, :, None] * mask[:, None, :]
    corr = np.exp(-geom[..., 0] / length) * mask
    eig, V = np.linalg.eigh(spatial)
    proj = np.einsum("bij,bi->bj", V, corr)
    obs = np.einsum("bij,bid->bjd", V, np.where(mask[..., None], x, 0.0) @ U)
    gain = proj[:, :, None] * lam / (np.maximum(eig, 0.0)[:, :, None] * lam + noise)
    mu = (gain * obs).sum(1) @ U.T
    var = lam * (1.0 - (gain * proj[:, :, None]).sum(1))
    if np.min(var) < -1.0e-5:
        raise ValueError("Non-positive OI conditional covariance")
    return gaussian(y, mu, np.maximum(var, 1e-8), U)
