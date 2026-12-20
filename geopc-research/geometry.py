"""Mask algorithms reused from the completed preparation, including its seed convention."""

import numpy as np
from scipy.spatial import cKDTree

from utils import FRACTIONS, GEOMETRIES, RADIUS, K, require

EARTH = 6371.0088


def xyz(lat, lon):
    a, b = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack((np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)))


def sphere(n, rng):
    z = rng.uniform(-1, 1, n)
    a = rng.uniform(-np.pi, np.pi, n)
    r = np.sqrt(1 - z * z)
    return np.column_stack((r * np.cos(a), r * np.sin(a), z))


def anchors(points, valid, pattern, count, rng, tree=None):
    ids = np.flatnonzero(valid)
    require(
        len(ids) > count > 0, "Not enough valid columns for requested observation count"
    )
    if pattern == "random":
        return np.sort(rng.choice(ids, size=count, replace=False))
    if tree is None:
        tree = cKDTree(points[ids])
    if pattern == "distributed":
        # Equal-area Fibonacci points, rotated independently, snapped to valid columns.
        k = np.arange(count)
        z = 1 - 2 * (k + 0.5) / count
        phi = np.pi * (3 - np.sqrt(5)) * k
        u = np.sqrt(1 - z * z)
        p = np.column_stack((u * np.cos(phi), u * np.sin(phi), z))
        rot, res = np.linalg.qr(rng.standard_normal((3, 3)))
        rot *= np.sign(np.diag(res))
        query = p @ rot
        near = tree.query(query, k=1)[1]
    elif pattern == "clustered":
        centers = sphere(min(count, 3), rng)
        # Grow three caps concurrently to keep clusters comparably populated.
        near = tree.query(centers, k=count)[1].reshape(len(centers), -1).T.ravel()
    else:
        raise ValueError("Unknown geometry")
    pos = np.unique(near, return_index=True)[1]
    pick = near[np.sort(pos)[:count]]
    if len(pick) < count:
        # Duplicates can occur after snapping, especially on a masked grid.
        extra = rng.choice(
            np.setdiff1d(np.arange(len(ids)), pick),
            size=count - len(pick),
            replace=False,
        )
        pick = np.r_[pick, extra]
    return np.sort(ids[pick])


def nearest(points, lon, targets, observed, radius=RADIUS):
    # Chord ranking is identical to great-circle ranking on the unit sphere.
    ok = np.asarray(observed, dtype=int)
    require(len(np.unique(ok)) == len(ok), "Duplicate observations")
    src = points[targets]
    ids = np.full((len(targets), K), -1, dtype="i4")
    features = np.zeros((len(targets), K, 4), dtype="f4")
    if not len(ok):
        return ids, features
    _, ind = cKDTree(points[ok]).query(src, k=list(range(1, min(len(ok), K + 1) + 1)))
    candidates = ok[ind]
    diff = points[candidates] - src[:, None]
    dist = 2 * EARTH * np.arcsin(np.clip(np.linalg.norm(diff, axis=2) / 2, 0, 1))
    keep = (candidates != targets[:, None]) & (dist <= radius)
    ranks = keep.cumsum(axis=1) - 1
    ii, jj = np.where(keep & (ranks < K))
    kk = ranks[ii, jj]
    ids[ii, kk] = candidates[ii, jj]
    phi = np.deg2rad(lon[targets])
    east = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros(len(phi))))
    north = np.cross(src, east)
    neighbor = points[ids[ii, kk]]
    features[ii, kk, 0] = dist[ii, jj]
    features[ii, kk, 1] = np.sum(neighbor * east[ii], axis=-1)
    features[ii, kk, 2] = np.sum(neighbor * north[ii], axis=-1)
    features[ii, kk, 3] = np.sum(neighbor * src[ii], axis=-1)
    return ids, features


def frame(points, lon, valid, pool, kind, frac, seed, record, n_targets, tree):
    rng = np.random.default_rng(np.random.SeedSequence([seed, record, kind, frac, 127]))
    count = int(np.floor(FRACTIONS[frac] * len(points) + 0.5))
    obs = anchors(points, valid, GEOMETRIES[kind], count, rng, tree)
    valid_targets = pool[valid[pool] & ~np.isin(pool, obs)]
    targets = np.full(n_targets, -1, dtype="i4")
    k = min(len(valid_targets), n_targets)
    if k:
        targets[:k] = rng.choice(valid_targets, k, replace=False)
    ids, features = nearest(points, lon, targets[:k], obs)
    slots = np.full((n_targets, K), -1, dtype="i4")
    geom = np.zeros((n_targets, K, 4), dtype="f4")
    slots[:k], geom[:k] = ids, features
    return obs, targets, slots, geom
