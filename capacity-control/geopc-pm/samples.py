"""Common sparse evidence in original grid column IDs. No model-specific mask generation."""

from __future__ import annotations
import os
import numpy as np
from scipy.spatial import cKDTree
from common import (
    K,
    RADIUS,
    FRACTIONS,
    GEOMETRIES,
    HERE,
    read,
    save,
    require,
    work,
    atomic,
    digest,
    key,
)
from prepare import verified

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


def run(base, c, region=8, per_time=4, holdout=False):
    doc, prep = verified(base, c)
    require(
        -1 <= region <= 11 and per_time >= 1,
        "REGION 0-11 or -1 for global, TARGETS_PER_TIME >= 1",
    )
    require(min(doc["counts"].values()) > 0, "Some densities round to zero")
    with np.load(base / "regional_blocks/layout.npz") as a:
        lat, lon, reg, inv = (
            a["latitude"],
            a["longitude"],
            a["region"],
            a["inverse_order"],
        )
    points = xyz(lat, lon)
    global_tree = cKDTree(points)
    pool = np.flatnonzero(reg == region) if region >= 0 else np.arange(len(lat))
    require(len(pool) > 0, "No target cells in region")
    conf = dict(
        source=prep["source_id"],
        program=digest(HERE / "samples.py"),
        region=region,
        targets_per_time=per_time,
        splits=["test"] if holdout else ["train", "validation"],
        geometry=list(GEOMETRIES),
        fractions=FRACTIONS,
        counts=doc["counts"],
        K=K,
        radius_km=RADIUS,
        earth_radius_km=EARTH,
        feature_order=[
            "distance_km",
            "east_projection",
            "north_projection",
            "cos_angle",
        ],
        id_convention="Original row-major grid. Negative target or anchor = absent, never index with it.",
        seed_by_split={
            "train": [10],
            "validation": [11],
            "test": [100, 101, 102, 103, 104],
        },
    )
    folder = base / "samples" / key(conf)[:14]
    file = folder / "manifest.json"
    existing = {b["id"]: b for b in read(file)["blocks"]} if file.exists() else {}
    manifest = dict(config=conf, blocks=[], status="INCOMPLETE")
    save(file, manifest)
    for block in prep["blocks"]:
        split = block["split"]
        if split not in conf["splits"]:
            continue
        source = base / block["path"]
        require(
            digest(source) == block["sha256"], "Corrupt input block. Rerun prepare."
        )
        bid = block["id"]
        out = folder / (bid + ".npz")
        if bid in existing and out.exists() and digest(out) == existing[bid]["sha256"]:
            manifest["blocks"].append(existing[bid])
            save(file, manifest)
            continue
        with np.load(source) as a:
            valid = a["valid"][:, inv]
            records = a["record"]
        trees = [global_tree if v.all() else cKDTree(points[v]) for v in valid]
        data = dict(record=records)
        counts = np.zeros(K + 1, dtype=int)
        missing_targets = 0
        for seed in conf["seed_by_split"][split]:
            for gi, kind in enumerate(GEOMETRIES):
                for fi, f in enumerate(FRACTIONS):
                    prefix = f"s{seed}_{kind}_d{fi}_"
                    obs, tgt, ids, geo = map(
                        np.stack,
                        zip(
                            *(
                                frame(
                                    points,
                                    lon,
                                    valid[t],
                                    pool,
                                    gi,
                                    fi,
                                    seed,
                                    int(r),
                                    per_time,
                                    trees[t],
                                )
                                for t, r in enumerate(records)
                            )
                        ),
                    )
                    exists = tgt >= 0
                    counts += np.bincount((ids >= 0).sum(-1)[exists], minlength=K + 1)
                    missing_targets += int((~exists).sum())
                    data[prefix + "observed"] = obs.astype("i4")
                    data[prefix + "target"] = tgt
                    data[prefix + "anchor"] = ids
                    data[prefix + "present"] = ids >= 0
                    data[prefix + "geometry"] = geo
        atomic(out, lambda f: np.savez_compressed(f, **data), "wb")
        manifest["blocks"].append(
            dict(
                id=bid,
                path=str(out.relative_to(base)),
                sha256=digest(out),
                targets_by_observed_slots=counts.tolist(),
                unavailable_target_slots=missing_targets,
            )
        )
        save(file, manifest)
        print(bid, counts, flush=True)
    require(manifest["blocks"], "Empty sample selection")
    manifest["status"] = "COMPLETE"
    save(file, manifest)
    print("Common masks", file)
    return file


if __name__ == "__main__":
    require(os.getenv("SLURM_JOB_ID"), "Use the CPU job")
    run(
        *work(),
        region=int(os.getenv("REGION", "8")),
        per_time=int(os.getenv("TARGETS_PER_TIME", "4")),
        holdout=os.getenv("FINAL_TEST") == "1",
    )
