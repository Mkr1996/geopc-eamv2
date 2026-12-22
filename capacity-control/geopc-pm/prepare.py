"""Prepare contiguous time-by-region blocks only from an approved inventory."""

from __future__ import annotations
import csv
import os
import numpy as np
from common import (
    BLOCK,
    EPS,
    HERE,
    digest,
    key,
    npz,
    read,
    require,
    save,
    verify_inventory,
    work,
)
from fields import open_x, read_block, quality


def regions(lat, lon):
    # These are pilot storage partitions only, not fitted circuit experts.
    band = np.searchsorted([-30.0, 30.0], lat, side="right")
    sector = np.floor(((lon + 180.0) % 360.0) / 90.0).astype(int)
    ids = band * 4 + sector
    order = np.argsort(ids, kind="stable")
    offset = np.r_[0, np.cumsum(np.bincount(ids, minlength=12))]
    return ids, order, offset


def sources(rows, start, stop, doc):
    i = start
    parts = []
    while i < stop:
        row = rows[i]
        j = i + 1
        while (
            j < stop
            and rows[j]["path"] == row["path"]
            and int(rows[j]["local"]) == int(row["local"]) + j - i
        ):
            j += 1
        with open_x(row["path"]) as ds:
            k = int(row["local"])
            parts.append(
                read_block(ds, doc["channels"], doc["grid"], "time", k, k + j - i)
            )
        i = j
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def canonical(x):
    good = quality(x).all(axis=-1)
    x[~good] = np.nan
    x[:, :, 24:32] = np.log(x[:, :, 24:32] + EPS)
    return x, good


def groups(rows):
    i = 0
    while i < len(rows):
        j = i + 1
        while j < min(i + BLOCK, len(rows)) and rows[j]["split"] == rows[i]["split"]:
            j += 1
        yield i, j, rows[i]["split"]
        i = j


def identity(doc):
    return key(
        {
            k: doc[k]
            for k in (
                "config",
                "selection",
                "records_sha256",
                "grid_sha256",
                "versions",
                "manifest_sha256",
                "channels",
                "vertical",
            )
        }
        | {"prepare_version": digest(HERE / "prepare.py")}
    )


def norm(base, rows, doc, uid):
    n = 0
    mean = np.zeros(33)
    m2 = np.zeros(33)
    for i, j, s in groups(rows):
        if s != "train":
            continue
        path = base / "checkpoints" / "normalization" / uid / f"{i:07d}.json"
        if path.exists():
            stats = read(path)
        else:
            x, valid = canonical(sources(rows, i, j, doc))
            z = x[valid].astype("f8")
            stats = dict(
                n=len(z), mean=z.mean(0).tolist(), m2=(z.var(0) * len(z)).tolist()
            )
            save(path, stats)
            del x, z
        count = stats["n"]
        d = np.array(stats["mean"]) - mean
        mean += d * (count / (n + count))
        m2 += np.asarray(stats["m2"]) + d * d * (n * count / (n + count))
        n += count
    require(
        n > 1 and np.isfinite(m2).all() and (m2 > 0).all(),
        "Missing or constant training channel",
    )
    return n, mean, np.sqrt(m2 / n)


def verified(base, c):
    doc = verify_inventory(base, c)
    out = read(base / "preprocessed/provenance.json")
    require(
        out["status"] == "COMPLETE" and out["source_id"] == identity(doc),
        "Prepare this inventory first",
    )
    require(
        digest(base / "regional_blocks/layout.npz") == out["layout_sha256"],
        "Region order changed",
    )
    return doc, out


def run(base, c):
    doc = verify_inventory(base, c)
    uid = identity(doc)
    with open(base / "inventory/records.csv") as f:
        rows = list(csv.DictReader(f))
    manifest = base / "preprocessed/provenance.json"
    blocks = base / "regional_blocks"
    previous = {}
    if manifest.is_file():
        prior = read(manifest)
        if prior["source_id"] == uid:
            previous = {b["id"]: b for b in prior["blocks"]}
    out = dict(
        status="INCOMPLETE",
        source_id=uid,
        inventory="inventory/e3sm_metadata.json",
        feature_order=doc["feature_order"],
        pressure=doc["vertical"],
        blocks=[],
        slurm_job_id=os.getenv("SLURM_JOB_ID"),
    )
    save(manifest, out)
    with np.load(base / "inventory/grid.npz") as a:
        lat, lon = a["latitude"], a["longitude"]
    ids, order, offset = regions(lat, lon)
    npz(
        blocks / "layout.npz",
        latitude=lat,
        longitude=lon,
        region=ids,
        column_id=order,
        offsets=offset,
        inverse_order=np.argsort(order),
    )
    out["layout_sha256"] = digest(blocks / "layout.npz")
    n, mu, sd = norm(base, rows, doc, uid)
    info = dict(
        source_id=uid,
        mean=mu.tolist(),
        std=sd.tolist(),
        n_train_columns=n,
        units=[v["units"] for v in doc["channels"]],
        feature_order=doc["feature_order"],
        log_channels=[24, 32],
        moisture_transform="ln(q_kgkg + epsilon)",
        epsilon=EPS,
        mask="Drop incomplete columns including negative moisture. Preserve exact zeros before log.",
        regions="latitude cuts -30 and 30 degrees, 90-degree longitude sectors starting at -180",
        split_counts=doc["split_counts"],
        calendar=doc["calendar"],
        pressure="Use PS_pa at the column and time and the original hybrid coefficients from inventory.",
    )
    save(base / "config/preprocessing.json", info)
    out["normalization"] = info
    for i, j, split in groups(rows):
        if split == "gap":
            continue
        bid = f"{split}_{i:07d}"
        p = blocks / (bid + ".npz")
        if bid in previous and p.exists() and previous[bid]["sha256"] == digest(p):
            entry = previous[bid]
        else:
            x, good = canonical(sources(rows, i, j, doc))
            require(
                np.array_equal(
                    good.sum(1), [int(r["valid_columns"]) for r in rows[i:j]]
                ),
                "Validity changed",
            )
            ps = x[:, :, 32].copy()
            np.subtract(x, mu, out=x)
            np.divide(x, sd, out=x)
            require(np.isfinite(x[good]).all(), "Nonfinite normalized state")
            npz(
                p,
                state=np.ascontiguousarray(x[:, order, :]),
                valid=good[:, order],
                PS_pa=ps[:, order],
                record=np.arange(i, j),
                timestamp=np.array([r["timestamp"] for r in rows[i:j]]),
            )
            entry = dict(
                id=bid,
                path=str(p.relative_to(base)),
                start=i,
                end_exclusive=j,
                split=split,
                sha256=digest(p),
                bytes=p.stat().st_size,
            )
            del x, good, ps
        out["blocks"].append(entry)
        save(manifest, out)
        print("Ready", bid, flush=True)
    verify_inventory(base, c)
    out["status"] = "COMPLETE"
    save(manifest, out)


if __name__ == "__main__":
    require(os.getenv("SLURM_JOB_ID"), "Use the CPU job")
    run(*work())
