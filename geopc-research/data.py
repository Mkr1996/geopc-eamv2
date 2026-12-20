"""Read the prepared EAMv2 products in place. All IDs stay in original grid order."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import geometry as geo
from utils import (
    FRACTIONS,
    GEOMETRIES,
    ORDER,
    arrays,
    beneath,
    commit,
    key,
    load,
    merge,
    require,
    sha,
    unpack,
    valid,
    version,
)

SOURCE = "eac34d13a726f8e2718d3f637faa72f178ed246400fcc788f50acbccfc7a7eb1"
SMOKE = "ea4b5d853ae2b28a727eb45f7b4de3dbe265fc93e018b3d1b8774f735671a5a1"
EXPECTED_SLOTS = [11736, 268, 683, 2786, 28915]


def metadata(base, fixture=False, smoke=False):
    base = Path(base)
    doc = load(base / "inventory/e3sm_metadata.json")
    prov = load(base / "preprocessed/provenance.json")
    norm = load(base / "config/preprocessing.json")
    require(
        doc["status"] == "PASS" and prov["status"] == "COMPLETE",
        "Incomplete data preparation",
    )
    period = doc.get("config", {}).get("period", "fixture")
    if not fixture:
        require(
            period in (["30d"] if smoke else ["1y", "5y", "10y", "20y"]),
            "Unexpected period",
        )
        require(
            doc["config"]["start_year"] == "12"
            and doc["config"]["dataset"] == "e3sm-v2-climsst-180x360-gaussian",
            "Wrong EAM product",
        )
        if period in ("1y", "30d"):
            require(
                prov["source_id"] == (SMOKE if smoke else SOURCE),
                "Wrong preparation ID. Select original job 63282295.",
            )
        require(
            prov["source_id"]
            == key(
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
                | {
                    "prepare_version": "a79adbc4406b6fcd1f4bbc6c20bacdbe4c146fd7aeb9af7eccadd49c538b4fa7"
                }
            ),
            "Inventory and preprocessing identity differ",
        )
        n = 120 if smoke else 1460 * int(period[:-1])
        a, b = n * 70 // 100, n * 85 // 100
        require(
            doc["grid"]["ncols"] == 64800 and doc["time_count"] == n,
            "Unexpected data size",
        )
        require(
            doc["calendar"] == "noleap" and doc["cadence_hours"] == 6,
            "Bad cadence or calendar",
        )
        require(
            doc["config"]["moisture"] == "QT" and doc["vertical"]["A_units"] == "pa",
            "Wrong product",
        )
        require(
            doc["split_counts"]
            == dict(train=a, validation=b - a - 8, gap=16, test=n - b - 8),
            "Split mismatch",
        )
    require(
        prov["feature_order"] == norm["feature_order"] == doc["feature_order"] == ORDER,
        "Channel order must be T,U,V,QT,PS",
    )
    require(
        norm == prov["normalization"] and norm["source_id"] == prov["source_id"],
        "Normalization provenance mismatch",
    )
    require(
        norm["log_channels"] == [24, 32] and norm["epsilon"] == 1e-6,
        "Unexpected moisture transform",
    )
    require(
        np.all(np.asarray(norm["std"]) > 0) and np.isfinite(norm["mean"]).all(),
        "Bad scale",
    )
    require(
        sha(base / "inventory/records.csv") == doc["records_sha256"],
        "Time index changed",
    )
    with open(base / "inventory/records.csv") as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == doc["time_count"]
        and all(
            int(r["record"]) == i and int(r["all_required"]) == 1
            for i, r in enumerate(rows)
        ),
        "Missing timestamp",
    )
    require(
        sum(int(r["valid_columns"]) for r in rows if r["split"] == "train")
        == norm["n_train_columns"],
        "Normalization count mismatch",
    )
    if not fixture:
        require(
            [r["split"] for r in rows]
            == ["train"] * a
            + ["gap"] * 8
            + ["validation"] * (b - a - 8)
            + ["gap"] * 8
            + ["test"] * (n - b - 8),
            "Chronology error",
        )
    expected = [i for i, r in enumerate(rows) if r["split"] != "gap"]
    actual = []
    for block in prov["blocks"]:
        ids = list(range(block["start"], block["end_exclusive"]))
        require(
            all(rows[i]["split"] == block["split"] for i in ids), "Split corruption"
        )
        actual += ids
    require(expected == actual, "Block range error")
    if fixture:
        maskpath = base / "samples/dev/manifest.json"
    else:
        pilot = load((base.parent if smoke else base) / "pilot_status.json")
        require(
            pilot["status"] == "COMPLETE"
            and (period not in ("1y", "30d") or str(pilot["job"]) == "63282295"),
            "Preparation incomplete",
        )
        maskpath = beneath(
            base.parent if smoke else base,
            pilot["phases"][period]["masks"],
        )
    masks = load(maskpath)
    conf = masks["config"]
    require(
        masks["status"] == "COMPLETE" and conf["source"] == prov["source_id"],
        "Wrong mask version",
    )
    require(
        conf["K"] == 4
        and conf["radius_km"] == 3000
        and conf["geometry"] == list(GEOMETRIES)
        and conf["fractions"] == list(FRACTIONS)
        and conf["region"] == 8,
        "Mask configuration mismatch",
    )
    require(
        conf["seed_by_split"]
        == dict(train=[10], validation=[11], test=[100, 101, 102, 103, 104]),
        "Unexpected seed schedule",
    )
    require(
        [b["id"] for b in masks["blocks"]]
        == [b["id"] for b in prov["blocks"] if b["split"] in ("train", "validation")],
        "Mask index is inconsistent",
    )
    if not fixture and period == "1y":
        require(
            np.sum(
                [b["targets_by_observed_slots"] for b in masks["blocks"]], axis=0
            ).tolist()
            == EXPECTED_SLOTS,
            "Wrong aggregate slot counts",
        )
    return doc, prov, norm, rows, masks


def validate_masks(points, lon, valid_ids, obs, t, ids, present, geometry, count):
    require(
        len(obs) == count and len(np.unique(obs)) == count, "Wrong observation count"
    )
    require(
        (obs >= 0).all() and (obs < len(points)).all() and valid_ids[obs].all(),
        "Bad observed IDs",
    )
    require(
        (t >= 0).all()
        and (t < len(points)).all()
        and valid_ids[t].all()
        and not np.isin(t, obs).any(),
        "Invalid or self-observed target",
    )
    require(np.array_equal(present, ids >= 0), "Slot mask discrepancy")
    require(
        (ids[~present] == -1).all() and np.isin(ids[present], obs).all(),
        "Invalid anchor IDs",
    )
    # Recompute top-k from every observed column, independent of the search tree.
    chord = np.linalg.norm(points[t, None] - points[obs][None], axis=2)
    distances = 2 * geo.EARTH * np.arcsin(np.clip(chord / 2, 0, 1))
    sorted_d = np.sort(distances, axis=1)
    sorted_d = np.pad(
        sorted_d, ((0, 0), (0, max(0, 4 - count))), constant_values=np.inf
    )[:, :4]
    require(np.array_equal(sorted_d <= 3000 + 1e-8, present), "Neighbor count error")
    require(
        np.allclose(
            geometry[:, :, 0][present], sorted_d[present], atol=0.002, rtol=1e-6
        ),
        "Distance error",
    )
    for row in ids:
        require(len(set(row[row >= 0])) == sum(row >= 0), "Duplicate valid anchor")
    i, j = np.where(present)
    target = points[t[i]]
    neighbor = points[ids[i, j]]
    phi = np.deg2rad(lon[t[i]])
    east = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), 1)
    north = np.cross(target, east)
    angles = np.stack([np.sum(v * neighbor, 1) for v in (east, north, target)], 1)
    require(
        np.allclose(geometry[i, j, 1:], angles, atol=1e-6), "Orientation discrepancy"
    )
    true_dist = (
        2
        * geo.EARTH
        * np.arcsin(np.clip(np.linalg.norm(target - neighbor, axis=1) / 2, 0, 1))
    )
    require(np.allclose(geometry[i, j, 0], true_dist, atol=0.002), "Wrong nearest IDs")


class Archive:
    def __init__(self, base, out, world=False, fixture=False, smoke=False):
        self.base, self.out = Path(base), Path(out)
        self.world = world
        self.doc, self.prov, self.norm, self.rows, self.masks = metadata(
            self.base, fixture, smoke
        )
        self.midx = {m["id"]: m for m in self.masks["blocks"]}
        layout = self.base / "regional_blocks/layout.npz"
        require(sha(layout) == self.prov["layout_sha256"], "Layout changed")
        a = unpack(layout)
        self.lat, self.lon, self.reg, self.inv = (
            a["latitude"],
            a["longitude"],
            a["region"],
            a["inverse_order"],
        )
        self.n = len(self.lat)
        self.points = geo.xyz(self.lat, self.lon)
        self.pools = [np.flatnonzero(self.reg == i) for i in range(12)]
        require(
            self.n == self.doc["grid"]["ncols"]
            and np.array_equal(a["column_id"][self.inv], np.arange(self.n)),
            "Column ID mapping failed",
        )
        self.mean = np.array(self.norm["mean"])
        self.std = np.array(self.norm["std"])
        self.months = np.array([int(r["timestamp"][5:7]) - 1 for r in self.rows])
        self.token = key([version(), self.prov, self.masks, self.world])
        self.clim = None

    def block(self, b):
        path = beneath(self.base, b["path"])
        require(sha(path) == b["sha256"], "Source block checksum failed " + b["id"])
        with np.load(path, allow_pickle=False) as f:
            times = f["record"]
            require(
                np.array_equal(times, np.arange(b["start"], b["end_exclusive"])),
                "Wrong record",
            )
            require(
                list(f["timestamp"]) == [self.rows[i]["timestamp"] for i in times],
                "Wrong timestamp",
            )
            y = f["state"]
            good = f["valid"]
            require(
                y.shape == (len(times), self.n, 33)
                and np.array_equal(np.isfinite(y).all(-1), good),
                "State validity mismatch",
            )
            require(
                np.array_equal(
                    good.sum(1), [int(self.rows[i]["valid_columns"]) for i in times]
                ),
                "Column mask mismatch",
            )
            return y, good, times

    def climatology(self):
        # Monthly arithmetic means in physical space. Compute QT with z inverted.
        # For PS, T and winds the affine transform commutes with averaging.
        p = self.out / "cache/climatology.npz"
        if not valid(p, self.token):
            s = np.zeros((12, self.n, 33), np.float64)
            count = np.zeros((12, self.n), np.int32)
            for b in self.prov["blocks"]:
                if b["split"] != "train":
                    continue
                z, good, times = self.block(b)
                for i, t in enumerate(times):
                    m = self.months[t]
                    a = z[i]
                    a[:, 24:32] = np.exp(
                        self.mean[24:32] + a[:, 24:32] * self.std[24:32]
                    )
                    a[~good[i]] = 0
                    s[m] += a
                    count[m] += good[i]
                del z, good, a
            require(
                int(count.sum()) == self.norm["n_train_columns"],
                "Training support mismatch",
            )
            all_n = count.sum(0)
            global_avg = s.sum((0, 1)) / all_n.sum()
            annual = np.where(
                all_n[:, None] > 0, s.sum(0) / np.maximum(1, all_n[:, None]), global_avg
            )
            # Eight pseudo-observations regularize sparse months. Empty months use the training mean per cell.
            for m in range(12):
                s[m] = (s[m] + 8 * annual) / (count[m, :, None] + 8)
                s[m, :, 24:32] = (np.log(s[m, :, 24:32]) - self.mean[24:32]) / self.std[
                    24:32
                ]
            require(np.isfinite(s).all(), "Nonfinite climatology")
            arrays(p, clim=s.astype("f4"), count=count)
            commit(p, self.token)
        with np.load(p) as f:
            self.clim = f["clim"]
        return self.clim

    def extract(self, b, seed):
        split = b["split"]
        bid = b["id"]
        test = split == "test"
        require(
            seed in self.masks["config"]["seed_by_split"][split],
            "Seed and partition mismatch",
        )
        z, valid_mask, times = self.block(b)
        if not test:
            item = self.midx[bid]
            path = beneath(self.base, item["path"])
            require(sha(path) == item["sha256"], "Mask checksum error " + bid)
            masks = unpack(path)
            require(np.array_equal(masks["record"], times), "Misaligned samples")
        else:
            masks = {"record": times}
        table = []
        # Track how many of the original examples have 0..4 available slots.
        hist = np.zeros(5, dtype=int)
        for i, r in enumerate(times):
            m = self.months[r]
            state = z[i]
            center = self.clim[m]
            ok = valid_mask[i, self.inv]
            tree = cKDTree(self.points[ok]) if test else None
            for gi, kind in enumerate(GEOMETRIES):
                for fi, f in enumerate(FRACTIONS):
                    prefix = f"s{seed}_{kind}_d{fi}_"
                    num = int(np.floor(self.n * f + 0.5))
                    if test:
                        obs, t, ids, g = geo.frame(
                            self.points,
                            self.lon,
                            ok,
                            self.pools[8],
                            gi,
                            fi,
                            seed,
                            int(r),
                            4,
                            tree,
                        )
                        present = ids >= 0
                        for field, arr in zip(
                            ("observed", "target", "anchor", "present", "geometry"),
                            (obs, t, ids, present, g),
                        ):
                            masks.setdefault(prefix + field, []).append(arr)
                    else:
                        obs, t, ids, present, g = [
                            masks[prefix + k][i]
                            for k in (
                                "observed",
                                "target",
                                "anchor",
                                "present",
                                "geometry",
                            )
                        ]
                    exists = t >= 0
                    t, ids, present, g = (
                        t[exists],
                        ids[exists],
                        present[exists],
                        g[exists],
                    )
                    require((self.reg[t] == 8).all(), "Wrong pilot target region")
                    hist += np.bincount(present.sum(1), minlength=5)
                    if self.world:
                        # Share each observation mask across all 12 cores.
                        rng = np.random.default_rng([982, seed, int(r), gi, fi])
                        extra = []
                        usable = ok.copy()
                        usable[obs] = False
                        for j, pool in enumerate(self.pools):
                            if j == 8:
                                continue
                            pool = pool[usable[pool]]
                            if len(pool):
                                extra.extend(
                                    rng.choice(pool, min(len(pool), 4), replace=False)
                                )
                        extra = np.array(extra, dtype=int)
                        added, features = geo.nearest(self.points, self.lon, extra, obs)
                        t = np.r_[t, extra]
                        ids = np.vstack((ids, added))
                        g = np.concatenate([g, features])
                        present = ids >= 0
                    if not len(t):
                        continue
                    validate_masks(
                        self.points, self.lon, ok, obs, t, ids, present, g, num
                    )
                    ti = self.inv[t]
                    # No negative indices are dereferenced. Missing slots stay zero.
                    x = np.zeros((len(t), 4, 33), dtype="f4")
                    aid = self.inv[ids[present]]
                    x[present] = state[aid] - center[aid]
                    table.append(
                        dict(
                            record=np.full(len(t), r, "i4"),
                            col=t.astype("i4"),
                            anchor=ids.astype("i4"),
                            kind=np.full(len(t), gi, "i1"),
                            density=np.full(len(t), fi, "i1"),
                            seed=np.full(len(t), seed, "i4"),
                            region=self.reg[t].astype("i1"),
                            month=np.full(len(t), m + 1, "i1"),
                            x=x,
                            y=state[ti] - center[ti],
                            center=center[ti],
                            mask=present,
                            g=g.astype("f4"),
                        )
                    )
        if not test:
            require(
                hist.tolist() == item["targets_by_observed_slots"],
                "Recomputed anchor count mismatch",
            )
        else:
            arrays(
                self.out / "heldout_masks" / f"s{seed}_{bid}.npz",
                **{k: np.asarray(v) for k, v in masks.items()},
            )
        return merge(table)

    def table(self, split, seed, frozen=False):
        require(
            split != "test" or frozen, "Refusing to open held-out blocks before freeze"
        )
        if self.clim is None:
            self.climatology()
        paths = []
        for b in self.prov["blocks"]:
            if b["split"] != split:
                continue
            p = self.out / "cache" / f"s{seed}_{b['id']}.npz"
            tok = key([self.token, split, seed, b["sha256"]])
            mp = self.out / "heldout_masks" / p.name
            if not valid(p, tok) or (split == "test" and not valid(mp, tok)):
                arrays(p, **self.extract(b, seed))
                commit(p, tok)
                if split == "test":
                    commit(mp, tok)
                print("Checked and assembled", p.name, flush=True)
            paths.append(p)
        require(paths, "Missing blocks " + split)
        return merge([unpack(p) for p in paths])
