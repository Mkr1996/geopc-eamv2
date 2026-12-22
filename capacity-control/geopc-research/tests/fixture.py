"""Tiny artificial archive. It has no usable scientific results or real EAMv2 data."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from geometry import frame, xyz
from utils import FRACTIONS, GEOMETRIES, ORDER, arrays, save, sha, writecsv


def fake(base):
    lat = np.repeat(np.linspace(-87, 87, 30), 60)
    lon = np.tile(np.arange(60) * 6.0 + 0.5, 30)
    n = len(lat)
    reg = np.searchsorted([-30, 30], lat, side="right") * 4 + np.floor(
        ((lon + 180) % 360) / 90
    ).astype(int)
    order = np.argsort(reg, kind="stable")
    layout = base / "regional_blocks/layout.npz"
    arrays(
        layout,
        latitude=lat,
        longitude=lon,
        column_id=order,
        inverse_order=np.argsort(order),
        region=reg,
    )
    gen = np.random.default_rng(98)
    names = ["train"] * 5 + ["gap", "validation", "gap", "test"]
    time = len(names)
    values = gen.standard_normal((time, n, 33)).astype("f4")
    values[0, 3] = np.nan
    values[2, 840] = np.nan
    valid = np.isfinite(values).all(-1)
    rows = [
        dict(
            record=i,
            timestamp=f"0012-{(i + 1):02d}-01T00:00:00",
            all_required=1,
            valid_columns=valid[i].sum(),
            split=names[i],
        )
        for i in range(time)
    ]
    index = base / "inventory/records.csv"
    writecsv(index, rows)
    source = "SOFTWARE-TEST"
    mu = [250.0] * 8 + [0.0] * 16 + [-9.0] * 8 + [98000.0]
    std = [10.0] * 8 + [5.0] * 16 + [0.5] * 8 + [800.0]
    norm = dict(
        feature_order=ORDER,
        source_id=source,
        log_channels=[24, 32],
        epsilon=1e-6,
        std=std,
        mean=mu,
        n_train_columns=int(valid[:5].sum()),
    )
    save(base / "config/preprocessing.json", norm)
    save(
        base / "inventory/e3sm_metadata.json",
        dict(
            feature_order=ORDER,
            grid=dict(ncols=n),
            time_count=time,
            status="PASS",
            records_sha256=sha(index),
            split_counts={k: names.count(k) for k in set(names)},
        ),
    )
    blocks = []
    config = dict(
        source=source,
        K=4,
        radius_km=3000,
        region=8,
        geometry=list(GEOMETRIES),
        fractions=list(FRACTIONS),
        seed_by_split=dict(train=[10], validation=[11], test=[100, 101, 102, 103, 104]),
    )
    dev = []
    points = xyz(lat, lon)
    for start, end in ((0, 3), (3, 5), (6, 7), (8, 9)):
        name = names[start]
        bid = f"{name}_{start:07d}"
        path = base / "regional_blocks" / (bid + ".npz")
        ids = np.arange(start, end)
        arrays(
            path,
            state=values[ids][:, order],
            valid=valid[ids][:, order],
            record=ids,
            timestamp=np.array([rows[r]["timestamp"] for r in ids]),
        )
        blocks.append(
            dict(
                id=bid,
                split=name,
                start=start,
                end_exclusive=end,
                path=str(path.relative_to(base)),
                sha256=sha(path),
            )
        )
        if name == "test":
            continue
        seed = config["seed_by_split"][name][0]
        m = dict(record=ids)
        counts = np.zeros(5, int)
        for i in ids:
            tree = cKDTree(points[valid[i]])
            for gi, kind in enumerate(GEOMETRIES):
                for fi in range(3):
                    o, t, k, g = frame(
                        points,
                        lon,
                        valid[i],
                        np.flatnonzero(reg == 8),
                        gi,
                        fi,
                        seed,
                        int(i),
                        4,
                        tree,
                    )
                    for key, v in zip(
                        ("observed", "target", "anchor", "present", "geometry"),
                        (o, t, k, k >= 0, g),
                    ):
                        m.setdefault(f"s{seed}_{kind}_d{fi}_" + key, []).append(v)
                    counts += np.bincount((k >= 0).sum(1), minlength=5)
        mask = base / "samples/dev" / (bid + ".npz")
        arrays(mask, **m)
        dev.append(
            dict(
                id=bid,
                targets_by_observed_slots=counts.tolist(),
                path=str(mask.relative_to(base)),
                sha256=sha(mask),
            )
        )
    save(
        base / "preprocessed/provenance.json",
        dict(
            status="COMPLETE",
            source_id=source,
            normalization=norm,
            feature_order=ORDER,
            blocks=blocks,
            layout_sha256=sha(layout),
        ),
    )
    save(
        base / "samples/dev/manifest.json",
        dict(config=config, blocks=dev, status="COMPLETE"),
    )
    return base
