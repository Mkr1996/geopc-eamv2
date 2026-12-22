"""Manifest-based EAMv2 inventory. Only selected dates undergo full payload checks."""

from __future__ import annotations
import collections
import datetime as dt
import os
import platform
import cftime
import netCDF4
import numpy as np
import xarray as xr
from common import (
    BLOCK,
    GAP,
    HERE,
    K,
    FRACTIONS,
    digest,
    key,
    require,
    csvout,
    read,
    save,
    npz,
    stamps,
    work,
    layout,
)
import fields
import locate

HEADER_KEYS = (
    "member archive path bytes manifest_bytes status time_start time_end ntime calendar dimensions "
    "variables selected_records error"
).split()
RECORD_KEYS = [
    "record",
    "timestamp",
    "path",
    "local",
    "split",
    "valid_columns",
    "all_required",
    "invalid_counts",
]
SIX = dt.timedelta(hours=6)


def header(row):
    data = dict(row)
    with netCDF4.Dataset(row["path"]) as ds:
        data["dimensions"] = {k: len(d) for k, d in ds.dimensions.items()}
        data["variables"] = {
            n: {
                "dimensions": list(v.dimensions),
                "dtype": str(v.dtype),
                **{
                    a: str(v.getncattr(a))
                    for a in (
                        "units",
                        "standard_name",
                        "long_name",
                        "mixing_ratio",
                        "cell_methods",
                        "_FillValue",
                        "missing_value",
                        "scale_factor",
                        "add_offset",
                        "valid_range",
                        "positive",
                        "formula_terms",
                        "calendar",
                    )
                    if a in v.ncattrs()
                },
            }
            for n, v in ds.variables.items()
        }
        data["global_attrs"] = {
            k: str(ds.getncattr(k))[:1024]
            for k in (
                "title",
                "source",
                "experiment_id",
                "case",
                "institution",
                "Conventions",
                "P0",
                "P0_units",
            )
            if k in ds.ncattrs()
        }
        if "time" not in ds.variables:
            data.update(status="no_time", ntime=0)
            return data, []
        v = ds["time"]
        require(
            v.dimensions == ("time",) and v.size, "Expected nonempty CF time dimension"
        )
        values = fields.decode(v[:])
        require(np.isfinite(values).all(), "Invalid time coordinate")
        dates = list(
            cftime.num2date(
                values,
                v.units,
                calendar=getattr(v, "calendar", "standard"),
                only_use_cftime_datetimes=True,
            )
        )
        data.update(
            ntime=len(dates),
            calendar=dates[0].calendar,
            time_start=dates[0].isoformat(),
            time_end=dates[-1].isoformat(),
            time_units=v.units,
            status="header",
            six_hourly_within_file=all(b - a == SIX for a, b in zip(dates, dates[1:])),
        )
        return data, dates


def humidity_evidence(meta):
    return {
        k: v
        for k, v in meta["variables"].items()
        if any(
            s
            in (
                k + " " + v.get("long_name", "") + " " + v.get("standard_name", "")
            ).lower()
            for s in (
                "specific humidity",
                "specific_humidity",
                "water vapor",
                "water vapour",
                "total water",
                "total_water",
                "humidity",
                "moisture",
                "q_",
                "qv_",
                "qt_",
            )
        )
        or k.lower() in ("q", "qv", "qt")
    }


def split(n):
    a, b = n * 70 // 100, n * 85 // 100
    require(a > 0 and a + GAP < b and b + GAP < n, "Too few time steps for two gaps")
    return np.array(
        ["train"] * a
        + ["gap"] * GAP
        + ["validation"] * (b - a - GAP)
        + ["gap"] * GAP
        + ["test"] * (n - b - GAP)
    )


def choose(index, c):
    index.sort(key=lambda p: p[0])
    first = index[0][0]
    candidates = [
        p[0]
        for p in index
        if (p[0].month, p[0].day, p[0].hour, p[0].minute, p[0].second, p[0].microsecond)
        == (1, 1, 0, 0, 0, 0)
    ]
    requested = c["start_year"]
    if requested != "auto":
        candidates = [t for t in candidates if t.year == int(requested)]
    elif first.year in (0, 1) and len(index) > 12 * 360 * 4:
        candidates = [t for t in candidates if t.year >= first.year + 11]
    if candidates:
        start = candidates[0]
    elif c["period"] == "30d" and requested == "auto":
        start = first
    else:
        raise ValueError(
            "No Jan 1 00:00 for the requested year. Inspect the calendar and staging."
        )
    stop = (
        start + dt.timedelta(days=30)
        if c["period"] == "30d"
        else start.replace(year=start.year + int(c["period"][:-1]))
    )
    sel = [p for p in index if start <= p[0] < stop]
    for i, (t, r, j) in enumerate(sel):
        require(
            t == start + i * SIX,
            f"Duplicate, gap or off-cadence time at {t} expected {start + i * SIX}",
        )
    require(
        sel and sel[-1][0] + SIX == stop,
        f"Incomplete period starting {start}, staging needed through {stop - SIX}",
    )
    return sel


def chunks(sel):
    i = 0
    while i < len(sel):
        t, r, j = sel[i]
        k = i + 1
        while (
            k < min(len(sel), i + BLOCK) and sel[k][1] == r and sel[k][2] == j + k - i
        ):
            k += 1
        yield i, k, r, j
        i = k


def table(rows):
    for row in rows:
        out = dict(row)
        for k in ("variables", "dimensions"):
            out[k] = (
                " ".join(row.get(k, {})) if k == "variables" else str(row.get(k, {}))
            )
        yield out


def describe(ds, c, doc):
    g, lat, lon = fields.grid(ds, c["expected_grid"])
    if "grid" not in doc:
        doc["grid"] = g
        doc["counts"] = {str(f): int(np.floor(f * len(lat) + 0.5)) for f in FRACTIONS}
    else:
        require(doc["grid"] == g, "Grid or coordinate order changed")
    require(
        not c["expected_grid"] or g["shape"] == c["expected_grid"],
        "Grid differs from the published 180 x 360 product",
    )
    if c["expected_grid"]:
        require(
            g["type"] == "Gaussian latitude"
            and np.allclose(np.diff(np.sort(lon[: g["shape"][1]] % 360)), 1, atol=1e-3),
            "Expected global 1-degree Gaussian product. Check the actual coordinate arrays.",
        )
    errors = []
    for name, fun in (
        ("vertical", lambda: fields.hybrid(ds, c["p0_pa"])),
        ("channels", lambda: fields.active(ds, "time", g, c["moisture"])),
    ):
        try:
            value = fun()
            require(
                name not in doc or doc[name] == value,
                f"{name} changed between selected files",
            )
            doc[name] = value
        except (ValueError, TypeError, AttributeError) as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError(" / ".join(errors))
    return lat, lon


def run(base, c):
    layout(base)
    inv = base / "inventory"
    raw = base / "raw_index"
    checkpoint = base / "checkpoints" / "inventory"
    meta = inv / "e3sm_metadata.json"
    rows = []
    doc = dict(
        status="INCOMPLETE",
        config=c,
        netcdf4=netCDF4.__version__,
        xarray=xr.__version__,
        cftime=cftime.__version__,
        python=platform.python_version(),
        job_id=os.getenv("SLURM_JOB_ID"),
        manifest_sha256=digest(raw / "archive_contents"),
        manifest_source=read(raw / "manifest.json")["source"],
        versions={
            n: digest(HERE / n)
            for n in ("common.py", "fields.py", "locate.py", "inventory.py")
        },
        training_started=False,
    )
    save(meta, doc)
    try:
        require(
            doc["manifest_sha256"] == read(raw / "manifest.json")["sha256"],
            "Manifest changed",
        )
        matches = locate.match(base, c)
        # Restrict header I/O to potential pilot members. The files must still match the manifest and decoded clock.
        import re

        year = c["start_year"]
        if year != "auto" and all(
            re.fullmatch(r"\d{10}\.nc", os.path.basename(r["member"])) for r in matches
        ):
            eligible = {
                int(year) + k
                for k in range(1 if c["period"] == "30d" else int(c["period"][:-1]))
            }
            matches = [
                r for r in matches if int(os.path.basename(r["member"])[:4]) in eligible
            ]
            require(
                matches,
                "No verified members for requested year. Check raw_index/manifest_map.csv",
            )
        index = []
        schemas = {}
        for entry in matches:
            try:
                row, dates = header(entry)
                row["stamp"] = stamps(entry["path"])
                row["schema_id"] = key(row["variables"])
                schemas[row["schema_id"]] = row["variables"]
                row.pop("variables")
                row["variables"] = list(schemas[row["schema_id"]])
                j = len(rows)
                if dates:
                    index.extend((t, j, i) for i, t in enumerate(dates))
            except Exception as exc:
                row = dict(entry, status="unreadable", error=str(exc))
            rows.append(row)
        doc["schemas"] = schemas
        doc["humidity_evidence"] = {
            k: humidity_evidence({"variables": sch}) for k, sch in schemas.items()
        }
        doc["matched_files"] = len(rows)
        doc["unreadable_files"] = [
            r["path"] for r in rows if r["status"] == "unreadable"
        ]
        require(index, "No timestamped NetCDF files. See e3sm_inventory.csv")
        require(
            len({t.calendar for t, _, _ in index}) == 1,
            "Mixed calendars, select the correct stream via MEMBER_REGEX",
        )
        sel = choose(index, c)
        split_ids = split(len(sel))
        doc.update(
            calendar=sel[0][0].calendar,
            start=sel[0][0].isoformat(),
            end=sel[-1][0].isoformat(),
            time_count=len(sel),
            cadence_hours=6,
            split_counts=dict(collections.Counter(split_ids.tolist())),
            spinup_note="Inspect actual model years. Duncan et al. excluded 11 initial years. Set START_YEAR if needed.",
        )
        counts = collections.Counter(p[1] for p in sel)
        doc["selection"] = []
        issues = []
        for r, count in counts.items():
            row = rows[r]
            row.update(status="selected", selected_records=count)
            doc["selection"].append(
                {
                    k: row[k]
                    for k in (
                        "member",
                        "archive",
                        "path",
                        "stamp",
                        "schema_id",
                        "selected_records",
                    )
                }
            )
            try:
                with netCDF4.Dataset(row["path"]) as ds:
                    lat, lon = describe(ds, c, doc)
            except Exception as e:
                row.update(status="blocked", error=str(e))
                issues.append(f"{row['member']} {e}")
        require(not issues, "Field, level or grid mismatch. " + " ; ".join(issues[:2]))
        npz(inv / "grid.npz", latitude=lat, longitude=lon)
        doc["grid_sha256"] = digest(inv / "grid.npz")
        doc["feature_order"] = [f["feature"] for f in doc["channels"]]
        doc["moisture_definition"] = (
            "specific total water, wet mass fraction"
            if c["moisture"] == "QT"
            else "specific humidity"
        )
        doc["vapor_Q0_present_all"] = all("Q_0" in rows[r]["variables"] for r in counts)
        doc["level_count"] = 8
        doc["observation_rounding"] = "nearest integer, half up"
        doc["job_checks"] = "Checking values"
        save(meta, doc)
        total_invalid = np.zeros(33, dtype=np.int64)
        qzeros = np.zeros(8, dtype=np.int64)
        qnegative = np.zeros(8, dtype=np.int64)
        records = []
        pmin, pmax = float("inf"), 0.0
        errors = []
        fingerprint = key(
            [c, doc["versions"], doc["selection"], doc["manifest_sha256"]]
        )
        for i, k, r, j in chunks(sel):
            path = rows[r]["path"]
            ck = checkpoint / fingerprint / f"{i:07d}.json"
            if ck.exists() and read(ck).get("end") == k:
                data = read(ck)
            else:
                with fields.open_x(path) as ds:
                    x = fields.read_block(
                        ds, doc["channels"], doc["grid"], "time", j, j + k - i
                    )
                ok = fields.quality(x)
                valid = ok.all(axis=-1)
                ps = x[:, :, 32][valid]
                data = dict(
                    end=k,
                    zero=(x[:, :, 24:32] == 0).sum(axis=(0, 1)).tolist(),
                    negative=(x[:, :, 24:32] < 0).sum(axis=(0, 1)).tolist(),
                    invalid=(~ok).sum(axis=1).tolist(),
                    nvalid=valid.sum(axis=1).tolist(),
                    pmin=float(ps.min()) if len(ps) else None,
                    pmax=float(ps.max()) if len(ps) else None,
                )
                save(ck, data)
                del x, ok, valid, ps
            qzeros += data["zero"]
            qnegative += data["negative"]
            if data["pmin"] is not None:
                pmin = min(pmin, data["pmin"])
                pmax = max(pmax, data["pmax"])
            for l in range(k - i):
                t, _, jj = sel[i + l]
                bad = data["invalid"][l]
                total_invalid += np.asarray(bad)
                nv = data["nvalid"][l]
                passed = nv >= max(K + 1, max(doc["counts"].values()) + 1)
                if not passed:
                    errors.append(t.isoformat())
                records.append(
                    dict(
                        record=i + l,
                        timestamp=t.isoformat(),
                        path=path,
                        local=jj,
                        split=split_ids[i + l],
                        valid_columns=nv,
                        all_required=int(passed),
                        invalid_counts=" ".join(map(str, bad)),
                    )
                )
            print(f"Checked {k}/{len(sel)} timestamps", flush=True)
        csvout(inv / "records.csv", RECORD_KEYS, records)
        doc.update(
            records_sha256=digest(inv / "records.csv"),
            invalid_per_feature=total_invalid.tolist(),
            min_complete_columns=min(row["valid_columns"] for row in records),
            timestamps_insufficient_data=errors,
            moisture_zeros=qzeros.tolist(),
            moisture_negative=qnegative.tolist(),
        )
        require(not errors, f"Missing usable profiles for {len(errors)} timestamps")
        doc["pressure_ranges"] = fields.pressures(doc["vertical"], pmin, pmax)
        for r in counts:
            require(
                stamps(rows[r]["path"]) == rows[r]["stamp"],
                "Data changed during inventory",
            )
            rows[r]["status"] = "verified_selection"
        doc.update(
            status="PASS",
            job_checks="Fields, levels, timestamps, units, hybrid pressures and selected values checked",
        )
        print("PASS", doc["start"], doc["end"], doc["grid"]["ncols"], doc["counts"])
    except Exception as e:
        doc.update(status="BLOCKED", error=str(e))
        raise
    finally:
        csvout(inv / "e3sm_inventory.csv", HEADER_KEYS, table(rows))
        doc["files"] = rows
        save(meta, doc)
        brief = {
            k: doc[k]
            for k in (
                "status",
                "error",
                "matched_files",
                "start",
                "end",
                "time_count",
                "calendar",
                "grid",
                "feature_order",
                "counts",
                "split_counts",
                "min_complete_columns",
                "vertical",
                "pressure_ranges",
                "moisture_definition",
                "moisture_negative",
                "moisture_zeros",
                "vapor_Q0_present_all",
            )
            if k in doc
        }
        if doc.get("humidity_evidence"):
            brief["first_humidity_evidence"] = [
                (n, m)
                for sch in doc["humidity_evidence"].values()
                for n, m in sch.items()
            ][:12]
        save(inv / "summary.json", brief)
        print("Inventory", meta, flush=True)


if __name__ == "__main__":
    require(os.getenv("SLURM_JOB_ID"), "Use the CPU job")
    run(*work())
