"""Recognize the split ACE variables and conventional 8-level arrays. No moisture aliases across physical quantities."""

from __future__ import annotations
import re
import numpy as np
import xarray as xr
from common import require, key

NAMES = {
    "T": ["T", "air_temperature"],
    "U": ["U", "eastward_wind"],
    "V": ["V", "northward_wind"],
    "Q": ["Q", "QV", "specific_humidity", "water_vapor_specific_humidity"],
    "QT": [
        "specific_total_water",
        "QT",
        "Q_T",
        "Qtotal",
        "total_water_specific_humidity",
    ],
    "PS": ["PS", "PRESsfc", "surface_pressure", "surface_air_pressure"],
}
UNITS = {"T": "K", "U": "m/s", "V": "m/s", "PS": "Pa", "Q": "kg/kg", "QT": "kg/kg"}


def decode(v):
    return np.ma.asarray(v, dtype="f8").filled(np.nan)


def unit(u):
    return (
        str(u)
        .lower()
        .replace(" ", "")
        .replace("**", "")
        .replace("^", "")
        .replace("_", "")
        .replace("−", "-")
    )


def conversion(f, u):
    v = unit(u)
    if f == "PS":
        if v in ("pa", "pascal", "pascals"):
            return 1.0, 0.0
        if v in ("mb", "mbar", "hpa", "millibar", "millibars"):
            return 100.0, 0.0
    if f == "T":
        if v in ("k", "kelvin", "degk", "degreeskelvin", "degreek"):
            return 1.0, 0.0
        if v in ("c", "celsius", "degc", "degreescelsius", "degreecelsius"):
            return 1.0, 273.15
    if f in ("U", "V") and v in (
        "m/s",
        "ms-1",
        "meter/second",
        "meters/second",
        "ms-01",
    ):
        return 1.0, 0.0
    if f in ("Q", "QT"):
        if v in ("kg/kg", "kgkg-1", "kgkg-01", "1", "dimensionless", "unitless"):
            return 1.0, 0.0
        if v in ("g/kg", "gkg-1"):
            return 0.001, 0.0
    raise ValueError(f"Undocumented or unsupported {f} units {u!r}")


def names(ds):
    result = {n.lower(): n for n in ds.variables}
    require(len(result) == len(ds.variables), "Variable names differ only by case")
    return result


def coord(ds, options):
    lookup = names(ds)
    n = next((lookup[k.lower()] for k in options if k.lower() in lookup), None)
    require(n is not None, "Missing coordinate " + "/".join(options))
    return n


def grid(ds, expected):
    lat, lon = (
        coord(ds, ["lat", "latitude", "grid_yt"]),
        coord(ds, ["lon", "longitude", "grid_xt"]),
    )
    a, b = ds[lat], ds[lon]
    xy = []
    for v in (a, b):
        require(
            v.ndim == 1 and v.size > 1,
            "Need 1D geographic axes or paired column coordinates",
        )
        z = decode(v[:])
        u = unit(getattr(v, "units", ""))
        if u in ("rad", "radian", "radians"):
            z = np.rad2deg(z)
        else:
            require(
                u.startswith("degree") or u in ("degn", "dege"),
                f"Unknown angle units on {v.name}",
            )
        require(np.isfinite(z).all(), "Invalid coordinates")
        xy.append(z)
    a1, b1 = xy
    require(
        np.max(abs(a1)) <= 90 and np.max(abs(b1)) <= 360,
        "Out-of-range geographic coordinates",
    )
    if a.dimensions == b.dimensions:
        require(
            len(np.unique(np.c_[a1, b1 % 360], axis=0)) == len(a1),
            "Duplicate grid points",
        )
        dims = list(a.dimensions)
        shape = [a.size]
        x, y = a1, b1
        typ = "paired columns"
    else:
        require(
            len(np.unique(a1)) == a.size and len(np.unique(b1 % 360)) == b.size,
            "Duplicate grid coordinates",
        )
        dims = [a.dimensions[0], b.dimensions[0]]
        shape = [a.size, b.size]
        x, y = np.repeat(a1, b.size), np.tile(b1, a.size)
        typ = "rectilinear"
        if np.allclose(
            np.sort(a1),
            np.degrees(np.arcsin(np.polynomial.legendre.leggauss(a.size)[0])),
            atol=1e-4,
        ):
            typ = "Gaussian latitude"
    g = dict(
        type=typ,
        shape=shape,
        horizontal_dims=dims,
        latitude=lat,
        longitude=lon,
        ncols=len(x),
        latitude_range_deg=[float(x.min()), float(x.max())],
        longitude_range_deg=[float(y.min()), float(y.max())],
        coordinate_hash=key([a1.tolist(), b1.tolist()]),
    )
    return g, x, y


def numbered(ds, prefix, n=None):
    parts = sorted(
        (int(m.group(1)), name)
        for name in ds.variables
        if (m := re.fullmatch(re.escape(prefix) + r"_(\d+)", name, re.I))
    )
    if not parts:
        return []
    ids = [i for i, _ in parts]
    require(
        ids == list(range(ids[0], ids[0] + len(parts)))
        and ids[0] in (0, 1)
        and (not n or len(parts) == n),
        f"Need consecutive documented indices on {prefix}. Found {ids}",
    )
    return parts


def active(ds, t, g, m):
    lookup = names(ds)
    hd = g["horizontal_dims"]
    out = []
    index = None
    for f in ("T", "U", "V", m, "PS"):
        selected = []
        for alias in NAMES[f]:
            if f != "PS":
                nums = numbered(ds, alias, 8)
                if nums:
                    selected = [(i, k, None, None) for i, k in nums]
                    break
            if alias.lower() in lookup:
                k = lookup[alias.lower()]
                v = ds[k]
                if f == "PS":
                    selected = [(None, k, None, None)]
                else:
                    extra = [d for d in v.dimensions if d not in [t] + hd]
                    require(
                        len(extra) == 1 and len(ds.dimensions[extra[0]]) == 8,
                        f"{k} requires a documented 8-level selection, found {v.shape}",
                    )
                    selected = [(i, k, extra[0], i) for i in range(8)]
                break
        require(
            selected,
            f"Missing {f}. Check the moisture definition and field names in the header.",
        )
        if f != "PS":
            ids = [s[0] for s in selected]
            if index is None:
                index = ids
            require(index == ids, "Vertical index mismatch")
        for i, k, d, j in selected:
            v = ds[k]
            expected = [t] + hd + ([d] if d else [])
            require(
                sorted(v.dimensions) == sorted(expected),
                f"Unexpected dimensions {k} {v.dimensions}",
            )
            descr = (
                " ".join(str(getattr(v, a, "")) for a in ("long_name", "standard_name"))
                .lower()
                .replace("_", " ")
            )
            if f == "Q":
                require(
                    not re.search(
                        "total water|total moist|condensate|relative humidity|mixing ratio",
                        descr,
                    ),
                    f"{k} metadata are inconsistent with specific humidity",
                )
                require(
                    bool(
                        re.search(
                            r"specific humidity|water vapou?r|specific mass of water vapou?r",
                            descr,
                        )
                    )
                    or "specific_humidity" in k.lower(),
                    f"Ambiguous {k} humidity definition. Inspect long_name/standard_name.",
                )
            if f == "QT":
                require(
                    "total water" in descr
                    or "specific_total_water" in k.lower()
                    or "total_water_specific_humidity" in k.lower(),
                    f"Ambiguous total water definition for {k}",
                )
                require("water path" not in descr, "Column water is not layer water")
            a, b = conversion(f, getattr(v, "units", ""))
            out.append(
                dict(
                    field=f,
                    level=i,
                    variable=k,
                    axis=d,
                    index=j,
                    factor=a,
                    add=b,
                    units=UNITS[f],
                    feature=f + str(i) if i is not None else f,
                )
            )
    require(len(out) == 33, "State must be 33 dimensional")
    return out


def hybrid(ds, override=0.0):
    look = names(ds)

    def vals(n):
        parts = numbered(ds, n)
        if parts:
            vs = [ds[k] for _, k in parts]
            require(all(v.size == 1 for v in vs), "Expected scalar split coefficients")
            data = np.array([decode(v[...]).item() for v in vs])
            ids = [i for i, k in parts]
        elif n.lower() in look:
            vs = [ds[look[n.lower()]]]
            data = decode(vs[0][...]).reshape(-1)
            ids = list(range(len(data)))
        else:
            return None
        units = {unit(getattr(v, "units", "")) for v in vs}
        require(
            len(units) == 1 and np.isfinite(data).all(),
            f"Invalid hybrid coefficients {n}",
        )
        return data, units.pop(), ids

    source = None
    for u, v in (("ak", "bk"), ("hyai", "hybi"), ("hyam", "hybm")):
        a, b = vals(u), vals(v)
        if a is not None and b is not None:
            source = [u, v]
            break
    require(source, "Missing hybrid A/B coefficients")
    av, au, ids = a
    bv, bu, jds = b
    require(
        ids == jds and len(av) in (8, 9),
        "Need matching 8 center or 9 interface coefficients",
    )
    require(
        bu in ("", "1", "dimensionless", "unitless", "none")
        and bv.min() >= -1e-5
        and bv.max() <= 1.0001,
        "Check hybrid B",
    )
    p0 = None
    if "p0" in look:
        pv = ds[look["p0"]]
        p0 = decode(pv[...]).item() * conversion("PS", getattr(pv, "units", ""))[0]
    elif "P0" in ds.ncattrs() and "P0_units" in ds.ncattrs():
        p0 = float(ds.P0) * conversion("PS", ds.P0_units)[0]
    if p0 is not None and override:
        require(abs(override - p0) < 0.01, "Conflicting P0 values")
    ref = "file" if p0 is not None else ("explicit P0_PA" if override else "unused")
    p0 = p0 or override or None
    if au in ("1", "", "unitless", "dimensionless", "none"):
        require(
            np.max(abs(av)) < 2 and p0 is not None and 80000 < p0 < 120000,
            "Dimensionless A requires documented P0 in Pa. If A is pressure-valued, verify its units.",
        )
        ap = av * p0
        formula = "A * P0 + B * PS"
    else:
        ap = av * conversion("PS", au)[0]
        formula = "A_in_Pa + B * PS"
    return dict(
        source=source,
        indices=ids,
        A=av.tolist(),
        B=bv.tolist(),
        A_units=au,
        B_units=bu,
        A_pa=ap.tolist(),
        P0_pa=p0,
        P0_source=ref,
        formula=formula,
        location="interfaces" if len(ids) == 9 else "layer centers",
    )


def pressures(h, lo, hi):
    out = {}
    direction = None
    for name, ps in [("at_min_PS", lo), ("at_max_PS", hi)]:
        p = np.array(h["A_pa"]) + np.array(h["B"]) * ps
        delta = np.diff(p)
        require(
            np.isfinite(p).all()
            and (np.all(delta > 0) or np.all(delta < 0))
            and p.min() >= -0.1
            and p.max() <= ps + max(2.0, ps * 1e-4),
            "Inconsistent hybrid pressures or layer ordering",
        )
        if direction is None:
            direction = np.sign(delta[0])
        require(direction == np.sign(delta[0]), "Hybrid levels change order")
        if h["location"] == "interfaces":
            require(
                abs(p.max() - ps) < max(2.0, ps * 1e-4),
                "Surface interface does not equal PS",
            )
        out[name] = {"PS_pa": ps, "pressure_pa": p.tolist()}
    return out


def read_block(ds, spec, g, t, first, last):
    hd = g["horizontal_dims"]
    fields = []
    for f in spec:
        idx = {t: slice(first, last)}
        if f["axis"] is not None:
            idx[f["axis"]] = f["index"]
        v = ds[f["variable"]].isel(idx).transpose(t, *hd)
        x = np.asarray(v.values, dtype="f4").reshape(last - first, -1)
        fields.append(x * np.float32(f["factor"]) + np.float32(f["add"]))
    return np.stack(fields, axis=2)


def open_x(path):
    return xr.open_dataset(
        path, engine="netcdf4", decode_times=False, mask_and_scale=True, cache=False
    )


def quality(x):
    ok = np.isfinite(x)
    ok[:, :, :8] &= x[:, :, :8] > 0
    ok[:, :, 24:32] &= (x[:, :, 24:32] >= 0) & (x[:, :, 24:32] < 1)
    ok[:, :, 32] &= (x[:, :, 32] > 0) & (x[:, :, 32] < 150000)
    return ok
