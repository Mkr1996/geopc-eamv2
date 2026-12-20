"""Tiny artificial NetCDF fixtures for software tests only. No model training or skill estimates."""

from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import io
import os
import zipfile
import numpy as np
import netCDF4
import common as c
import balance
import fields
import inventory
import locate
import prepare
import probe


def write_nc(
    path,
    offset=0,
    steps=120,
    water="specific_total_water",
    gap=False,
    empty=False,
    nlat=9,
    nlon=18,
):
    with netCDF4.Dataset(path, "w") as ds:
        for k, n in [("time", steps), ("lat", nlat), ("lon", nlon)]:
            ds.createDimension(k, n)
        for name, values, units in [
            ("lat", np.linspace(-80, 80, nlat), "degrees_north"),
            ("lon", np.arange(nlon) * 360 / nlon, "degrees_east"),
            (
                "time",
                (np.arange(steps) + offset) * 6.0,
                "hours since 0012-01-01 00:00:00",
            ),
        ]:
            v = ds.createVariable(name, "f8", (name,))
            v.units = units
            v[:] = values
        ds["time"].calendar = "noleap"
        if gap:
            ds["time"][-1] = steps * 6
        for i in range(9):
            for prefix, u, value in (
                ("ak", "Pa", 100 * (1 - i / 8)),
                ("bk", "", i / 8),
            ):
                v = ds.createVariable(f"{prefix}_{i}", "f4", ())
                v.units = u
                v[...] = value
        for n, u, baseline in (
            ("PS", "Pa", 95000.0),
            ("T", "K", 250.0),
            ("U", "m/s", 5.0),
            ("V", "m/s", 3.0),
            (water, "kg/kg", 0.001),
        ):
            for i in range(1 if n == "PS" else 8):
                k = f"{n}_{i}" if n != "PS" else n
                v = ds.createVariable(
                    k, "f4", ("time", "lat", "lon"), fill_value=np.float32(np.nan)
                )
                v.units = u
                if n == "Q":
                    v.long_name = "Specific humidity"
                if n == "specific_total_water":
                    v.long_name = "specific total water level-" + str(i)
                v[:] = baseline * (
                    1
                    + np.arange(offset, offset + steps)[:, None, None] / 10000
                    + np.arange(nlon)[None, None, :] / 1000
                )
        ds[water + "_0"][0, 0, 0] = 0.0
        ds[water + "_0"][1, 1, 1] = -0.1
        if empty:
            ds["V_0"][1, :, :] = np.nan


class Pilot(TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)
        self.base = self.tmp / "out"
        c.layout(self.base)
        self.root = self.tmp / "input"
        self.root.mkdir()
        self.cfg = c.config() | dict(
            expected_grid=None,
            root=str(self.root),
            moisture="QT",
            period="30d",
            start_year="12",
            p0_pa=0,
            member_pattern="",
        )
        self.path = self.root / "0012010100.nc"
        self.stream = io.StringIO()

    def index(self):
        m = self.base / "raw_index" / "archive_contents"
        m.write_text(
            "".join(
                f"000000.tar|{f.name}|{f.stat().st_size}\n"
                for f in self.root.glob("*.nc")
            )
        )
        c.save(
            m.parent / "manifest.json",
            dict(source="software fixture", sha256=c.digest(m)),
        )

    def run_inventory(self, **kwargs):
        write_nc(self.path, **kwargs)
        self.index()
        with redirect_stdout(self.stream):
            inventory.run(self.base, self.cfg)
        return c.verify_inventory(self.base, self.cfg)

    def test_gate_and_prepare(self):
        d = self.run_inventory()
        self.assertEqual(d["grid"]["ncols"], 162)
        self.assertEqual(
            d["split_counts"], dict(train=84, gap=16, validation=10, test=10)
        )
        self.assertEqual(d["min_complete_columns"], 161)
        self.assertEqual(d["vertical"]["formula"], "A_in_Pa + B * PS")
        self.assertEqual(len(d["feature_order"]), 33)
        self.assertEqual(d["feature_order"][24], "QT0")
        with redirect_stdout(self.stream):
            prepare.run(self.base, self.cfg)
            doc, p = prepare.verified(self.base, self.cfg)
            first = self.base / p["blocks"][0]["path"]
            with np.load(first) as arr:
                self.assertTrue(np.isfinite(arr["state"][0]).all())
                self.assertEqual(arr["valid"][1].sum(), 161)
                self.assertEqual(arr["state"].shape, (28, 162, 33))
            self.assertEqual(p["normalization"]["n_train_columns"], 84 * 162 - 1)
            self.assertAlmostEqual(
                p["normalization"]["mean"][0],
                (
                    250 * (1 + 41.5 / 10000 + 8.5 / 1000) * 84 * 162
                    - 250 * (1 + 0.0001 + 0.001)
                )
                / (84 * 162 - 1),
                places=4,
            )
            old = first.stat().st_mtime_ns
            prepare.run(self.base, self.cfg)
            self.assertEqual(first.stat().st_mtime_ns, old)
            first.write_text("bad block")
            prepare.run(self.base, self.cfg)
            self.assertEqual(c.digest(first), p["blocks"][0]["sha256"])
        os.utime(self.path, (1, 1))
        with self.assertRaisesRegex(ValueError, "NetCDF changed"):
            c.verify_inventory(self.base, self.cfg)

    def test_vapor_different_quantity(self):
        self.cfg["moisture"] = "Q"
        with self.assertRaisesRegex(ValueError, "Missing Q"):
            self.run_inventory()
        meta = c.read(self.base / "inventory/e3sm_metadata.json")
        self.assertEqual(meta["status"], "BLOCKED")
        self.assertTrue(meta["humidity_evidence"])
        with self.assertRaises(ValueError):
            prepare.run(self.base, self.cfg)

    def test_vapor_present(self):
        self.cfg["moisture"] = "Q"
        self.assertEqual(self.run_inventory(water="Q")["feature_order"][24], "Q0")

    def test_gap(self):
        with self.assertRaisesRegex(ValueError, "time|period"):
            self.run_inventory(gap=True)

    def test_no_complete_profile(self):
        with self.assertRaisesRegex(ValueError, "Missing usable"):
            self.run_inventory(empty=True)

    def test_size(self):
        self.path.write_text("bad data")
        self.index()
        self.path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "unique NetCDF"):
            locate.match(self.base, self.cfg)

    def test_cross_file(self):
        write_nc(self.path, steps=60)
        write_nc(self.root / "0012020100.nc", offset=60, steps=60)
        self.index()
        with redirect_stdout(self.stream):
            inventory.run(self.base, self.cfg)
        self.assertEqual(len(c.verify_inventory(self.base, self.cfg)["selection"]), 2)

    def test_manifest(self):
        self.assertEqual(
            locate.members("000000.tar|0012010100.nc|1608177314\n"),
            [("0012010100.nc", "000000.tar")],
        )
        with self.assertRaises(ValueError):
            locate.members("000000.tar|../bad.nc|3")

    def test_count(self):
        self.assertEqual(
            [int(np.floor(180 * 360 * f + 0.5)) for f in c.FRACTIONS], [1296, 324, 65]
        )
        self.assertEqual(fields.conversion("Q", "g kg^-1"), (0.001, 0))
        with self.assertRaises(ValueError):
            fields.conversion("PS", "K")

    def test_iris(self):
        report = "Project Charged(user) Allocated(user) Charged Allocated\nm5289 12.3 176.8 89.7 176.8"
        balance.check(report, "m5289", 30)
        with self.assertRaises(ValueError):
            balance.check(report, "m5289", 6000)

    def test_archive(self):
        z = self.tmp / "unnamed.zip"
        with zipfile.ZipFile(z, "w") as zz:
            zz.writestr("app/train.py", "anchor_radius_km = 3000")
        self.assertEqual(probe.archive_info(z), ["app/train.py"])

    def test_exact_grid_and_model_year(self):
        import cftime
        import datetime as dt

        ak = [
            10.0,
            4943.6943359375,
            13913.1181640625,
            16254.5029296875,
            12435.2822265625,
            8945.939453125,
            5115.01806640625,
            2027.53564453125,
            0.0,
        ]
        bk = [
            0.0,
            0.0,
            0.0,
            0.10464293509721756,
            0.3115214407444,
            0.5005311369895935,
            0.7080433964729309,
            0.875285267829895,
            1.0,
        ]
        p = fields.pressures(
            dict(A_pa=ak, B=bk, location="interfaces"), 49000.0, 102000.0
        )
        self.assertEqual(p["at_min_PS"]["pressure_pa"][-1], 49000.0)
        first = cftime.num2date(
            96354, "hours since 0001-01-01T06:00:00.000000", calendar="noleap"
        )
        idx = [(first + i * dt.timedelta(hours=6), 0, i) for i in range(1460)]
        self.assertEqual(len(inventory.choose(idx, self.cfg | dict(period="1y"))), 1460)
        self.assertEqual(
            np.unique(inventory.split(1460), return_counts=True)[1].tolist(),
            [16, 211, 1022, 211],
        )
        with netCDF4.Dataset(self.path, "w") as ds:
            for n, values, u in [
                (
                    "lat",
                    np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(180)[0])),
                    "degrees_north",
                ),
                ("lon", np.arange(360) + 0.5, "degrees_east"),
            ]:
                ds.createDimension(n, len(values))
                v = ds.createVariable(n, "f8", (n,))
                v.units = u
                v[:] = values
            g, x, y = fields.grid(ds, None)
            self.assertEqual(g["type"], "Gaussian latitude")
            self.assertEqual(g["ncols"], 64800)
            np.testing.assert_allclose(
                np.unique(x)[:3], [-89.23664167, -88.24777411, -87.25306675]
            )

    def test_masks_geometry(self):
        import samples as s
        import scipy.spatial as sp

        lon = np.tile(np.arange(360) + 0.5, 180)
        lat = np.repeat(
            np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(180)[0])), 360
        )
        p = s.xyz(lat, lon)
        v = np.ones(len(p), bool)
        v[5] = False
        tree = sp.cKDTree(p[v])
        pool = np.arange(len(p))
        for kind in range(3):
            for fi, count in enumerate((1296, 324, 65)):
                a, t, ids, geo = s.frame(p, lon, v, pool, kind, fi, 10, 0, 7, tree)
                self.assertEqual(len(np.unique(a)), count)
                self.assertNotIn(5, a)
                self.assertFalse(np.isin(t, a).any())
                self.assertTrue(np.isin(ids[ids >= 0], a).all())
                for j, r in enumerate(t):
                    distance = np.arccos(np.clip(p[a] @ p[r], -1, 1)) * s.EARTH
                    expected = np.sort(distance[distance <= c.RADIUS])[:4]
                    np.testing.assert_allclose(
                        geo[j, ids[j] >= 0, 0], expected, atol=0.002
                    )
                again = s.frame(p, lon, v, pool, kind, fi, 10, 0, 7, tree)
                np.testing.assert_array_equal(again[0], a)

    def test_missing_anchor_slots(self):
        import samples as s

        lon = np.array([179.0, -179.0, 0.0])
        p = s.xyz(np.zeros(3), lon)
        a, g = s.nearest(p, lon, np.array([0, 2]), np.array([0, 1]))
        np.testing.assert_array_equal(a, [[1, -1, -1, -1], [-1, -1, -1, -1]])
        self.assertAlmostEqual(g[0, 0, 0], 222.39, places=2)
        self.assertTrue((g[1] == 0).all())

    def test_workflow_restart(self):
        import pilot

        write_nc(self.path, steps=120, nlat=18, nlon=36)
        self.index()
        with redirect_stdout(self.stream):
            a = pilot.run(self.base, self.cfg, 8, 2)
            b = pilot.run(self.base, self.cfg, 8, 2)
        self.assertEqual(a["status"], "COMPLETE")
        self.assertEqual(a["phases"]["30d"]["masks"], b["phases"]["30d"]["masks"])
        self.assertFalse(b["training_started"])
        masks = c.read(self.base / b["phases"]["30d"]["masks"])
        self.assertEqual(len(masks["blocks"]), 4)
        self.assertTrue(all("test" not in m["id"] for m in masks["blocks"]))
        with zipfile.ZipFile(next(self.base.glob("geopc-report-*.zip"))) as z:
            self.assertEqual(z.testzip(), None)
            self.assertIn("inventory/e3sm_metadata.json", z.namelist())
            self.assertFalse(any(s.endswith(".npz") for s in z.namelist()))

    def test_two_stage(self):
        import pilot

        write_nc(self.path, steps=1460, nlat=18, nlon=36)
        self.index()
        with redirect_stdout(self.stream):
            a = pilot.run(self.base, self.cfg | dict(period="1y"), 8, 1)
        self.assertEqual(a["phases"]["1y"]["records"], 1460)
        self.assertEqual(a["phases"]["30d"]["records"], 120)
        self.assertEqual(a["phases"]["1y"]["prepared_blocks"], 53)
