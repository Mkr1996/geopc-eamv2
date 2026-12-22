"""Small shared I/O routines. No synthetic or fallback data source."""

from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

DATASET = "e3sm-v2-climsst-180x360-gaussian"
DISK = Path("/global/cfs/cdirs/m4492/gsharing") / DATASET
HPSS = "/home/projects/e3sm/www/AI_training_data/" + DATASET
HERE = Path(__file__).resolve().parent
DOCS = "https://docs.e3sm.org/e3sm_data_docs/_build/html/AITraining/simulation_data/simulation_table.html"
DEV = json.loads((HERE / "dev_reference.json").read_text())
K, RADIUS, GAP, EPS = (
    DEV["config"][k] for k in ("K", "anchor_radius_km", "gap_steps", "eps_q")
)
FRACTIONS = DEV["config"]["fractions"]
BLOCK = DEV["config"]["window_steps"]
GEOMETRIES = ("distributed", "clustered", "random")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file):
    sha = hashlib.sha256()
    with open(file, "rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            sha.update(buf)
    return sha.hexdigest()


def key(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()


def atomic(path, write, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False)
    try:
        with tmp as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def save(path, obj):
    atomic(
        path,
        lambda f: json.dump(
            obj, f, sort_keys=True, indent=2, allow_nan=False, default=str
        ),
    )


def read(path):
    return json.loads(Path(path).read_text())


def csvout(path, columns, rows):
    def write(f):
        writer = csv.DictWriter(
            f, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    atomic(path, write)


def npz(path, **arrays):
    import numpy as np

    atomic(path, lambda f: np.savez(f, **arrays), "wb")


def layout(base):
    for sub in (
        "config inventory raw_index preprocessed regional_blocks samples models "
        "checkpoints predictions metrics logs"
    ).split():
        (base / sub).mkdir(parents=True, exist_ok=True)


def config():
    period = os.getenv("PERIOD", "30d")
    require(
        period in ("30d", "1y", "5y", "10y", "20y"), "Choose 30d, 1y, 5y, 10y or 20y"
    )
    year = os.getenv("START_YEAR", "auto")
    require(
        year == "auto" or re.fullmatch(r"\d{1,4}", year),
        "START_YEAR should be a model year",
    )
    moisture = os.getenv("MOISTURE", "Q")
    require(moisture in ("Q", "QT"), "MOISTURE must be Q or QT")
    p0 = float(os.getenv("P0_PA", "0"))
    require(p0 == 0 or 80000 < p0 < 120000, "Check P0_PA in Pa")
    return dict(
        period=period,
        start_year=year,
        moisture=moisture,
        p0_pa=p0,
        root=str(Path(os.getenv("EAM_ROOT", str(DISK))).resolve()),
        member_pattern=os.getenv("MEMBER_REGEX", ""),
        dataset=DATASET,
        source_doc=DOCS,
        archive=HPSS,
        expected_grid=[180, 360],
        pilot_kind="existing EAMv2 F2010 simulation, postprocessed",
        gap_steps=GAP,
        block_steps=BLOCK,
        log_eps_kgkg=EPS,
    )


def work():
    require(
        os.getenv("NERSC_HOST") == "perlmutter" and os.getenv("PSCRATCH"),
        "This command runs only in a Perlmutter session with PSCRATCH defined",
    )
    c = config()
    base = (
        Path(os.environ["PSCRATCH"])
        / "geopc-e3sm"
        / (
            c["period"]
            + "-"
            + c["moisture"]
            + "-"
            + str(c["start_year"])
            + "-"
            + key(c)[:8]
        )
    )
    layout(base)
    return base, c


def stamps(p):
    s = Path(p).stat()
    return [s.st_size, s.st_mtime_ns]


def verify_inventory(base, c):
    path = base / "inventory/e3sm_metadata.json"
    doc = read(path)
    require(
        doc.get("status") == "PASS" and doc["config"] == c,
        "Inventory did not pass for this configuration",
    )
    require(
        digest(base / "raw_index/archive_contents") == doc["manifest_sha256"],
        "Manifest changed",
    )
    require(
        digest(base / "inventory/grid.npz") == doc["grid_sha256"], "Grid file changed"
    )
    require(
        digest(base / "inventory/records.csv") == doc["records_sha256"], "Index changed"
    )
    for s in doc["selection"]:
        require(
            stamps(s["path"]) == s["stamp"],
            f"NetCDF changed, repeat inventory {s['path']}",
        )
    return doc
