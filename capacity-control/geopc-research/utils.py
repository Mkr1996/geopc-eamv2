"""File formats and transactional writes shared by scientific and systems runs."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

GEOMETRIES = ("distributed", "clustered", "random")
FRACTIONS = (0.02, 0.005, 0.001)
K = 4
RADIUS = 3000.0
ORDER = [f"{name}{j}" for name in ("T", "U", "V", "QT") for j in range(8)] + ["PS"]
HERE = Path(__file__).resolve().parent


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(2**22), b""):
            h.update(chunk)
    return h.hexdigest()


def key(o):
    return hashlib.sha256(
        json.dumps(o, sort_keys=True, default=str).encode()
    ).hexdigest()


def version():
    modules = (
        "utils",
        "data",
        "baselines",
        "checks",
        "circuit",
        "geometry",
        "training",
        "experiment",
        "scoring",
    )
    return key({name: sha(HERE / (name + ".py")) for name in modules})


def read(p):
    return Path(p).read_text(encoding="utf8")


def load(p):
    return json.loads(read(p))


def atomic(p, fn, binary=False):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w", dir=p.parent, delete=False
    )
    try:
        with f:
            fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, p)
    finally:
        Path(f.name).unlink(missing_ok=True)


def save(p, obj):
    atomic(
        p,
        lambda f: json.dump(
            obj, f, sort_keys=True, indent=2, allow_nan=False, default=str
        ),
    )


def writecsv(p, rows):
    def write(f):
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)

    if rows:
        atomic(p, write)


def arrays(p, **kw):
    atomic(p, lambda f: np.savez(f, **kw), True)


def unpack(p):
    with np.load(p, allow_pickle=False) as a:
        return dict(a)


def merge(parts):
    return {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}


def select(data, ids):
    return {k: v[ids] for k, v in data.items()}


def valid(p, token):
    side = Path(str(p) + ".check")
    if not (p.is_file() and side.is_file()):
        return False
    try:
        doc = load(side)
        return doc["token"] == token and doc["sha"] == sha(p)
    except (OSError, KeyError, ValueError):
        return False


def commit(p, token):
    save(str(p) + ".check", dict(sha=sha(p), token=token))


def beneath(base, rel):
    dest = (base / rel).resolve()
    require(dest.is_relative_to(base.resolve()), "Manifest path escapes root")
    return dest
