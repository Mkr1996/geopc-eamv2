"""Lightweight, read-only discovery. Only path names and public dataset metadata go into the report."""

from __future__ import annotations
import os
from pathlib import Path
import re
import subprocess
import shutil
import sys
import tarfile
import zipfile
import time
from common import work, save, require
import locate

HINT = re.compile(
    r"geo[_-]?pc|geo[_-]?leaf|probabilistic[_-]?circuit|mem[_-]?scale|(^|/)pc[_-]?value|width_ablation",
    re.I,
)
STRONG = re.compile(
    rb"\b(?:GeoPC|geopc_geoleaf|geo_leaves|pc_value|anchor_radius_km|slot_dropout|MemScaleKV)\b",
    re.I,
)
SKIP = {
    ".git",
    ".cache",
    ".local",
    ".conda",
    "env",
    "envs",
    "__pycache__",
    "venv",
    ".venv",
    "site-packages",
    "lib64",
    "node_modules",
    "bld",
    "build",
    "spack",
    ".ssh",
    ".gnupg",
    "anaconda3",
    "miniconda3",
    "miniforge3",
    "cime",
    ".config",
    "geopc-e3sm",
    "geopc-pm",
    "checkpoints",
    "lost+found",
    ".snapshots",
    ".Trash",
    ".purge",
}


def archive_info(p):
    matches = []
    if p.name.lower().endswith(".zip"):
        with zipfile.ZipFile(p) as z:
            for entry in z.infolist()[:6000]:
                name = entry.filename
                if name.lower().endswith(
                    (".py", ".ipynb", ".sh", ".sbatch", ".toml", ".md")
                ):
                    if HINT.search(name) or HINT.search(p.name):
                        matches.append(name)
                    elif (
                        name.lower().endswith(".py")
                        and entry.file_size < 262144
                        and not entry.flag_bits & 1
                    ):
                        with z.open(entry) as f:
                            if STRONG.search(f.read(262144)):
                                matches.append(name)
                if len(matches) >= 12:
                    break
    elif HINT.search(p.name):
        with tarfile.open(p, mode="r|*") as tar:
            for i, info in enumerate(tar):
                if i > 1500 or tar.offset > 24 * 2**20:
                    break
                if info.isfile() and info.name.endswith(
                    (".py", ".sh", ".md", ".sbatch")
                ):
                    matches.append(info.name)
                if len(matches) >= 12:
                    break
    return matches


def roots(project):
    home = Path.home()
    scratch = Path(os.environ["PSCRATCH"])
    yield home, 7
    yield scratch, 7
    cfs = Path("/global/cfs/cdirs") / project
    yield cfs / os.environ["USER"], 6
    if cfs.is_dir():
        try:
            for p in cfs.iterdir():
                if HINT.search(p.name) and p.is_dir() and not p.is_symlink():
                    yield p, 5
        except PermissionError:
            pass
    if os.getenv("CODE_ROOT"):
        yield Path(os.environ["CODE_ROOT"]).resolve(), 9


def branch_hits(paths):
    if not shutil.which("git"):
        return []
    matches = []
    end = time.monotonic() + 20
    for root in sorted(set(paths), key=lambda p: not HINT.search(p))[:20]:
        if time.monotonic() > end:
            break

        def git(*args):
            return subprocess.run(
                ["git", "--no-optional-locks", "-C", root, *args],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=4,
                env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0"),
            ).stdout

        try:
            refs = git(
                "for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes"
            ).splitlines()
            for ref in sorted(refs, key=lambda p: not HINT.search(p))[:24]:
                if time.monotonic() > end:
                    break
                if re.search("geo[_-]?pc|geo[_-]?leaf", ref, re.I):
                    matches.append({"repo": root, "ref": ref})
                data = git("ls-tree", "-r", "--name-only", ref)
                names = [
                    n
                    for n in data.splitlines()
                    if re.search(
                        "geo[_-]?pc|geo[_-]?leaf|pc_value|width_ablation", n, re.I
                    )
                ]
                if names:
                    matches.append({"repo": root, "ref": ref, "paths": names[:8]})
        except (OSError, UnicodeError, subprocess.TimeoutExpired):
            continue
    return matches


def find_sources(project):
    matches = []
    repositories = []
    truncated = []
    for root, depth in roots(project):
        if not root.is_dir():
            continue
        limit = time.monotonic() + 12
        total = 0
        sniff = 0
        countzip = 0
        for folder, dirs, files in os.walk(root):
            d = Path(folder)
            if total > 24000 or time.monotonic() > limit:
                truncated.append(str(root))
                break
            total += len(files) + len(dirs)
            if ".git" in dirs and len(d.relative_to(root).parts) < 5:
                repositories.append(str(d))
            dirs[:] = sorted(
                [n for n in dirs if n not in SKIP and not n.startswith(".")],
                key=lambda s: (not bool(HINT.search(s)), s.lower()),
            )
            if len(d.relative_to(root).parts) >= depth:
                dirs[:] = []
            for n in dirs:
                if HINT.search(n):
                    matches.append({"directory": str(d / n)})
            for n in sorted(files, key=lambda s: not bool(HINT.search(s))):
                if n.startswith("."):
                    continue
                p = d / n
                archive = n.lower().endswith((".zip", ".tar.gz", ".tgz", ".tar"))
                code = n.lower().endswith((".py", ".sbatch", ".sh", ".toml", ".ipynb"))
                if not (archive or code or HINT.search(n)):
                    continue
                try:
                    if p.is_symlink() or not p.is_file():
                        continue
                    size = p.stat().st_size
                    if archive and countzip < 35 and size < 32 * 2**20:
                        countzip += 1
                        hits = archive_info(p)
                        if hits:
                            matches.append(
                                {"archive_with_code": str(p), "samples": hits}
                            )
                            continue
                    if (
                        code
                        and size < 512 * 1024
                        and sniff < 450
                        and (len(d.relative_to(root).parts) < 3 or HINT.search(str(d)))
                    ):
                        sniff += 1
                        matches_in_file = sorted(
                            set(
                                s.decode(errors="replace")
                                for s in STRONG.findall(p.read_bytes())
                            )
                        )
                        if matches_in_file:
                            matches.append(
                                {"code": str(p), "matched_names": matches_in_file}
                            )
                            continue
                    if HINT.search(n) and (
                        archive or code or n.endswith((".pt", ".pth", ".patch"))
                    ):
                        matches.append({"name_match": str(p)})
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    tarfile.TarError,
                    zipfile.BadZipFile,
                    EOFError,
                ):
                    continue
    matches.sort(
        key=lambda v: (
            "code" not in v and "archive_with_code" not in v,
            "geo" not in str(v).lower(),
        )
    )
    return {
        "git_hits": branch_hits(repositories),
        "candidates": matches[:100],
        "repositories": [p for p in repositories if HINT.search(p)][:25],
        "bounded_search": True,
        "limit_reached": truncated,
    }


def inspect(b, c):
    import netCDF4
    import fields
    from inventory import header, humidity_evidence

    raw = b / "raw_index"
    hits = locate.match(b, c)
    evidence = []
    # Read at most three candidate headers, never full fields.
    for row in hits[:3]:
        meta, dates = header(row)
        sample = dict(
            member=row["member"],
            path=row["path"],
            archive=row["archive"],
            dimensions=meta["dimensions"],
            time_start=meta.get("time_start"),
            time_end=meta.get("time_end"),
            variables=list(meta["variables"]),
            moisture=humidity_evidence(meta),
            checks={},
        )
        evidence.append(sample)
        with netCDF4.Dataset(row["path"]) as ds:
            for label, fn in (
                ("grid", lambda: fields.grid(ds, c["expected_grid"])[0]),
                ("hybrid", lambda: fields.hybrid(ds, c["p0_pa"])),
                ("Q", lambda: fields.active(ds, "time", fields.grid(ds, None)[0], "Q")),
                (
                    "QT",
                    lambda: fields.active(ds, "time", fields.grid(ds, None)[0], "QT"),
                ),
            ):
                try:
                    val = fn()
                    sample["checks"][label] = (
                        [v["variable"] for v in val[24:32]]
                        if label in ("Q", "QT")
                        else val
                    )
                except Exception as err:
                    sample["checks"][label] = str(err)
        if (
            dates
            and "grid" in sample["checks"]
            and isinstance(sample["checks"]["grid"], dict)
        ):
            break
    save(raw / "schema_probe.json", evidence)
    v = evidence[-1]
    print("First diagnostic header only. No training clearance.")
    print("member", v["member"], v["dimensions"], v["time_start"], v["time_end"])
    print("Q lookup", v["checks"]["Q"])
    print("QT lookup", v["checks"]["QT"])
    print("moisture names", list(v["moisture"])[:35])
    for n, a in list(v["moisture"].items())[:3]:
        print(
            n,
            " ".join(
                str(a.get(k, ""))
                for k in ("long_name", "standard_name", "units", "dimensions")
            ),
        )
    print("hybrid", v["checks"]["hybrid"])
    return evidence


if __name__ == "__main__":
    b, c = work()
    project = os.getenv("ACCOUNT", "m5289")
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", project), "Invalid ACCOUNT")
    print("Run directory", b)
    sources = find_sources(project)
    save(b / "raw_index/source_candidates.json", sources)
    print("Git tree matches", sources["git_hits"][:8])
    print("Code candidates", len(sources["candidates"]))
    for item in sources["candidates"][:15]:
        print(str(item)[:300])
    store = Path.home() / "memscale-e3sm" / "memscale_e3sm" / "store.py"
    if store.is_file():
        import ast

        body = ast.parse(store.read_text()).body
        methods = {
            n.name: [i.name for i in n.body if isinstance(i, ast.FunctionDef)]
            for n in body
            if isinstance(n, ast.ClassDef)
        }
        save(
            b / "raw_index/memscale_signatures.json",
            dict(path=str(store), classes=methods),
        )
        print("MemScale store classes", methods)
    if sources["limit_reached"]:
        print("Bounded search ended early under", sources["limit_reached"])
    try:
        locate.resolve(b, c)
        inspect(b, c)
    except Exception as e:
        save(b / "raw_index/discovery_error.json", {"error": str(e), "config": c})
        print("Discovery blocked", str(e))
        print(
            "Check raw_index for source_candidates.json, hpss_listing.txt or members.csv"
        )
        sys.exit(2)
