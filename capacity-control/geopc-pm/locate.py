"""Resolve the published manifest on a login node. Never fetch a tar automatically."""

from pathlib import Path, PurePosixPath
import os
import re
import shutil
import subprocess
import sys
import tempfile
from common import HPSS, DATASET, work, require, atomic, save, digest, csvout

TOKEN = re.compile(
    r"(?<![\w.-])([a-zA-Z0-9_./+=@~-]+?\.(?:tar(?:\.gz)?|tgz|nc4?|cdf))(?=$|[\s:|,;'\")\]}])",
    re.I,
)
MNAME = re.compile(r"archive_contents(?:[._-][A-Za-z0-9._-]+)?$")


def members(text):
    current = ""
    found = {}
    for line in text.splitlines():
        tokens = TOKEN.findall(line)
        tar = [t for t in tokens if re.search(r"\.(tar(\.gz)?|tgz)$", t, re.I)]
        if len(tar) == 1:
            current = tar[0]
        for item in tokens:
            if item in tar:
                continue
            p = PurePosixPath(item)
            require(".." not in p.parts, "Unsafe path in manifest")
            # Absolute original paths are labels only. The disk scan determines actual paths.
            found.setdefault(item, set()).add(current)
    require(
        found,
        "No NetCDF member names parsed. Inspect raw_index/archive_contents and adjust parser.",
    )
    return [(n, "|".join(sorted(v))) for n, v in sorted(found.items())]


def on_disk(root, entries, pattern=""):
    from collections import defaultdict

    require(
        root.is_dir() and os.access(root, os.R_OK | os.X_OK),
        f"No readable disk copy at {root}. Stage selected HPSS members or set EAM_ROOT.",
    )
    require(len(root.resolve().parts) >= 3, "Point EAM_ROOT at a dataset directory")
    by_name = defaultdict(list)
    for directory, subdirs, names in os.walk(root):
        for name in names:
            if name.lower().endswith((".nc", ".nc4", ".cdf")):
                by_name[name].append(Path(directory) / name)
    rows = []
    for member, archive in entries:
        rel = PurePosixPath(member)
        choices = by_name[rel.name]
        if len(choices) > 1:

            def score(p):
                n = 0
                for a, b in zip(
                    reversed(p.relative_to(root).parts), reversed(rel.parts)
                ):
                    if a != b:
                        break
                    n += 1
                return n

            best = max(map(score, choices))
            choices = [p for p in choices if score(p) == best]
        state = (
            "matched"
            if len(choices) == 1
            else ("absent" if not choices else "ambiguous")
        )
        if pattern and not re.search(pattern, member):
            state = "filtered"
        p = choices[0] if state == "matched" else None
        rows.append(
            dict(
                member=member,
                archive=archive,
                path=str(p) if p else "",
                bytes=p.stat().st_size if p else "",
                status=state,
            )
        )
    seen = {}
    for row in rows:
        if row["status"] == "matched":
            p = row["path"]
            if p in seen:
                row["status"] = seen[p]["status"] = "ambiguous"
            seen[p] = row
    return rows


def fetch(base, c):
    raw = base / "raw_index"
    dest = raw / "archive_contents"
    override = os.getenv("EAM_MANIFEST")
    existing = base.parent / "raw_index" / "archive_contents.txt"
    if (
        not override
        and existing.is_file()
        and existing.stat().st_size
        and not os.getenv("REFRESH")
    ):
        override = str(existing)
    root = Path(c["root"])
    if override:
        selected = Path(override).resolve()
        origin = str(selected)
        content = selected.read_bytes()
    elif (
        dest.exists() and (raw / "manifest.json").exists() and not os.getenv("REFRESH")
    ):
        from common import read

        prior = read(raw / "manifest.json")
        require(
            digest(dest) == prior["sha256"],
            "Cached manifest changed. Run with REFRESH=1",
        )
        return prior
    else:
        disk = [
            p
            for pat in ("archive_contents*", "*/archive_contents*")
            for p in root.glob(pat)
            if p.is_file() and MNAME.fullmatch(p.name)
        ]
        if len(disk) == 1:
            origin = str(disk[0])
            content = disk[0].read_bytes()
        elif len(disk) > 1:
            raise ValueError(
                f"Multiple manifests. Set EAM_MANIFEST explicitly. Candidates {disk[:6]}"
            )
        else:
            require(
                shutil.which("hsi"), "Need EAM_MANIFEST or the Perlmutter hsi client"
            )
            result = subprocess.run(
                ["hsi", "-q", "ls", "-1", HPSS + "/"],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=180,
            )
            (raw / "hpss_listing.txt").write_text(result.stdout)
            names = {
                Path(w).name
                for w in result.stdout.split()
                if MNAME.fullmatch(Path(w).name)
            }
            require(
                result.returncode == 0 and len(names) == 1,
                "No unique HPSS manifest. See raw_index/hpss_listing.txt or set EAM_MANIFEST.",
            )
            origin = HPSS + "/" + names.pop()
            with tempfile.TemporaryDirectory(dir=raw) as tmp:
                dst = Path(tmp) / "manifest.txt"
                subprocess.run(
                    ["hsi", "-q", "get", str(dst), ":", origin], check=True, timeout=600
                )
                content = dst.read_bytes()
    atomic(dest, lambda f: f.write(content), "wb")
    about = dict(source=origin, sha256=digest(dest), dataset=DATASET)
    save(raw / "manifest.json", about)
    return about


def resolve(base, c):
    info = fetch(base, c)
    raw = base / "raw_index"
    entries = members((raw / "archive_contents").read_text())
    csvout(
        raw / "members.csv",
        ["member", "archive"],
        [dict(member=n, archive=t) for n, t in entries],
    )
    print(f"Manifest {info['source']} contains {len(entries)} NetCDF member names")
    return entries


def match(base, c):
    raw = base / "raw_index"
    entries = members((raw / "archive_contents").read_text())
    rows = on_disk(Path(c["root"]), entries, c["member_pattern"])
    sizes = {}
    for line in (raw / "archive_contents").read_text().splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) == 3 and parts[2].isdigit():
            sizes[parts[1]] = int(parts[2])
    for row in rows:
        row["manifest_bytes"] = sizes.get(row["member"])
        if (
            row["status"] == "matched"
            and row["manifest_bytes"] is not None
            and row["manifest_bytes"] != row["bytes"]
        ):
            row["status"] = "size_mismatch"
    csvout(
        raw / "manifest_map.csv",
        ["member", "archive", "status", "path", "bytes", "manifest_bytes"],
        rows,
    )
    hits = [r for r in rows if r["status"] == "matched"]
    print(f"Matched {len(hits)} of {len(entries)} members to disk")
    require(
        hits,
        "No unique NetCDF match. Inspect raw_index/manifest_map.csv and stage only the needed members.",
    )
    return hits


if __name__ == "__main__":
    b, c = work()
    if "path" in sys.argv:
        print(b)
    else:
        print("Run directory", b)
        try:
            resolve(b, c)
        except Exception as e:
            save(
                b / "raw_index/discovery_error.json",
                {"stage": "manifest", "reason": str(e), "config": c},
            )
            raise
