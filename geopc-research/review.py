"""Read-only audit of a completed GeoPC results ZIP. Python standard library only."""

import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from statistics import mean, stdev

METRICS = [
    "rmse",
    "mae",
    "ve",
    "joint_nll_per_dim_z",
    "crps_z",
    "coverage90",
    "coverage95",
    "width90_z",
    "width95_z",
]


def check(test, message):
    if not test:
        raise ValueError(message)


def review(path):
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None, "ZIP integrity failure")

        def doc(k):
            return json.loads(z.read(k))

        def rows(k):
            return list(
                csv.DictReader(io.StringIO(z.read("metrics/" + k + ".csv").decode()))
            )

        state = doc("status.json")
        check(
            state["stage"] == "COMPLETE" and state["test_opened"],
            "A completed evaluation is required",
        )
        protocol = doc("protocol.json")
        frozen = doc("frozen.json")
        check(state["token"] == frozen["token"], "Wrong frozen protocol")
        check(
            frozen["validation"]
            == hashlib.sha256(z.read("metrics/validation.csv")).hexdigest(),
            "Validation checksum mismatch",
        )
        check(doc("checks/year.json")["pass"], "Inference verification failed")
        if not state["fixture"]:
            check(doc("checks/month.json")["pass"], "30-day smoke check failed")
        check(
            protocol["channels"][24:32] == ["QT" + str(i) for i in range(8)],
            "Wrong moisture channel",
        )
        seeds = protocol["test_seeds"]
        check(
            seeds == frozen["seeds"] == [100, 101, 102, 103, 104],
            "Unexpected test seeds",
        )
        main = rows("primary")
        group = [r for r in rows("test_per_seed") if r["stratum"] == "all"]
        bykey = {
            (r["method"], r["geometry"], r["fraction"], int(r["seed"])): r
            for r in group
        }
        check(
            len(bykey)
            == len(group)
            == len(main) * len(seeds)
            == len(state["methods"]) * 50,
            "Missing or duplicate rows",
        )
        seen = set()
        support = {}
        for r in main:
            key = (r["method"], r["geometry"], r["fraction"])
            check(key not in seen, "Duplicate primary result")
            seen.add(key)
            records = [bykey[key + (s,)] for s in seeds]
            counts = [int(u["n"]) for u in records]
            check(counts == support.setdefault(key[1:], counts), "Unpaired coverage")
            check(sum(counts) == int(r["n_total"]), "Wrong denominator")
            if key[1] == "all":
                check(
                    sum(counts) == state["total_test_rows_per_method"],
                    "Incomplete support",
                )
            for metric in METRICS:
                vs = [float(u[metric]) for u in records]
                check(all(map(math.isfinite, vs)), "Nonfinite metric")
                if metric.startswith("coverage"):
                    check(all(0 <= v <= 1 for v in vs), "Coverage outside [0,1]")
                for suffix, x in [("_mean", mean(vs)), ("_sd", stdev(vs))]:
                    check(
                        math.isclose(
                            x,
                            float(r[metric + suffix]),
                            abs_tol=1.0e-10,
                            rel_tol=1.0e-9,
                        ),
                        "Incorrect seed reduction",
                    )
        title = "SOFTWARE TEST ONLY" if state["fixture"] else "EAMv2 QT evaluation"
        print(title, protocol["dataset"], "|", state["job"])
        print(
            "Verified",
            len(main),
            "primary rows and",
            len(group),
            "paired per-seed rows",
        )
        print("Counts per method", state["test_rows_per_method_by_seed"])
        print("Method                      RMSE      VE    NLL/d     CRPS    Cov95")
        for r in main:
            if r["geometry"] == "all":
                print(
                    f"{r['method']:25s}",
                    *(
                        f"{float(r[k + '_mean']):8.4f}"
                        for k in (
                            "rmse",
                            "ve",
                            "joint_nll_per_dim_z",
                            "crps_z",
                            "coverage95",
                        )
                    ),
                )
        print(
            "All pooled scores use standardized state coordinates. Coverage is a fraction."
        )
        return state


if __name__ == "__main__":
    review(Path(sys.argv[1]))
