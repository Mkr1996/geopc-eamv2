"""One-year QT pilot using the completed Perlmutter preparation from an earlier preparation."""

from __future__ import annotations

import argparse
import os
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import scipy
import torch

import baselines
import checks
import scoring
import training as fit
from data import Archive
from utils import (
    HERE,
    ORDER,
    arrays,
    atomic,
    commit,
    key,
    load,
    merge,
    require,
    save,
    select,
    sha,
    unpack,
    valid,
    version,
    writecsv,
)


def preflight(a, train, device="cpu"):
    full = np.flatnonzero(train["mask"].all(1))
    require(len(full) > 0, "No full-anchor training example for the conditional check")
    i = int(full[0])
    result = checks.validate(
        *(train[k][i : i + 1] for k in ["x", "g", "y"]), device=device
    )
    result.update(
        record=int(train["record"][i]),
        column=int(train["col"][i]),
        source_id=a.prov["source_id"],
        split="train",
        anchor=train["anchor"][i].tolist(),
    )
    return result


def smokecheck(base, out):
    a = Archive(base / "smoke_30d", out / "smoke_30d", smoke=True)
    t = a.table("train", 10)
    v = a.table("validation", 11)
    report = preflight(a, t)
    # Verify actual reconstruction and scoring on development data from the first month.
    st = baselines.fit(t, scale_from(t))
    q = select(v, slice(0, 64))
    p = baselines.predict("oi_joint", q, st)
    scoring.score(p, q, st["scale"], a.mean, a.std)
    report.update(
        train=len(t["y"]), validation=len(v["y"]), oi_rows_checked=len(q["y"])
    )
    save(out / "checks/month.json", report)
    print("Month loader, inference and OI check passed", flush=True)


def scale_from(a):
    return np.maximum(np.sqrt(np.mean(np.square(a["y"], dtype=float), axis=0)), 1.0e-4)


def fit_all(a, out, hp, token, train, val, route):
    scale = scale_from(train)
    n = 12 if a.world else 1
    sub, ti = fit.subset(train, hp["train"] * n, 1007)
    dev, vi = fit.subset(val, hp["validation"] * n, 1008)
    rows = dict(train=ti, validation=vi)
    st = baselines.fit(sub, scale)
    stat = out / "models/stat.npz"
    arrays(stat, **st)
    commit(stat, token)
    for label in fit.LEARNED:
        fit.train(out, label, label, sub, dev, scale, hp, token)
    if a.world:
        for r in range(12):
            tr = np.flatnonzero(route[train["col"], r] <= hp["overlap_km"])
            va = np.flatnonzero(val["region"] == r)
            take = np.random.default_rng(150 + r).permutation(tr)[: hp["train"]]
            hold = np.random.default_rng(270 + r).permutation(va)[: hp["validation"]]
            rows[f"train_{r}"] = take
            rows[f"validation_{r}"] = hold
            fit.train(
                out,
                f"r{r:02d}",
                "geopc_geoleaf",
                select(train, take),
                select(val, hold),
                scale,
                hp,
                token,
            )
    arrays(out / "models/sampled_rows.npz", **rows)
    save(
        out / "history/stat.json",
        dict(
            scale=scale.tolist(),
            length_km=float(st["length"]),
            nugget=float(st["nugget"]),
            fit_rows=len(ti),
            early_stop_rows=len(vi),
            shared_order=ORDER,
            train_targets=len(train["y"]),
            validation_targets=len(val["y"]),
            train_slots=np.bincount(train["mask"].sum(1), minlength=5).tolist(),
            validation_slots=np.bincount(val["mask"].sum(1), minlength=5).tolist(),
        ),
    )


def load_models(out, world):
    stat = unpack(out / "models/stat.npz")
    models = {n: fit.model(out / "models" / f"{n}.pt") for n in fit.LEARNED}
    if world:
        models.update(
            {r: fit.model(out / "models" / f"r{r:02d}.pt") for r in range(12)}
        )
    return stat, models


def frozen_files(out):
    return {
        str(p.relative_to(out)): sha(p)
        for p in sorted((out / "models").iterdir())
        if p.is_file() and p.suffix in (".pt", ".npz")
    }


def verify_freeze(out, token=None):
    p = out / "frozen.json"
    info = load(p)
    require(
        info["version"] == version() and (token is None or info["token"] == token),
        "Frozen protocol changed",
    )
    require(
        info["files"] == frozen_files(out),
        "A frozen model changed or is missing. Restore the archived model.",
    )
    require(
        info["development"] == sha(out / "development_index.json"),
        "Development index changed",
    )
    require(
        info["validation"] == sha(out / "metrics/validation.csv"),
        "Validation changed after freeze",
    )
    return info


def evaluate_split(
    a, out, split, seed, table, methods, models, stat, hp, route, token, workers
):
    # Atomic per-block prediction saves make interrupted metric jobs cheap to resume.
    summary_folder = out / "by_seed" / f"{split}_{seed}"
    blocks = [b for b in a.prov["blocks"] if b["split"] == split]
    all_rows = []
    all_levels = []
    for method in methods:
        start = time.perf_counter()
        saved = []
        paths = []
        count = 0
        for b in blocks:
            block_ids = np.flatnonzero(
                (table["record"] >= b["start"]) & (table["record"] < b["end_exclusive"])
            )
            for r in np.unique(table["region"][block_ids]):
                ids = block_ids[table["region"][block_ids] == r]
                inp = select(table, ids)
                p = (
                    out
                    / "predictions"
                    / f"r{r:02d}"
                    / method
                    / f"s{seed}_{b['id']}.npz"
                )
                tok = key([token, method, seed, b["id"], int(r)])
                if valid(p, tok):
                    scores = unpack(p)
                else:
                    pred = fit.forecast(method, models, stat, inp, route, hp)
                    scores = scoring.score(
                        pred, inp, stat["scale"], a.mean, a.std, workers
                    )
                    arrays(p, **scores)
                    commit(p, tok)
                for field in (
                    "record",
                    "col",
                    "region",
                    "seed",
                    "mask",
                    "anchor",
                    "kind",
                    "density",
                ):
                    require(
                        np.array_equal(scores[field], inp[field]),
                        "Different prediction support",
                    )
                saved.append(scores)
                count += len(ids)
                paths.append(
                    dict(
                        id=b["id"],
                        region=int(r),
                        path=str(p.relative_to(out)),
                        sha256=load(str(p) + ".check")["sha"],
                        rows=len(ids),
                    )
                )
        require(count == len(table["y"]), "Target coverage error")
        save(
            summary_folder / f"{method}.json",
            dict(files=paths, rows=count, method=method, seed=seed, split=split),
        )
        data = merge(saved)
        del saved
        rows, levels = scoring.summarize(data, method, split, seed, a.mean, a.std)
        del data
        all_rows.extend(rows)
        all_levels.extend(levels)
        print(
            split,
            seed,
            method,
            count,
            "targets, elapsed",
            round(time.perf_counter() - start, 2),
            "s",
            flush=True,
        )
    writecsv(summary_folder / "scores.csv", all_rows)
    writecsv(summary_folder / "channels.csv", all_levels)
    return all_rows, all_levels


def compact_report(out, status):
    save(out / "status.json", status)
    name = (
        "geopc-"
        + ("world" if status["world"] else "pilot")
        + "-"
        + str(status["job"])
        + ".zip"
    )

    def write(f):
        with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for pat in [
                "status.json",
                "protocol.json",
                "checks/*.json",
                "history/*.json",
                "frozen.json",
                "metrics/*.csv",
                "by_seed/*/*.json",
                "mask_index.json",
                "development_index.json",
                "environment.json",
            ]:
                for p in sorted(out.glob(pat)):
                    z.write(p, str(p.relative_to(out)))
            for p in [
                *HERE.glob("*.py"),
                *HERE.glob("*.sh"),
                *HERE.glob("*.sbatch"),
                HERE / "README.md",
            ]:
                if p.is_file():
                    z.write(p, "source/" + p.name)

    atomic(out / name, write, True)
    print("Diagnostic report", out / name, flush=True)
    return out / name


def run(
    base, out, world=False, validation_only=False, fixture=False, hp=None, workers=4
):
    base, out = Path(base), Path(out)
    if not fixture:
        require(
            os.getenv("NERSC_HOST") == "perlmutter"
            and os.getenv("SLURM_JOB_ID")
            and os.getenv("SLURM_STEP_ID") is not None,
            "Real-data execution requires a Perlmutter compute step under srun",
        )
        require(
            base.resolve() != out.resolve()
            and not out.resolve().is_relative_to(base.resolve()),
            "Keep source and output separate",
        )
    start = time.perf_counter()
    hp = dict(fit.DEFAULT if hp is None else hp)
    job = "SOFTWARE-TEST" if fixture else os.environ["SLURM_JOB_ID"]
    out.mkdir(exist_ok=True, parents=True)
    a = Archive(base, out, world=world, fixture=fixture)
    if fixture:
        require(
            a.prov["source_id"] == "SOFTWARE-TEST",
            "Only marked artificial fixtures are accepted in tests",
        )
    methods = list(fit.METHODS + (fit.EXPERTS if world else ()))
    seeds = a.masks["config"]["seed_by_split"]["test"]
    protocol = dict(
        version=version(),
        archive=a.token,
        source=a.prov["source_id"],
        hp=hp,
        field="QT, specific total water wet mass fraction",
        methods=methods,
        world=world,
        split=a.doc.get("split_counts"),
        channels=ORDER,
        mask_config=a.masks["config"],
        test_seeds=seeds,
        dataset="SOFTWARE VALIDATION ONLY"
        if fixture
        else "Postprocessed EAMv2 perpetual-2010, "
        + a.doc["config"]["period"]
        + " beginning 0012",
        period=a.doc.get("config", {}).get("period", "fixture"),
        model_origin="Independent reimplementation",
        torch=str(torch.__version__),
        numpy=np.__version__,
        scipy=scipy.__version__,
    )
    token = key(protocol)
    config = out / "protocol.json"
    if config.exists():
        require(
            key(load(config)) == token,
            "Run configuration, software, or data changed. Keep this output intact.",
        )
    else:
        save(config, protocol)
    save(
        out / "environment.json",
        dict(
            host=platform.node(),
            python=platform.python_version(),
            job=job,
            threads=torch.get_num_threads(),
            score_workers=workers,
            source=str(base),
            allocation=os.getenv("SLURM_JOB_ACCOUNT"),
        ),
    )
    state = dict(world=world, job=job, methods=methods, token=token, fixture=fixture)

    def update(stage, **kw):
        status = (
            state
            | dict(stage=stage, last_invocation_s=round(time.perf_counter() - start, 3))
            | kw
        )
        save(out / "status.json", status)
        print("Stage", stage, flush=True)
        return status

    frozen = (out / "frozen.json").is_file()
    route = fit.routes(a) if world else None
    if not frozen:
        require(
            not (out / "heldout_masks").exists(),
            "Holdout already opened and freeze missing",
        )
        update("preflight")
        if not fixture:
            smokecheck(
                base
                if protocol["period"] == "1y"
                else Path(os.environ["GEOPC_PILOT"]),
                out,
            )
        train = a.table("train", 10)
        report = preflight(a, train)
        save(out / "checks/year.json", report)
        print(
            "Training-only brute-force check passed",
            report["max_abs_error"],
            flush=True,
        )
        val = a.table("validation", 11)
        update("fitting")
        fit_all(a, out, hp, token, train, val, route)
        del train
        stat, models = load_models(out, world)
        model_hashes = frozen_files(out)
        update("validating")
        rows, levels = evaluate_split(
            a,
            out,
            "validation",
            11,
            val,
            methods,
            models,
            stat,
            hp,
            route,
            key([token, model_hashes]),
            workers,
        )
        writecsv(out / "metrics/validation.csv", rows)
        writecsv(out / "metrics/validation_channels.csv", levels)
        del val
        if validation_only:
            return compact_report(out, update("VALIDATION_ONLY", test_opened=False))
        require(model_hashes == frozen_files(out), "Model changed during validation")
        save(
            out / "development_index.json",
            {p.name: sha(p) for p in sorted((out / "cache").glob("s1[01]_*.npz"))},
        )
        save(
            out / "frozen.json",
            dict(
                token=token,
                files=model_hashes,
                version=version(),
                job=job,
                development=sha(out / "development_index.json"),
                validation=sha(out / "metrics/validation.csv"),
                seeds=seeds,
            ),
        )
        print(
            "Validation complete. Models and seeds frozen before test access.",
            flush=True,
        )
    else:
        require(
            not validation_only,
            "Test configuration already frozen. Use status or resume the same pilot.",
        )
        verify_freeze(out, token)
        stat, models = load_models(out, world)
    info = verify_freeze(out, token)
    rows = []
    levels = []
    sizes = {}
    for seed in seeds:
        update("testing", active_seed=seed)
        table = a.table("test", seed, frozen=True)
        group, channel = evaluate_split(
            a,
            out,
            "test",
            seed,
            table,
            methods,
            models,
            stat,
            hp,
            route,
            key([token, info["files"]]),
            workers,
        )
        sizes[str(seed)] = len(table["y"])
        rows.extend(group)
        levels.extend(channel)
        del table
    verify_freeze(out, token)
    writecsv(out / "metrics/test_per_seed.csv", rows)
    writecsv(out / "metrics/channels_per_seed.csv", levels)
    mean = scoring.average(rows)
    writecsv(out / "metrics/test_summary.csv", mean)
    writecsv(out / "metrics/channel_summary.csv", scoring.average(levels, True))
    writecsv(out / "metrics/paired_differences.csv", scoring.average(rows, paired=True))
    overall = [r for r in mean if r["stratum"] == "all"]
    require(
        len(overall) == len(methods) * 10
        and all(r["seeds"] == len(seeds) for r in overall),
        "Incomplete evaluation",
    )
    writecsv(out / "metrics/primary.csv", overall)
    writecsv(
        out / "metrics/overall.csv", [r for r in overall if r["geometry"] == "all"]
    )
    save(
        out / "mask_index.json",
        {p.name: sha(p) for p in sorted((out / "heldout_masks").glob("*.npz"))},
    )
    return compact_report(
        out,
        update(
            "COMPLETE",
            test_rows_per_method_by_seed=sizes,
            test_opened=True,
            total_test_rows_per_method=sum(sizes.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--world", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run(args.base, args.out, args.world, args.validation_only, workers=args.workers)
