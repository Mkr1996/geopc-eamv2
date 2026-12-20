"""Optional post-pilot benchmarks on the same frozen validation inputs."""

from __future__ import annotations

import hashlib
import importlib
import io
import os
import resource
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

import checks
import training
from experiment import verify_freeze
from utils import (
    arrays,
    atomic,
    commit,
    key,
    load,
    require,
    save,
    select,
    sha,
    unpack,
    valid,
    writecsv,
)

clock = time.perf_counter


def benchmark_bundle(out, label, paths):
    p = out / f"geopc-{label}-{os.environ.get('SLURM_JOB_ID', 'SOFTWARE-TEST')}.zip"

    def write(f):
        with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
            for item in paths + [out / "frozen.json", out / "protocol.json"]:
                z.write(item, str(item.relative_to(out)))

    atomic(p, write, True)
    print("Benchmark report", p, flush=True)


def source_blocks(out, split, seed):
    # A separate file lists the checked cache hashes at freeze.
    manifest = load(out / "development_index.json")
    paths = [
        out / "cache" / name
        for name in sorted(manifest)
        if name.startswith(f"s{seed}_{split}_")
    ]
    require(paths, "No compact development samples")
    for p in paths:
        require(sha(p) == manifest[p.name], "Development samples changed")
    return paths


def gpu(out):
    require(torch.cuda.is_available(), "CUDA unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a = unpack(source_blocks(out, "train", 10)[0])
    i = int(np.flatnonzero(a["mask"].all(1))[0])
    exhaustive = checks.validate(
        *(a[k][i : i + 1] for k in ("x", "g", "y")), device="cuda"
    )
    q = unpack(source_blocks(out, "validation", 11)[0])
    scale = unpack(out / "models/stat.npz")["scale"]
    results = {}
    for device in ["cpu", "cuda"]:
        start = clock()
        net = training.model(out / "models/geopc_geoleaf.pt").to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        load_s = clock() - start
        start = clock()
        values = training.tensors(q, scale, device)
        if device == "cuda":
            torch.cuda.synchronize()
        transfer_s = clock() - start

        @torch.no_grad()
        def predict(net=net, values=values):
            parts = []
            for j in range(0, len(q["y"]), 128):
                p = net.predict(*(v[j : j + 128] for v in values))
                parts.append((*p.moments(), p.joint))
            return [torch.cat(x) for x in zip(*parts)]

        result = predict()
        if device == "cuda":
            torch.cuda.synchronize()
        cpu_result = [t.cpu() for t in result]
        if device == "cpu":
            reference = cpu_result
        else:
            for a, b in zip(reference, cpu_result):
                torch.testing.assert_close(a, b, atol=2.0e-3, rtol=4.0e-4)
        times = []
        for _ in range(3):
            start = clock()
            predict()
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(clock() - start)
        results[device] = dict(
            model_load_s=load_s,
            transfer_and_pack_s=transfer_s,
            inference_s=times,
            rows=len(q["y"]),
            max_abs_diff=[
                float((a - b).abs().max()) for a, b in zip(reference, cpu_result)
            ],
        )
    results.update(
        verification=exhaustive,
        gpu_name=torch.cuda.get_device_name(),
        job=os.getenv("SLURM_JOB_ID"),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )
    path = out / "systems/gpu.json"
    save(path, results)
    benchmark_bundle(out, "gpu", [path])
    print("CPU and GPU agreed to the declared tolerance", flush=True)


def make_store(rank):
    """Connect to a supplied running client. No in-process cache fallback."""
    name, func = os.environ["MEMSCALE_FACTORY"].split(":", 1)
    store = importlib.import_module("memscale_e3sm.store")
    client = getattr(importlib.import_module(name), func)(rank=rank)
    if hasattr(store, "LocalKV") and isinstance(client, store.LocalKV):
        raise ValueError("LocalKV is not a MemScale client")
    kv = store.MemScaleKV(client)
    require(
        all(callable(getattr(kv, k, None)) for k in ["get", "put", "delete"]),
        "Incomplete MemScaleKV",
    )
    return kv


def stage(out, owner):
    """Materialize identical rank-owned validation blocks once, outside timing."""
    paths = []
    for source in source_blocks(out, "validation", 11):
        a = unpack(source)
        for region in owner:
            ids = np.flatnonzero(a["region"] == region)
            require(len(ids) > 0, "Missing region in validation")
            dest = out / "systems/inputs" / f"r{region:02d}-{source.name}"
            token = key([sha(source), region])
            if not valid(dest, token):
                arrays(dest, **select(a, ids))
                commit(dest, token)
            paths.append((region, dest, sha(dest)))
    return paths


def payload(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        return dict(a)


def workload(out, owner, paths, kv, prefix, mode, rank):
    """Measure a complete pass including model I/O and validation of predictions."""
    start = clock()
    stat = unpack(out / "models/stat.npz")
    models = {i: training.model(out / "models" / f"r{i:02d}.pt") for i in owner}
    row = dict(
        mode=mode,
        rank=rank,
        model_s=clock() - start,
        data_s=0.0,
        lookup_s=0.0,
        decode_s=0.0,
        inference_s=0.0,
        check_s=0.0,
        rows=0,
        bytes_read=0,
        hits=0,
        misses=0,
        block_count=len(paths),
    )
    hashes = {}
    for i, path, expected in paths:
        raw = None
        if kv is not None:
            t = clock()
            try:
                raw = kv.get(prefix + path.name)
            except KeyError:
                raw = None
            row["lookup_s"] += clock() - t
            row["hits" if raw is not None else "misses"] += 1
        if raw is None:
            t = clock()
            raw = path.read_bytes()
            row["data_s"] += clock() - t
        row["bytes_read"] += len(raw)
        t = clock()
        require(hashlib.sha256(raw).hexdigest() == expected, "KV input bytes differ")
        row["check_s"] += clock() - t
        t = clock()
        a = payload(raw)
        row["decode_s"] += clock() - t
        t = clock()
        p = training.learned(models[i], a, stat["scale"])
        row["inference_s"] += clock() - t
        t = clock()
        h = hashlib.sha256()
        for v in p:
            require(np.isfinite(v).all(), "Invalid prediction")
            h.update(np.ascontiguousarray(v).tobytes())
        hashes[path.name] = h.hexdigest()
        row["check_s"] += clock() - t
        row["rows"] += len(a["y"])
    row["wall_s"] = clock() - start
    row["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return row, hashes


def mpi_run(out, mode, comm, factory=make_store, reps=3, fixture=False):
    rank = comm.Get_rank()
    size = comm.Get_size()
    require(size in [1, 2, 4, 8], "Choose 1, 2, 4 or 8 processes")
    if not fixture:
        require(
            int(os.environ["SLURM_JOB_NUM_NODES"]) == size, "One rank per node required"
        )
    frozen = verify_freeze(out)
    require(
        load(out / "protocol.json")["world"],
        "The regional benchmark needs all 12 fitted experts",
    )
    owner = list(range(rank, 12, size))
    comm.Barrier()
    t = clock()
    paths = stage(out, owner)
    comm.Barrier()
    staging = clock() - t
    job = (
        os.environ.get("SLURM_JOB_ID", "SOFTWARE-TEST")
        if not fixture
        else "SOFTWARE-TEST"
    )
    prefix = f"geopc-{job}-{rank}-"
    kv = None
    reports = []
    summaries = []
    modes = ["direct"] + (["memscale"] if mode == "memscale" else [])
    keys = []
    reference = None
    init_s = 0.0
    populate_s = 0.0
    try:
        for idx in range(reps):
            # Use a direct reference before initializing the store. Alternate
            # subsequent pass order to reduce systematic filesystem cache bias.
            for current in modes if idx % 2 == 0 else modes[::-1]:
                if current == "memscale" and kv is None:
                    t = clock()
                    kv = factory(rank)
                    init_s = clock() - t
                    start = clock()
                    for _r, path, _h in paths:
                        raw = path.read_bytes()
                        kv.put(prefix + path.name, raw)
                        keys.append(prefix + path.name)
                    populate_s = clock() - start
                comm.Barrier()
                begin = clock()
                row, hashes = workload(
                    out,
                    owner,
                    paths,
                    kv if current == "memscale" else None,
                    prefix,
                    current,
                    rank,
                )
                if reference is None:
                    reference = hashes
                require(
                    reference == hashes,
                    "Validation outputs changed between access paths",
                )
                t = clock()
                all_hashes = comm.gather(hashes, root=0)
                comm.Barrier()
                comm_s = clock() - t
                elapsed = clock() - begin
                row.update(
                    nodes=size,
                    repeat=idx,
                    staging_s=staging,
                    client_s=init_s if current == "memscale" else 0.0,
                    populate_s=populate_s if current == "memscale" else 0.0,
                    mpi_sync_and_gather_s=comm_s,
                    timed_wall_s=elapsed,
                )
                all_rows = comm.gather(row, root=0)
                if rank == 0:
                    reports.extend(all_rows)
                    qty = sum(x["rows"] for x in all_rows)
                    wall = max(x["timed_wall_s"] for x in all_rows)
                    hits = sum(x["hits"] for x in all_rows)
                    misses = sum(x["misses"] for x in all_rows)
                    if current == "memscale":
                        require(hits > 0, "Zero successful MemScale reads")
                    workload_hash = key(
                        {k: v for x in all_hashes for k, v in x.items()}
                    )
                    summaries.append(
                        dict(
                            job=job,
                            mode=current,
                            repeat=idx,
                            nodes=size,
                            rows=qty,
                            wall_s=wall,
                            rows_per_s=qty / wall,
                            kv_hits=hits,
                            kv_misses=misses,
                            kv_hit_fraction=hits / (hits + misses)
                            if hits + misses
                            else None,
                            outputs=workload_hash,
                            **{
                                "max_" + k: max(x[k] for x in all_rows)
                                for k in [
                                    "data_s",
                                    "lookup_s",
                                    "decode_s",
                                    "model_s",
                                    "inference_s",
                                    "check_s",
                                    "peak_rss_kib",
                                    "mpi_sync_and_gather_s",
                                    "staging_s",
                                    "client_s",
                                    "populate_s",
                                ]
                            },
                        )
                    )
    finally:
        for k in keys:
            kv.delete(k)
    if rank != 0:
        return
    require(
        len({r["outputs"] for r in summaries}) == 1,
        "Mismatched distributed predictions",
    )
    folder = out / "systems"
    rpath = folder / f"ranks-{job}.csv"
    spath = folder / f"passes-{job}.csv"
    writecsv(rpath, reports)
    writecsv(spath, summaries)
    for variant in modes:
        rows = [r for r in summaries if r["mode"] == variant]
        throughput = float(np.median([r["rows_per_s"] for r in rows]))
        ref = folder / f"{variant}-1.json"
        record = dict(
            mode=variant,
            job=job,
            nodes=size,
            rows=rows[0]["rows"],
            throughput_median=throughput,
            version=frozen["token"],
            output_hash=rows[0]["outputs"],
            fixture=fixture,
            factory=os.getenv("MEMSCALE_FACTORY") if variant == "memscale" else None,
            speedup=None,
            efficiency=None,
        )
        if size == 1:
            record.update(speedup=1.0, efficiency=1.0)
        elif ref.exists():
            prev = load(ref)
            require(
                all(
                    prev[k] == record[k]
                    for k in ("version", "rows", "fixture", "output_hash", "factory")
                ),
                "Scaling baseline differs",
            )
            speed = throughput / prev["throughput_median"]
            record.update(speedup=speed, efficiency=speed / size)
        save(folder / f"{variant}-{size}.json", record)
    scaling = folder / "scaling.csv"
    writecsv(scaling, [load(p) for p in sorted(folder.glob("*-[1248].json"))])
    benchmark_bundle(out, f"bench-{size}", [rpath, spath, scaling])
    print(
        "Identical workload and predictions across ranks and access passes", flush=True
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    out = Path(sys.argv[2])
    require(
        os.getenv("NERSC_HOST") == "perlmutter"
        and os.getenv("SLURM_JOB_ID")
        and os.getenv("SLURM_STEP_ID") is not None,
        "Use a Perlmutter compute step",
    )
    require(
        load(out / "status.json")["stage"] == "COMPLETE",
        "Run the validated CPU pilot first",
    )
    verify_freeze(out)
    torch.set_num_threads(4)
    if mode == "gpu":
        gpu(out)
    else:
        from mpi4py import MPI

        try:
            mpi_run(out, mode, MPI.COMM_WORLD)
        except BaseException:
            import traceback

            traceback.print_exc()
            MPI.COMM_WORLD.Abort(1)
