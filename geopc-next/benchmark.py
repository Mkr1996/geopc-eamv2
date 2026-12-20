"""Paired validation replay using the unchanged GeoPC regional inference code."""
import os
import sys
import traceback
import zipfile
from pathlib import Path
from statistics import median
from time import perf_counter as clock

from mpi4py import MPI
from managed import Blocks, require

HERE = Path(__file__).resolve().parent


def replay(comm, out, folder, root, job, factory, expected, source, tag):
    import systems
    from utils import key, save, writecsv, load, sha, atomic
    rank, size = comm.rank, comm.size
    own = list(range(rank, 12, size))
    prefix = "geopc-%s-%s-" % (job, rank)
    mode = "external_client" if factory else "tiered_mpi"

    def phase(f):
        comm.Barrier()
        t = clock()
        result = f()
        comm.Barrier()
        return result, comm.allreduce(clock()-t, op=MPI.MAX)

    total_start = clock()
    paths, stage_s = phase(lambda: systems.stage(out, own))
    manifest = [(p.name, digest) for _,p,digest in paths]
    all_blocks = [b for part in comm.allgather(manifest) for b in part]
    require(len(dict(all_blocks)) == len(all_blocks), "Block ownership overlaps")
    require(len(all_blocks) == 96, "Expected 12 regions times 8 validation batches")
    input_hash = key(dict(all_blocks))
    kv, init_s = phase(lambda: Blocks(comm, root, paths, prefix, factory))
    _, fill_s = phase(lambda: kv.populate(paths))
    require(len(set(comm.allgather(kv.store_hash))) == 1, "Inconsistent store code")
    passes, ranks = [], []
    reference = None
    for repeat in range(-1, 4):
        # One untimed accuracy and warm-up pair, then four pairs in alternating order.
        modes = ['direct',mode] if repeat in (-1,0,2) else [mode,'direct']
        for order, pathmode in enumerate(modes):
            use = pathmode == mode
            kv.reset()
            comm.Barrier()
            begin = clock()
            row, hashes = systems.workload(out, own, paths, kv if use else None,
                                            prefix, pathmode, rank)
            seconds = clock()
            groups = comm.gather(hashes,root=0)
            comm.Barrier()
            elapsed = clock() - begin
            row.update(kv.details())
            row.update(repeat=repeat, order=order, nodes=size, job=job,
                       timed_s=elapsed, mpi_sync_and_gather_s=clock()-seconds,
                       regions=",".join(map(str,own)))
            split = comm.gather(row,root=0)
            if rank == 0:
                all_preds = {k:v for h in groups for k,v in h.items()}
                require(set(all_preds) == set(dict(all_blocks)), "Missing predictions")
                checksum = key(all_preds)
                if reference is None:
                    reference = checksum
                require(checksum == reference,"Access paths changed predictions")
                add = lambda k: sum(r[k] for r in split)
                mx = lambda k: max(r[k] for r in split)
                n, wall = add('rows'), mx("timed_s")
                require(n==expected,"Incomplete validation replay")
                hits, misses = add('hits'),add('misses')
                if use:
                    require(hits == len(all_blocks) and misses == 0,
                            "A preloaded key missed. Do not time file fallback as managed access.")
                    if not factory and size>1:
                        require(add('remote_gets')>0,"No cross-rank data transfer")
                record = dict(job=job, nodes=size, mode=pathmode, repeat=repeat,
                              order=order, rows=n, wall_s=wall, rows_per_s=n/wall,
                              hits=hits, misses=misses, kv_hit_ratio=hits/(hits+misses) if use else None,
                              bytes=add("bytes_read"), output_hash=checksum)
                for k in ('data_s','lookup_s','model_s','decode_s','inference_s',
                          'check_s','mpi_sync_and_gather_s','peak_rss_kib'):
                    record['max_'+k] = mx(k)
                if not factory:
                    record.update(remote_gets=add('remote_gets'), remote_bytes=add('remote_bytes'),
                                  max_remote_get_s=mx('remote_get_s'), local_gets=add('local_gets'))
                ranks.extend(split)
                passes.append(record)
                print("pair",repeat,pathmode,n,"rows",round(wall,4),"seconds",flush=True)
    _, cleanup_s = phase(kv.close)
    total = comm.allreduce(clock()-total_start,op=MPI.MAX)
    if rank != 0:
        return
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(backend=mode, factory=factory, token=source, inputs=input_hash, outputs=reference,
                    workload_rows=expected, store=kv.store_hash, bench=sha(HERE/"benchmark.py"),
                    adapter=sha(HERE/"managed.py"), replay=sha(Path(systems.__file__)),
                    mpi=MPI.Get_library_version().strip("\x00\n "), tag=tag)
    if size>1:
        prior=load(folder.parent/"1"/"result.json")
        require(prior["identity"]==identity,"1-node baseline differs in code, inputs or outputs")
    summary=[]
    for name in ("direct",mode):
        trials=[p for p in passes if p["mode"]==name and p["repeat"]>=0]
        row=dict(job=job,nodes=size,mode=name,rows=expected,passes=len(trials))
        for col in ['rows_per_s','wall_s','max_model_s','max_data_s','max_lookup_s',
                    'max_decode_s','max_check_s','max_inference_s','max_mpi_sync_and_gather_s',
                    'hits','misses','bytes']+([] if factory else ['remote_gets','remote_bytes','max_remote_get_s']):
            row[col]=median(r[col] for r in trials)
        row["kv_hit_ratio"]=trials[0]['kv_hit_ratio']
        row["peak_rank_rss_kib"]=max(p["max_peak_rss_kib"] for p in trials)
        base=row["rows_per_s"] if size==1 else next(
            p["rows_per_s"] for p in prior["summary"] if p["mode"]==name)
        row.update(speedup=row["rows_per_s"]/base, efficiency=row["rows_per_s"]/base/size,
                   input_hash=input_hash, prediction_hash=reference)
        summary.append(row)
    info=dict(identity=identity,job=job,nodes=size,repeats=4,summary=summary,
              timing=dict(stage_s=stage_s,client_init_s=init_s,populate_s=fill_s,cleanup_s=cleanup_s,
                          full_replay_including_warmup_s=total),
              managed_over_direct_throughput=summary[1]["rows_per_s"]/summary[0]["rows_per_s"],
              status="PASS", description="External client, verify provenance separately" if factory else
              "MemScale-E3SM TieredStore plus a new MPI RAM client. No original service or simulated timing.")
    writecsv(folder/"ranks.csv",ranks)
    writecsv(folder/"passes.csv",passes)
    writecsv(folder/"scaling.csv",summary)
    save(folder/"result.json",info)
    def write(f):
        with zipfile.ZipFile(f,"w",zipfile.ZIP_DEFLATED) as z:
            for p in ['ranks.csv','passes.csv','scaling.csv','result.json']:
                z.write(folder/p,p)
            for p in ["protocol.json","frozen.json"]:
                z.write(out/p,p)
            for p in [HERE/"managed.py",HERE/"benchmark.py",Path(systems.__file__)]:
                z.write(p,"source/"+p.name)
    atomic(folder/("geopc-"+mode+"-"+str(size)+"-"+job+".zip"),write,True)
    print("PASS",mode,"paired blocks, prediction hashes and regional support",flush=True)


def main(comm):
    import torch
    from experiment import verify_freeze
    from utils import load
    require(os.environ.get("NERSC_HOST")=="perlmutter" and "SLURM_STEP_ID" in os.environ,
            "Use a Perlmutter srun step")
    require(comm.size==int(os.environ["SLURM_JOB_NUM_NODES"]) and comm.size in (1,2,4,8),
            "MPI process count mismatch")
    require(len(set(comm.allgather(MPI.Get_processor_name())))==comm.size,"Need one rank per host")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    out, folder, root=map(Path,sys.argv[1:4])
    s=load(out/"status.json")
    protocol=load(out/"protocol.json")
    require(s["stage"]=="COMPLETE" and not s["fixture"] and s["world"] and
            protocol["period"]=="1y" and protocol["world"],"Expected the 1y world model")
    fr=verify_freeze(out,s["token"])
    factory=os.getenv('MEMSCALE_FACTORY') if sys.argv[4]=="external" else None
    require(sys.argv[4]=='mpi' or factory, "No factory selected")
    if factory:
        sys.path.insert(0,str(root))
    n=load(out/'by_seed/validation_11/regional_nearest.json')["rows"]
    require(n==211*12*36,"Wrong validation sample size")
    replay(comm,out,folder,root,os.environ["SLURM_JOB_ID"],factory,n,fr["token"],
           "Perlmutter EAMv2 0012 QT, validation seed 11")


if __name__=="__main__":
    try:
        main(MPI.COMM_WORLD)
    except BaseException:
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)

