# GeoPC continuation on Perlmutter

This package continues EAMv2 year 0012 pilot 63472498. It reads the existing GeoPC program in `$HOME/geopc-research`, preparation code in `$HOME/geopc-pm`, and the MemScale-E3SM store in `$HOME/memscale-e3sm`. It does not edit those source directories, submit an atmosphere simulation, or cancel other jobs. Workloads use PSCRATCH. The new scheduler uses a separate job log from the earlier launcher.

## Commands

Run these commands on a Perlmutter login node in the extracted `$HOME/geopc-next` directory. Choose either start or all. Use a fresh login shell as for the pilot.

| Command | Action |
| --- | --- |
| `bash run.sh plan --long` | Show the proposed full sequence and inspect project balances and quota. No job submission. |
| `bash run.sh scan` | Show local Python candidate classes or factory names in five relevant project directories. Does not print source or initialize a client. |
| `bash run.sh start` | Request the GPU check, five-year region 8 and global evaluations and the paired MPI runs. |
| `bash run.sh all` | Include the ten-year preparation, region 8 and global runs after five-year global validation. Can also follow start. |
| `bash run.sh status` | Show the actual Slurm IDs, states, latest log lines and compact timing summaries. |
| `bash run.sh collect` | Verify and collect available successful jobs in `$HOME/geopc-results/next/geopc-next-reports.zip`. Check index.json for any missing stages. The tables directory contains separate metrics by period and job. Repeat once all jobs complete. |
| `bash run.sh all --retry` | After diagnosing a failure, resume failed or dependency-cancelled tasks and fill any unsubmitted stages. Use start instead of all to limit this to five years. |

The scheduler never resubmits the two original parents. A dependency that is still active uses Slurm afterok. Each child checks its parent's actual artifacts before doing work. A failed prerequisite prevents the dependent computation. Other branches can proceed. A COMPLETED job with inconsistent output is marked CHECK. A HELD stage was skipped. UNKNOWN needs a fresh Slurm status check. A pending exit code of 0:0 does not establish success.

Use this launcher alone for the follow-up jobs. Keep these files and the original code stable until the last job finishes. Repeating the submission command skips tracked active and complete jobs. If the login connection drops during submission, compare `squeue --me` with the job ledger before retrying. The ledger and diagnostic logs live under `$PSCRATCH/geopc-next-63472498`. Model archives and compact reports are kept under `$HOME/geopc-results`. Inputs, full prediction arrays and training checkpoints remain in scratch.

If the original 63503295 or 63503310 fails, inspect its log and resolve the cause first. Resume only the failed parent with the original `bash "$HOME/geopc-research/run.sh" world` or `bash "$HOME/geopc-research/extend.sh" 5y prepare` respectively. The continuation reads the replacement ID from the original log when Slurm confirms the old attempt failed. Wait for prior dependent cancellations to settle before using --retry. Stage locks and existing scientific checksums remain in force.

## Dependencies and upper bounds

| Prerequisite | Job | Resources | Limit |
| --- | --- | --- | --- |
| Frozen region 8 pilot 63472498 | CPU and GPU agreement, synchronized timing | 1 shared GPU | 30 min |
| Pending five-year preparation 63503310 | Five-year region 8 pilot | 1 CPU node | 4 h |
| Five-year pilot | Five-year global and expert evaluation | 1 CPU node | 10 h |
| Pending one-year world job 63503295 | Paired direct and managed replay | 1, 2, 4 and 8 CPU nodes, in order | 45 min for one node, 30 min each thereafter |
| Five-year world | Ten-year inventory, preparation and development masks | 1 CPU node | 5 h |
| Ten-year preparation | Ten-year region 8 pilot | 1 CPU node | 6 h |
| Ten-year pilot | Ten-year global and expert evaluation | 1 CPU node | 18 h |

The start and all options request at most 21.75 and 50.75 additional CPU node-hours respectively, plus the single GPU check. These are walltime ceilings. Existing parent requests have separate 10 h and 5 h limits. The launcher uses live iris balances, subtracts full limits of known active jobs, conservatively budgets 0.5 GPU node-hours, displays quota and checks each new Slurm request. Other account activity can change balances. Each job reads the same QT product. The original 1, 5 and 10 year periods begin at year 0012, so they overlap and their final test periods differ. The 10-year sequence extends through 0021. Evaluation uses existing sample caps and independent GeoPC implementation, with no change to the frozen pilot. The 12 regional models use GeoLeaf. Global summaries weight the sampled queries.

## What the comparison measures

The benchmark reuses the verified one-year world validation cache, 12 regional GeoLeaf models and the original regional workload and scoring inputs. Each replay covers 91,152 queries from validation seed 11. One MPI rank owns each assigned set of regions. Ownership is region ID modulo rank count. The 8-node case has unequal region counts. Rank timings include synchronization delays from imbalance.

- Direct loads the staged regional NPZ bytes from the filesystem. The operating system may cache those reads.
- The tiered_mpi path runs the installed MemScale-E3SM TieredStore and MemScaleKV put and delete methods. A subclass implements the missing get operation specifically for opaque NPZ bytes. The new client places each block on a rank chosen by a stable hash of the block filename. MPI one-sided windows store real bytes. Each put and get is flushed before use. One rank has local access only. Larger sizes require remote reads.
- This is a new MPI client for the research prototype. The original distributed MemScale service is unverified. The store uses one logical RAM tier sized for the local index. The experiment excludes eviction, modelling of tier movement, and HBM or SSD performance claims. All keys are preloaded. A successful lookup is a hit on the preloaded working set. Any miss, content mismatch, missing region or disagreement in prediction hashes fails the paired comparison.
- The two access paths run a warm-up pair followed by four paired repetitions in alternating order, reloading models each time. passes.csv includes the warm-up as repeat -1. scaling.csv excludes it. It reports median throughput, speedup relative to the matching one-node access path and efficiency divided by node count. The protocol, source and input and output hashes must match across node counts.
- The maximum rank time determines elapsed time per pass. Reported component maxima need not come from one rank. Remote MPI Get time is part of lookup time. Synchronization and hash gathering include waiting. RSS is the process high-water mark shared across paths. rank records describe the workload and timing per process. result.json reports staging, store initialization, population, cleanup and total replay time separately. The time ratio compares access paths with warm data. Interpret inference as its own measurement.
- The single-GPU check compares the full conditional circuits under 16 missing-slot patterns and times a frozen GeoLeaf on one validation block. It measures inference on a GPU node and its host CPU. It does not benchmark full GPU training.

## Optional external client

If a verified original client is found, expose a Python factory as MEMSCALE_FACTORY with the value module:function. It must accept rank as a keyword and return a real put/get/delete byte client that can operate inside the allocation. Set PYTHONPATH if required. After the MPI series finishes, use `bash run.sh external` for a separate paired series. It uses distinct ext output paths and up to 7.75 additional CPU node-hours. This mode rejects the built-in LocalKV. Document the actual service and configuration before attributing results. A local class name, Python mapping or replay timing alone cannot establish backend identity. Keep any credentials out of code and reports.

## Verification before transfer

An isolated local software test exercised the supplied store implementation and byte adapter on 1, 2, 4 and 8 MPI processes with 48 non-scientific NPZ objects. A second test reused the original stage and workload functions with a stand-in predictor and 96 blocks. It checked cross-rank identity, timing reduction and scaling summaries. Mock Slurm tests checked job ordering, budget, parent gates and repeat submissions. These are software checks only. All scientific results and meaningful hardware measurements must come from Perlmutter.

