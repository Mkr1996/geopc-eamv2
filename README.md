# GeoPC — Geometry-Conditioned Probabilistic Circuits for Atmospheric Reconstruction

This repository contains the implementation, experimental configurations,
validation tests and results for sparse atmospheric reconstruction using
real EAMv2 simulation output on the NERSC Perlmutter supercomputer.

## Quick start

**[Capacity-control code, tests and rerun guide](capacity-control/README.md)** |
[Results](#capacity-control-validation) |
[Applied patch](capacity-control/patches/capacity_control.patch)

Already have a checkout or an extracted review copy? Run `python3 -B capacity-control/check_scores.py` from its root. The original `verify.py` also needs `results/study.zip`, which may be absent from a review mirror. For a new clone use the repository URL from the Code menu.

```bash
read -r -p "Repository clone URL: " REPO_URL
git clone "$REPO_URL" geopc-work
cd geopc-work
python3 -B verify.py
```

- [Complete step-by-step reproduction guide](#reproducing-the-experiments-on-perlmutter)
- [Ten-year scientific results](#ten-year-global-results)
- Frozen models in the Releases tab under `frozen-models-v1`
- [GPU and MPI performance](#systems-evaluation)

## Research objective

Investigate whether incorporating spherical observation geometry into
probabilistic circuits improves atmospheric reconstruction accuracy,
predictive uncertainty and calibration under sparse observations.

## Experimental configuration

| Parameter | Configuration |
|---|---|
| Platform | NERSC Perlmutter |
| Atmospheric model | EAMv2 |
| Forcing | Perpetual 2010 |
| Evaluation periods | 1, 5 and 10 model years |
| Temporal resolution | Six-hourly |
| Horizontal grid | 180 × 360 |
| Grid columns | 64,800 |
| State dimensions | 33 |
| Vertical layers | 8 |
| Atmospheric fields | T, U, V, QT, PS |
| Observation patterns | Distributed, clustered, random |
| Observation densities | 2%, 0.5%, 0.1% |
| Maximum anchors | 4 |
| Observation seeds | 5 |
| MPI scaling | 1, 2, 4 and 8 nodes |

QT denotes specific total water, including condensate.
The dataset represents a perpetual-2010 atmospheric simulation.
Historical climate trends and observational validation are outside
the scope of this experiment.

## Ten-year global results

Results are averaged across five observation seeds, with 4,713,120
test queries per method. Pooled metrics use standardized coordinates.

| Method | RMSE ↓ | NLL/d ↓ | CRPS ↓ |
|---|---:|---:|---:|
| Seasonal climatology | 0.6493 | 0.7497 | 0.3175 |
| IDW | 0.5554 | 0.4092 | 0.2475 |
| Independent OI | 0.5174 | 0.3733 | 0.2352 |
| Joint OI | **0.5167** | 0.0095 | 0.2348 |
| Value-only PC | 0.5523 | −0.0539 | 0.2471 |
| Neural baseline | 0.5300 | 0.3093 | 0.2398 |
| GeoPC | 0.5310 | **−0.1130** | 0.2336 |
| GeoPC with GeoLeaf | 0.5289 | −0.1118 | **0.2328** |
| Regional nearest | 0.5414 | −0.0009 | 0.2398 |
| Regional mixture | 0.5391 | -0.0094 | 0.2385 |

GeoPC improves RMSE by approximately 3.84% and CRPS by 5.46%
relative to the value-only probabilistic circuit.

Joint OI achieves the lowest RMSE. GeoPC achieves the lowest
joint NLL per dimension, while GeoLeaf achieves the lowest CRPS.

## Capacity-control validation

Does a wider value-only circuit close the gap to GeoPC? We added
`pc_value_matched` with 21 repetitions, 16 channels and no geometry input.
The global comparison uses the same 942,624 validation queries per method
across 12 regions and nine observation settings, with mask seed 11.
Lower values are better on the standardized state.

| Circuit | Parameters | RMSE | CRPS | Joint NLL/d | Marginal NLL |
|---|---:|---:|---:|---:|---:|
| Value-only PC | 44,800 | 0.552340 | 0.247907 | -0.049229 | 0.290639 |
| Matched value-only PC | 860,160 | 0.548310 | 0.246307 | -0.039728 | 0.290657 |
| GeoPC | 865,664 | 0.530835 | 0.234137 | -0.110243 | 0.194202 |

GeoPC reduced RMSE by **3.19%** and CRPS by **4.94%** relative to the
matched control. Both negative log-likelihood scores also decreased.
This follow-up comparison used validation data for checkpoint selection.
Width and repetitions also differ. The five-mask held-out test for this
control was incomplete, so these scores are separate from the main test results.

[All 11 validation rows](capacity-control/GeoPC-validation.csv) |
[Matched circuit](capacity-control/geopc-research/circuit.py) |
[Tests](capacity-control/geopc-research/tests/test_research.py) |
[Preparation and rerun instructions](capacity-control/README.md)

Run from the repository root with Python 3. No model download or allocation is needed.

```bash
python3 -B capacity-control/check_scores.py
```

The command recalculates the reported differences from saved values.
The reproduction guide also covers checking predictions and rerunning
from the external EAMv2 input files. The original study stays in
`geopc-research/`. The follow-up is isolated in `capacity-control/`.

## Repository structure

| Directory | Contents |
|---|---|
| [capacity-control](capacity-control/) | Matched control, tests, patch and validation table |
| [geopc-pm](geopc-pm/) | Inventory, preprocessing and observation generation |
| [geopc-research](geopc-research/) | Models, training, inference and evaluation |
| [geopc-next](geopc-next/) | Extended experiments and MPI benchmarks |
| [gpu-launcher](gpu-launcher/) | GPU submission configuration |
| [memscale-e3sm](memscale-e3sm/) | Tiered storage implementation and configuration |
| [results](results/) | Experiment reports, provenance and metrics |

## Verify the published results

From the repository root, run the following using Python 3.

    python3 -B verify.py

The verification script checks completion records and SHA-256
checksums for all 13 collected reports. It also validates the
six scientific evaluation reports.

No GPU, Slurm allocation or raw atmospheric data is required
for this verification.

## Experimental results

- [One-year global evaluation](results/tables/world1/overall.csv)
- [Five-year global evaluation](results/tables/world5/overall.csv)
- [Ten-year global evaluation](results/tables/world10/overall.csv)
- [Ten-year observation conditions](results/tables/world10/primary.csv)
- [Paired method comparisons](results/tables/world10/paired_differences.csv)
- [Variable and level analysis](results/tables/world10/channel_summary.csv)
- [GPU benchmark](results/tables/gpu/gpu.json)
- [Eight-node MPI results](results/tables/mpi8/scaling.csv)
- [Job provenance](results/index.json)

## Dataset acquisition

The experiments use the existing postprocessed EAMv2 dataset
`e3sm-v2-climsst-180x360-gaussian`.

The ten-year evaluation covers model years 0012 through 0021.

[Official E3SM dataset documentation](https://docs.e3sm.org/e3sm_data_docs/_build/html/AITraining/simulation_data/simulation_table.html)

Raw NetCDF data must be obtained separately from the E3SM archive.
The preprocessing scripts reconstruct the experimental inputs.

## Reproducing the experiments on Perlmutter

This guide provides three ways to reproduce the published work.

| Reproduction level | Requirements |
|---|---|
| Verify published results | Git and Python 3 |
| Run software validation tests | Python and scientific libraries |
| Retrain models and repeat benchmarks | Perlmutter, EAMv2 data and an allocation |

### Step 1 — Clone the repository

```bash
read -r -p "Repository clone URL: " REPO_URL
git clone "$REPO_URL" geopc-work
cd geopc-work
```

Confirm that the repository contains the following directories.

```text
geopc-pm/
geopc-research/
geopc-next/
gpu-launcher/
memscale-e3sm/
results/
```

### Step 2 — Verify all published experimental results

```bash
python3 -B verify.py
```

Expected final output:

```text
PASS - all 13 reports verified
```

This checks report integrity, completion records, SHA-256 checksums,
scientific evaluation results and paired observation-seed statistics.

No supercomputer allocation or atmospheric dataset is required.

### Step 3 — Reproduce the headline numerical results

Run the following from the repository root.

```bash
python3 - <<'CHECK'
import csv

for stage in ["world1", "world5", "world10"]:
    print("\n", stage.upper())
    with open(f"results/tables/{stage}/overall.csv") as f:
        rows = {r["method"]: r for r in csv.DictReader(f)}

    print(f"{'Method':25s} {'RMSE':>9} {'NLL/d':>9} {'CRPS':>9}")
    for name, r in rows.items():
        print(f"{name:25s} {float(r['rmse_mean']):9.4f}"
              f" {float(r['joint_nll_per_dim_z_mean']):9.4f}"
              f" {float(r['crps_z_mean']):9.4f}")

    for metric in ["rmse_mean", "crps_z_mean"]:
        baseline = float(rows["pc_value"][metric])
        geopc = float(rows["geopc"][metric])
        print(metric, "improvement", f"{100*(1-geopc/baseline):.2f}%")
CHECK
```

Expected ten-year improvements over value-only PC:

| Metric | Improvement |
|---|---:|
| RMSE | 3.84% |
| CRPS | 5.46% |

The calculation uses the unrounded published CSV values.

### Step 4 — Download the trained models

All six frozen model archives are available in
the Releases tab under `frozen-models-v1`.

Using GitHub CLI:

```bash
mkdir -p frozen-models

gh release download frozen-models-v1 \
    --pattern 'models-*.tar.gz' \
    --dir frozen-models

ls -lh frozen-models/
```

Verify archive integrity.

```bash
for model in frozen-models/*.tar.gz; do
    gzip -t "$model" && echo "PASS $model"
done
```

| Archive | Experiment |
|---|---|
| models-pilot-63472498.tar.gz | One-year regional |
| models-world-63503295.tar.gz | One-year global |
| models-pilot-63504279.tar.gz | Five-year regional |
| models-world-63504281.tar.gz | Five-year global |
| models-pilot-63504299.tar.gz | Ten-year regional |
| models-world-63504301.tar.gz | Ten-year global |

Extract each archive into its own directory.

```bash
for model in frozen-models/*.tar.gz; do
    dest="${model%.tar.gz}"
    mkdir -p "$dest"
    tar -xzf "$model" -C "$dest"
done
```

The archives include frozen weights, training histories,
validation metrics and experimental configuration.

### Step 5 — Install dependencies and run software tests

For local CPU validation, use Python 3.12 in a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip

python -m pip install numpy scipy pandas xarray netCDF4 cftime pytest

python -m pip install torch \
    --index-url https://download.pytorch.org/whl/cpu
```

Run the preprocessing tests.

```bash
(cd geopc-pm && python -m pytest -q tests)
```

Run the model and inference tests.

```bash
(cd geopc-research && python -m pytest -q tests)
```

Expected results:

| Test suite | Passing tests |
|---|---:|
| Data preparation | 16 |
| Model and inference | 11 |
| Total | 27 |

These tests use software fixtures. The scientific evaluation uses
real EAMv2 simulation output.

### Step 6 — Configure Perlmutter

The remaining steps require an authorized NERSC allocation.

Check available resources.

```bash
iris
showquota
echo "$PSCRATCH"
```

Check the scientific computing environment.

```bash
(
    source geopc-pm/env.sh
    python -c "import xarray, netCDF4, cftime, numpy, scipy"
)

(
    module load pytorch
    python -c "import torch, numpy, scipy, mpi4py; print(torch.__version__)"
)
```

The original training environment used:

| Dependency | Version |
|---|---|
| Python | 3.12.13 |
| PyTorch | 2.13.0+cu130 |
| NumPy | 2.4.4 |
| SciPy | 1.18.0 |

### Step 7 — Locate the original EAMv2 dataset

Dataset identifier:

```text
e3sm-v2-climsst-180x360-gaussian
```

Original shared Perlmutter location:

```bash
export EAM_ROOT=/global/cfs/cdirs/m4492/gsharing/e3sm-v2-climsst-180x360-gaussian

ls -ld "$EAM_ROOT"
head results/archive_contents.txt
```

If the shared copy is unavailable, obtain the corresponding
NetCDF members through the
[official E3SM archive](https://docs.e3sm.org/e3sm_data_docs/_build/html/AITraining/simulation_data/simulation_table.html)
and update EAM_ROOT.

| Evaluation | Model years | Six-hourly snapshots |
|---|---|---:|
| One year | 0012 | 1,460 |
| Five years | 0012–0016 | 7,300 |
| Ten years | 0012–0021 | 14,600 |

The archive manifest identifies 744 monthly files. The ten-year
evaluation requires the first 120 monthly files.

No new E3SM simulation is required.

### Step 8 — Configure the original launchers

The archived launchers preserve the original experiment's job IDs,
allocation accounts, preparation fingerprints and directory paths.

For an independent rerun, copy the implementation directories into
a separate working area and configure the following references before
submission.

| File | Configuration to review |
|---|---|
| geopc-pm/year.sh | CPU allocation and start year |
| geopc-pm/common.py | Dataset location and scratch layout |
| geopc-research/run.sh | Preparation job ID, data path and allocation |
| geopc-research/data.py | SOURCE and SMOKE preparation fingerprints |
| geopc-research/experiment.py | One-year smoke-test directory |
| geopc-research/extend.sh | Preparation directory and previous pilot |
| geopc-next/next.py | Accounts, parent job IDs, paths and integrity checks |
| geopc-next/worker.sh | Working directories and job configuration |
| gpu-launcher/ | GPU allocation and 32-CPU shared GPU configuration |

Use the newly generated preparation provenance and job IDs when
configuring an independent run. Preserve the integrity checks.

The commands below document the original execution sequence.
Independent reruns require the configuration changes above.

### Step 9 — Prepare the one-year dataset

```bash
bash geopc-pm/year.sh
bash geopc-pm/year.sh status
```

This stage performs:

1. Manifest discovery and NetCDF inventory.
2. Thirty-day preprocessing validation.
3. Verification of all 33 atmospheric channels.
4. Hybrid-coordinate and grid verification.
5. Training-only normalization.
6. Chronological partitioning.
7. Regional block construction.
8. Sparse observation generation.

Expected preparation outputs:

```text
inventory/e3sm_inventory.csv
inventory/e3sm_metadata.json
inventory/records.csv
config/preprocessing.json
preprocessed/provenance.json
regional_blocks/
samples/
pilot_status.json
```

Wait for COMPLETED with exit code 0:0 and preparation status COMPLETE
before training.

### Step 10 — Train and evaluate the one-year regional pilot

```bash
bash geopc-research/run.sh pilot
bash geopc-research/run.sh status
```

The pilot evaluates region 8 using eight reconstruction methods.
Conditional inference is checked against brute-force calculations
before training and holdout evaluation.

The following observation settings are shared across methods.

| Setting | Value |
|---|---|
| Geometry | Distributed, clustered, random |
| Density | 2%, 0.5%, 0.1% |
| Maximum anchors | 4 |
| Search radius | 3,000 km |
| Training seed | 10 |
| Validation seed | 11 |
| Test seeds | 100–104 |

### Step 11 — Run the one-year global evaluation

After the regional pilot completes:

```bash
bash geopc-research/run.sh world
bash geopc-research/run.sh status
```

This expands evaluation to all 12 geographical regions and adds
regional nearest-expert and regional mixture comparisons.

### Step 12 — Run the five-year evaluation

Submit each stage after its prerequisite completes.

```bash
bash geopc-research/extend.sh 5y prepare
bash geopc-research/extend.sh 5y prep-status
```

```bash
bash geopc-research/extend.sh 5y pilot
bash geopc-research/extend.sh 5y status
```

```bash
bash geopc-research/extend.sh 5y world
bash geopc-research/extend.sh 5y status
```

### Step 13 — Run the ten-year evaluation

```bash
bash geopc-research/extend.sh 10y prepare
bash geopc-research/extend.sh 10y prep-status
```

After preparation completes:

```bash
bash geopc-research/extend.sh 10y pilot
bash geopc-research/extend.sh 10y status
```

After the regional pilot completes:

```bash
bash geopc-research/extend.sh 10y world
bash geopc-research/extend.sh 10y status
```

The original ten-year global job used an 18-hour limit through the
continuation launcher. The standalone launcher defaults to 10 hours
and may require checkpoint resumption or a revised wall-time limit.

### Step 14 — Reproduce the GPU and MPI benchmarks

The original continuation workflow manages dependencies between
scientific experiments and systems benchmarks.

Use this workflow instead of manually submitting duplicate stages.

Inspect the planned jobs first.

```bash
bash geopc-next/run.sh plan --long
```

After configuring the new job references and checking the allocation,
submit the continuation workflow.

```bash
bash geopc-next/run.sh all
```

The original shared GPU submission required 32 CPUs per GPU.
The corrected launcher is preserved in gpu-launcher.

```bash
bash gpu-launcher/run.sh start
```

Submit the corrected GPU launcher only if the GPU stage has not
already been submitted successfully.

Monitor and collect the jobs.

```bash
bash geopc-next/run.sh status
squeue --me
bash geopc-next/run.sh collect
```

The MPI benchmark compares direct and tiered access on identical
regional validation blocks using 1, 2, 4 and 8 CPU nodes.

It checks prediction equivalence and measures throughput, model
loading, data access, inference, communication and memory usage.

### Step 15 — Compare reproduced results

Use the following published reference values to check the new runs.

| Experiment | Test queries per method | GeoPC RMSE |
|---|---:|---:|
| One-year regional | 37,980 | 0.7426 |
| One-year global | 455,760 | 0.6225 |
| Five-year regional | 195,660 | 0.5725 |
| Five-year global | 2,347,920 | 0.5343 |
| Ten-year regional | 392,760 | 0.5982 |
| Ten-year global | 4,713,120 | 0.5310 |

Inspect the corresponding published tables.

```bash
cat results/tables/world1/overall.csv
cat results/tables/world5/overall.csv
cat results/tables/world10/overall.csv
cat results/tables/gpu/gpu.json
cat results/tables/mpi8/scaling.csv
```

Validate a newly generated scientific report using its actual path.

```bash
python3 geopc-research/review.py /path/to/new-report.zip
```

Compare the full-precision metrics, test counts, observation seeds
and calibration statistics. Hardware timing and floating-point
results may vary across environments.

### Additional implementation documentation

- [Data preparation guide](geopc-pm/README.md)
- [Model training and evaluation guide](geopc-research/README.md)
- [Extended experiments and MPI guide](geopc-next/README.md)
- [Published experimental reports](results/)
- Frozen models in the Releases tab under `frozen-models-v1`

## Systems evaluation

The NVIDIA A100 benchmark measured approximately 3.36× faster
median execution for the tested CUDA inference workload.

| Nodes | Direct rows/s | Tiered MPI rows/s |
|---:|---:|---:|
| 1 | 4,113 | 4,112 |
| 2 | 8,440 | 8,443 |
| 4 | 16,812 | 16,720 |
| 8 | 24,878 | 24,566 |

The tiered MPI implementation evaluates managed block access.
The original distributed MemScale runtime remains unverified.
These measurements do not establish a MemScale speedup.

## Reproducibility scope

This repository preserves the research implementation, tests,
experimental configuration, collected reports and numerical results.
Frozen model archives are distributed separately through GitHub Releases.
The original simulation data remains available through its source archive.

## Optional validation archives

Optional model weights, validation predictions and an incomplete test snapshot are available in the Releases tab under `capacity-validation-v1`. The code and summary checks above work without those downloads.
