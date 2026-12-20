# GeoPC — Geometry-Conditioned Probabilistic Circuits for Atmospheric Reconstruction

This repository contains the implementation, experimental configurations,
validation tests and results for sparse atmospheric reconstruction using
real EAMv2 simulation output on the NERSC Perlmutter supercomputer.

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
| Regional mixture | 0.5391 | 0.0094 | 0.2385 |

GeoPC improves RMSE by approximately 3.84% and CRPS by 5.46%
relative to the value-only probabilistic circuit.

Joint OI achieves the lowest RMSE. GeoPC achieves the lowest
joint NLL per dimension, while GeoLeaf achieves the lowest CRPS.

## Repository structure

| Directory | Contents |
|---|---|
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

Consult the individual implementation guides in execution order.

1. [Dataset preparation](geopc-pm/README.md)
2. [Model training and scientific evaluation](geopc-research/README.md)
3. [Extended evaluation and systems benchmarks](geopc-next/README.md)

The original launchers preserve the experimental environment.
Before submitting new jobs, configure the allocation account,
dataset location, working directories and job references.

The principal workflow is:

    bash geopc-pm/year.sh
    bash geopc-research/run.sh pilot
    bash geopc-research/run.sh world
    bash geopc-research/extend.sh 5y prepare
    bash geopc-next/run.sh plan --long

Check successful completion of prerequisite stages before proceeding.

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
