# GeoPC on Perlmutter | EAMv2 data and shared masks

This package ends after data preparation. It contains no E3SM model launcher, GeoPC replacement, calibration results, test evaluation, model training or GPU job. The development archive supplied a configuration and results only. Its source, grid size and reference column counts are excluded from the real-data path.

## Start the pilot

Copy geopc-pm.zip to your Perlmutter home directory. From a login node, extract to a new directory and submit one job.

```bash
cd "$HOME"
unzip -q geopc-pm.zip
cd "$HOME/geopc-pm"
bash year.sh
```

Run `bash year.sh status` from the same directory to see the latest job, its log tail and the current phase. A successful job returns Slurm COMPLETED, ExitCode 0:0, both phases in pilot_status.json and overall status COMPLETE. The log prints a small report ZIP under scratch. This ZIP contains the inventories, split indices and provenance. It excludes the data arrays, source search, account balances, job logs and model code. Copy essential data products off temporary scratch. The report includes study file paths and job IDs.

The job uses project m5289, 1 regular CPU node and a 60-minute limit for both phases together. It checks iris for positive project and per-user balances covering that limit, prints quota information and tests the Slurm request before submission. Budget roughly 15–20 GB of free scratch including the 30-day check. The limit is an initial estimate. If the job times out, resubmitting the same command reuses valid work. Use `WALL_MINUTES=90 bash year.sh` for a longer retry. Avoid changing any code while a job is running. For a different account use the generic launcher after setting the appropriate variables.

When dependencies are missing, the E3SM Unified CPU environment is loaded using the site setup script. Override EAM_ENV if that path changes. Python 3.10 or newer, NumPy, SciPy, xarray, cftime and netCDF4 are required. No packages are installed by the job.

## What is checked

The official [E3SM catalog](https://docs.e3sm.org/e3sm_data_docs/_build/html/AITraining/simulation_data/simulation_table.html) describes a 73-year F2010 run with prescribed 2010 forcing and a repeating annual SST cycle. The manifest reported by the user has 744 monthly members spanning simulation years 0012–0073. This is 62 years after spin-up, consistent with [Duncan et al. (2024)](https://doi.org/10.1029/2024JH000136). Only year 0012 is selected for this pilot. Header checks from the login node found all 1,460 six-hour timestamps, eight layers each of T, U, V and specific_total_water plus PS, and no Q_0. These initial checks do not establish valid payloads or model skill.

* The shared copy is /global/cfs/cdirs/m4492/gsharing/e3sm-v2-climsst-180x360-gaussian. The scripts first reuse $PSCRATCH/geopc-e3sm/raw_index/archive_contents.txt, retrieved from the official HPSS path. If missing, they look for the manifest on disk and then request only that file through hsi. No archive is fetched. File entries and byte counts are matched against the manifest. EAM_MANIFEST and EAM_ROOT can point to other staged copies of the same product.
* The first 30 days go under smoke_30d. The full model year gets a separate inventory and independent normalization. The 30-day sample is inside the year’s training period. Do not treat it as independent scientific validation.
* The inventory reads every selected channel at every selected timestamp on the compute node. The 1-year split has 1,022 training steps, 8 discarded steps, 211 validation steps, 8 discarded steps and 211 test steps. Gaps stay out of fitted statistics and model data blocks. Holdout data undergo integrity checking and the frozen transform only. Holdout masks and metrics remain off.
* A PASS applies only to the quantity named in the metadata. QT denotes specific total water including condensates. It cannot be relabeled as vapor-only specific humidity. The inventory checks all nine interface coefficients. Since ak is in Pa, use p_i = ak_i + bk_i * PS with PS in Pa. Each layer lies between interfaces i and i+1. Actual pressures vary with local surface pressure. No fixed pressure labels are assigned.
* All 33 channels must be usable for a column to participate. Masked and nonfinite data, negative humidity and invalid physical ranges are excluded. Zero moisture remains valid. Inspect moisture_negative, moisture_zeros, invalid_per_feature and min_complete_columns before scientific analysis. Negative values after filtering can introduce geographic sampling bias. No interpolation or silent correction is performed.
* Pilot convention for the eight moisture channels is ln(QT in kg/kg + 1e-6). The archive establishes log_q and eps_q, but the original source is needed to verify the exact transform and geometry encoding. Inverse moisture values require exp(x) - 1e-6 after undoing standardization. For predictive means in physical units, integrate over the predictive distribution. Back-transforming its mean alone is generally biased.
* Normalization is a per-channel unweighted mean and population standard deviation over complete training columns. It is shared across all conditions. This is separate from any seasonal climatology used to evaluate VE. A single year cannot provide every season independently in training and test. The year is a pipeline pilot.

## Outputs

The launcher prints the exact subdirectory of $PSCRATCH/geopc-e3sm. The configuration hash prevents mixing periods and quantities.

| Location | Contents |
| --- | --- |
| raw_index/manifest_map.csv | Mapping of disk files to HPSS members and byte comparisons |
| inventory/e3sm_inventory.csv | File paths, size, dimensions, variables, calendar and selection status |
| inventory/e3sm_metadata.json | Full schemas, field definitions, missing values, hybrid coefficients, pressure bounds and provenance |
| inventory/records.csv | Decoded six-hour timestamps, source offsets, split and per-channel invalid counts |
| inventory/grid.npz | Original flattened latitude and longitude in degrees |
| config/preprocessing.json | Train-only means and scales, units, channel order and transform |
| preprocessed/provenance.json | Completed 28-step or shorter block IDs and SHA-256 digests |
| regional_blocks/layout.npz | Original grid coordinates, region IDs, offsets and reversible column order |
| regional_blocks/*.npz | Float32 state [time, region-sorted column, channel], raw PS_pa, valid masks, timestamps and record IDs |
| samples/*/manifest.json | Common observation definitions, block checksums and target counts by slot availability |
| samples/*/*.npz | Explicit sparse observed IDs, target IDs, anchor IDs, slot-presence flags and geometry |
| pilot_status.json | Completion state, counts and elapsed seconds by phase |

Blocks use 12 storage regions. Latitude boundaries are −30° and 30°, longitude sectors are 90° wide from −180°. Default target region 8 covers latitudes at least 30°N and longitudes from 180°W to 90°W. This provisional region definition must be reconciled with the original experts. Observations always span the globe. Use REGION=-1 for global targets when ready. Metadata and masks use original zero-based row-major IDs. For a valid ID j, look up the state at inverse_order[j]. Never use -1 as an array index.

The three densities yield 1,296, 324 and 65 observed columns on 64,800 grid cells, rounded to the nearest integer. Distributed masks rotate equal-area Fibonacci points and snap to valid columns. Clustered masks grow three caps from random spherical centers. Random masks sample valid column IDs uniformly without replacement. Masks are redrawn deterministically each timestamp. The target is sampled outside the observed set. A paired comparison reuses these exact arrays for every method.

Each mask has four sampled targets per time by default. The nearest four anchors within 3,000 km are selected globally by unit-sphere chord ranking with great-circle distances stored in km. Missing IDs use -1 and present=false. Zero-neighbor targets are counted. They require a documented prior or separate reporting. Relative geometry holds distance, projections on local east and north and the cosine of the central angle. Array prefixes use s{seed}_{geometry}_d{density_index}_. The density index follows [0.02, 0.005, 0.001]. Training and validation seeds are 10 and 11. Seeds 100 through 104 are reserved for future final evaluation.

## Separate actions and recovery

* `bash year.sh probe` runs a bounded read-only search for source paths, archives, local Git trees, MemScale store methods and a single candidate header. No checkout or transfer occurs. Review raw_index/source_candidates.json. No matches cannot establish the code is absent. CODE_ROOT adds one specific project directory.
* `bash year.sh inventory` submits only the full-year inventory. `bash year.sh prepare` and `bash year.sh samples` submit separate stages after a successful prerequisite. Each independent invocation has its own wall-time limit. The default combined job already runs these.
* `bash run.sh` defaults to probe, strict vapor Q, and a 30-day period. Generic options include START_YEAR, PERIOD, MOISTURE, ACCOUNT, REGION, TARGETS_PER_TIME and WALL_MINUTES. Use `START_YEAR=12 PERIOD=1y MOISTURE=Q bash run.sh probe` for a strict check before considering any vapor-only run.
* Restart with the same ZIP and configuration. The inventory records file size and modification time, hashes the manifest and caches selected window summaries. Prepared blocks and masks are hashed and rechecked on resume. If a source changes, rerun inventory. Never reuse a stale manifest to train. On errors inspect the stage, log and partial report before retrying.

## Handoff to the original code

Stop here until the original implementation is available. Check normalization, QT transform, overlap, expert assignment, conditional inference with missing slots and posterior moments by small-case enumeration on real training data. Use the same targets and masks for all comparisons. Do not use the 211 test steps for development. A MemScale storage adapter, GPU parity checks and MPI timings require the actual implementation. No acceleration claim follows from this data preparation.

The software tests use tiny artificial files, never scientific measurements. Run `python -m unittest discover -s tests -v` in a development environment. The development configuration in dev_reference.json records the supplied ZIP fingerprint separately from the real workflow.

References include [E3SM data access](https://docs.e3sm.org/e3sm_data_docs/_build/html/data_access.html), [Perlmutter batch jobs](https://docs.nersc.gov/systems/perlmutter/running-jobs/), [queue charges](https://docs.nersc.gov/jobs/policy/) and [scratch retention](https://docs.nersc.gov/filesystems/perlmutter-scratch/).
