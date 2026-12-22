# GeoPC on Perlmutter

An independent implementation for the EAMv2 QT experiment. It uses the files already prepared by job 63282295. It launches no climate simulation. This distribution contains source, software checks, and a preparation audit. Model weights, real training arrays and experimental scores are produced only on Perlmutter.

## First submission

Download `geopc-research.zip` to your Windows Downloads folder. Run in PowerShell.

```powershell
scp "$env:USERPROFILE\Downloads\geopc-research.zip" YOUR_USERNAME@perlmutter.nersc.gov:~/
ssh YOUR_USERNAME@perlmutter.nersc.gov
```

Run these commands in a fresh Perlmutter login shell.

```bash
cd "$HOME" && unzip -q geopc-research.zip && cd geopc-research && bash run.sh pilot
```

The first submission requests one regular CPU node on m5289 for up to 180 minutes. The launcher looks for the existing files, checks current user and project balances with `iris`, displays `showquota` output, and tests the request with `sbatch --test-only`. It runs Python under `srun`. No installation or edit to the preparation, MemScale or CHIA repositories is performed. Only GeoPC submission IDs recorded here are queried for duplicate submissions.

* The normal `pilot` command does the 30-day reconstruction check, checks the one-year inputs, fits eight methods, validates them, freezes the protocol and weights, and evaluates the five final seeds in that order. It opens the holdout automatically after validation. Use `bash run.sh validate` in place of `pilot` for development that stops before the freeze. Run `pilot` later with the same code and environment to finish.
* If the site module changes, inspect `module avail pytorch` and use `GEOPC_MODULE=pytorch/VERSION bash run.sh pilot` with an available version. An existing compatible interpreter can be selected with `GEOPC_PYTHON=/absolute/path/to/python`. Python 3.10+, PyTorch 2.x, NumPy and SciPy are required. Use a fresh shell if another conda or pixi environment conflicts. The jobs suppress user-site package injection. No GPU is needed for this stage.
* Use the following read-only command from any Perlmutter login. It prints the Slurm state, recent log, task status and any completed report path.

```bash
bash "$HOME/geopc-research/run.sh" status
```

If the job times out, resubmit the same action. A longer allocation can be requested with `WALL_MINUTES=240 bash "$HOME/geopc-research/run.sh" pilot`. A live submission is checked before each new request. Epoch checkpoints include optimizer state and best weights. Each completed prediction block and input cache has a checksum. The frozen model digests and validation digest must match on resume. Leave code, versions and data unchanged during a run. Investigate a failed integrity check before retrying.

Look for Slurm `COMPLETED`, exit code `0:0`, `stage = COMPLETE`, and the successful ZIP review. A completed preparation or a `VALIDATION_ONLY` report does not establish model performance. The report is copied to `$HOME/geopc-results/geopc-pilot-JOBID.zip` and the frozen artifacts to a separate archive. Use the new numeric job ID printed by the launcher, never 63282295. From Windows PowerShell, after the job completes, run

```powershell
$jobId = Read-Host "New pilot job ID"
scp "YOUR_USERNAME@perlmutter.nersc.gov:~/geopc-results/geopc-pilot-$jobId.zip" "$env:USERPROFILE\Downloads\"
```

If the home copy failed, use the scratch report path printed by `status`. The small report is sufficient for result review. It contains scores, protocol, digests, checks, fit histories, source and block manifests. Full predictions and masks stay in scratch. The standalone `python3 review.py /path/to/geopc-pilot-JOBID.zip` rechecks ZIP integrity, paired counts, final seeds, finite primary metrics, validation digest and seed reductions.

## Scientific scope

* The existing postprocessed EAMv2 run uses perpetual 2010 forcing and a repeating annual SST cycle. This is a climate-model reconstruction experiment. It cannot validate against observations or measure transient historical climate skill. The inventory found 744 monthly files spanning model years 0012–0073. Year 0012 provides 1,460 six-hour records on a 180 × 360 Gaussian grid. See `preparation-audit.json` for the supplied report digest, timestamps, masks, invalid entries and interface coefficients.
* The 33 channels are eight layers each of T, U, V and **specific total water QT**, followed by PS. The moisture data are wet mass fractions including condensate. A vapor-specific Q comparison requires a different product or a validated vapor derivation. State this change in the manuscript. The inspected interface coefficients A are already in Pa. Interface pressure is A + B × local surface pressure. Layers are indexed 0–7. No constant pressure is assigned to them.
* Prepared data are read from `$PSCRATCH/geopc-e3sm/1y-QT-12-3351bf21` as prepared NumPy blocks, with integrity and layout checks. The project writes separately to `$PSCRATCH/geopc-research/0012-QT/r08`. The 30-day training sample drives a conditional inference check and the first 64 validation targets drive an OI scoring check. A second brute-force check uses a four-anchor training example from the full period before any fitting.
* Training covers Jan 1 00 through Sep 13 06 model time, validation Sep 15 12 through Nov 7 00, and testing Nov 9 06 through Dec 31 18. The split has 1,022 / 211 / 211 steps plus two eight-step gaps. Training normalization used 66,133,494 valid profiles. Invalid columns were excluded, including negative total water. Zeros use log(QT + 10⁻⁶ kg/kg), followed by standardization. Season and month tables cover the dates actually present. The one-year test cannot establish year-round skill.
* Region 8 covers the northern band from 30°N and the longitude sector from 180°W to 90°W. Anchors can come from anywhere. The original distributed, clustered and random masks contain 1,296, 324 or 65 observed grid columns (2%, 0.5%, 0.1%). Each condition samples four valid unobserved targets per timestamp. Up to four distinct nearest observed columns lie within 3,000 km. Features are distance divided by 3,000, east and north projections, cosine of the central angle and slot presence. The reader checks target exclusion, mask support, nearest ranks and spherical features.
* Training and validation use the stored seeds 10 and 11. Of 44,388 development targets, 11,736 have zero anchors. They stay in all tables. The five test seeds 100–104 give up to 7,596 query instances each or 37,980 per method. The mask generator also draws targets, so seed variability includes resampled target locations. Methods share exactly the same queries within each seed. The five seeds share the same time period and trained models. They do not represent independent climate years or independent fits.
* Predictions are anomalies around a training-only monthly physical mean at each cell, shrunk toward that cell's full training mean by eight observations. Unseen months use the training mean at that cell. Cells with no valid training samples use the global training mean. This fallback applies to November and December in the one-year test. All methods share a per-channel residual RMS estimated from training examples. A sampled 6,000 training targets and 1,500 early-stopping validation targets are common to fitted pilot methods. Validation scores use the complete validation set. The primary mean weights sampled targets and standardized coordinates equally. It is not an area-weighted global climate statistic.

## Model definition

The supplied development ZIPs describe synthetic runs and hyperparameters. They contained no authoritative implementation or trained weights. This independent implementation follows the recorded dimensions and counts where available. Tree scopes, parameterization, baselines and evaluation details below are explicit research choices. Do not claim reproduction of unpublished original code based on matching counts. Compare against the authors' equations before claiming equivalence.

| Method | Predictive construction |
| --- | --- |
| seasonal_climatology | Training monthly reference and diagonal anomaly variance |
| idw | Inverse-square distance over available anomalies and training error variances by distance bin |
| oi_independent | Diagonal channel covariance, exponential spherical spatial correlation |
| oi_joint | Shrunk full 33 × 33 channel covariance and exponential spatial correlation. Both OI variants use training-selected length and 0.05 standardized observation-noise variance |
| neural | Masked inputs plus geometry, two 128-unit SiLU layers, diagonal heteroscedastic Gaussian |
| pc_value | Normalized sum-product circuit with learned constant sum weights |
| geopc | Same scopes and Gaussian leaves, geometry-conditioned sum logits |
| geopc_geoleaf | Geometry-conditioned sums and geometry-dependent low-rank leaf mean shifts |

The circuit represents a joint density over 33 target and 132 anchor coordinates. A depth-three binary tree has four repeated partitions, eight channels and rank-four Gaussian factors. Each repetition orders channels alongside corresponding anchors, with deterministic permutations and boundary shifts. Three padded coordinates are always marginalized. Leaf covariance is diagonal plus FFᵀ, with positive diagonal standard deviations floored at 0.05. The model has 449 sum and leaf nodes, 44,800 circuit parameters and 0 / 820,864 / 830,528 conditioning parameters for the three variants. The extra capacity matters when interpreting a difference.

Optimization uses the joint log density minus the log density of observed anchors. Absent slots are integrated out. Full-batch evidence is partitioned by presence pattern for small linear solves. Posterior leaf responsibilities come from derivatives of log evidence with respect to log leaf densities. Each target marginal retains its complete Gaussian mixture. The small diagnostic enumerates 128 induced paths for each of the 16 presence patterns and checks log probability, mean and variance against dense Gaussian conditioning. All three full circuits must ignore masked NaN values. Training uses Adam, learning rate 0.01, weight decay 10⁻⁵, gradient norm bound 5, batch 256, 15% slot dropout, up to eight epochs and patience three. The protocol is fixed before held-out evaluation.

## How to read the results

| File under metrics | Interpretation |
| --- | --- |
| overall.csv | All nine conditions pooled, one row per method |
| primary.csv | Pooled result and all geometry × density combinations, means and sample SD across seeds |
| test_per_seed.csv, test_summary.csv | Per-seed and reduced results by anchor count, distance, month, season and region |
| channels_per_seed.csv, channel_summary.csv | Per-variable and layer physical RMSE and MAE in K, m/s, kg/kg or Pa, plus calibration |
| paired_differences.csv | First named method minus second on identical per-seed strata |
| validation.csv, validation_channels.csv | Development results kept separate from test results |

VE = 1 − sum of squared errors / sum of squared errors of the training climatology. Negative values mean worse skill than this reference. Denominators effectively equal to zero yield undefined VE. Aggregate RMSE, MAE, VE, joint NLL per dimension, marginal NLL, CRPS and interval widths use the common standardized coordinates z, including log-transformed QT. NLL is in nats. The joint score uses the multivariate conditional density with the residual-scale Jacobian. The per-channel score uses the corresponding marginal. CRPS uses the exact finite Gaussian-mixture formula. Central 90% and 95% intervals use numerical inversion of the mixture CDF. Coverage is a fraction. Physical QT point forecasts use the shifted-lognormal mixture expectation including variance. The probability law permits a small negative physical tail down to −10⁻⁶ kg/kg, without post-hoc clipping.

For the scientific comparison read the paired GeoPC minus value-only results first, then the geometry-conditioned leaf change and the Joint OI comparison. Lower error, NLL and CRPS are favorable, higher VE is favorable, and coverage must be interpreted against nominal coverage together with width. Compare no-anchor and four-anchor strata separately. Missing strata are omitted. Single-seed SD is undefined. No confidence interval over independent years is implied.

## Optional stages

Run each explicitly after its prerequisite completes. Only the first pilot is requested by the default workflow. Check allocation and scratch capacity before expanding. Keep the previous code and model files intact. A scratch copy can be purged, so retain any necessary full predictions and inputs separately.

| Perlmutter command in the research directory | Scope |
| --- | --- |
| `bash run.sh world` | Separate all-region year run. Shared observations, four targets per core per condition and timestamp. Compares one global model to 12 GeoLeaf experts using 1,000 km overlap, nearest selection and a two-expert mixture |
| `bash run.sh gpu` | One GPU-node request under m5289_g after the region 8 CPU pilot. Runs CPU/GPU verification on training values, then compares a frozen GeoLeaf model on validation data and records three timings |
| `bash run.sh bench 1 direct` | After world training, one regional validation replay via direct preprocessed blocks. Repeat separately with 2, 4 or 8 nodes if available |
| `bash run.sh bench 1 memscale` | Same validation workload using direct and actual managed block access. Requires a real configured MemScale runtime |
| `bash extend.sh 5y prepare` | After the previous pilot, call the existing `$HOME/geopc-pm` manifest-based code for years 0012–0016. Re-check all inputs and learn new training statistics |
| `bash extend.sh 5y prep-status` | Inspect that separate preparation job |
| `bash extend.sh 5y pilot` | Train and evaluate from the checked five-year blocks. Follow with `bash extend.sh 5y status` and optionally `bash extend.sh 5y world` |
| `bash extend.sh 10y prepare` | Start the same sequence after the five-year pilot. The 20y sequence follows 10y. These periods overlap the earlier runs and each has a later chronological test |

World training takes a global draw of up to 72,000 rows and up to 6,000 rows per expert from its overlapping training support. The geographic gate weights the two nearest eligible cores by exp(−4 d / 1000 km) and normalizes the resulting weights. Global and regional models use the same periods, masks, normalization and evaluation targets. Their training samples and capacities differ. A later experiment informed by the first pilot's test scores needs a fresh test period for confirmatory claims.

The MPI job requires a Perlmutter-compatible mpi4py installation in the selected PyTorch environment. It assigns cores by region ID modulo rank count, one rank per node. It benchmarks the nearest-expert validation workload. Data staging and store population are recorded separately from steady-state passes. Metrics include model reads, block I/O, lookups, decoding, inference, checksum work, elapsed time, peak per-rank RSS and MPI gather plus synchronization (including imbalance). Three passes per access path are timed with alternating order. This measures replay of the preprocessed workload with filesystem caching possible. Prediction hashes must agree. Scaling uses median throughput relative to the same mode's one-node run. Rerun larger sizes if you replace the baseline.

The earlier repository README identifies `memscale_e3sm.store.MemScaleKV(client)` as an integration hook. The CPU scientific pilot needs no store. For a managed replay set `MEMSCALE_ROOT` to the actual project (default `$HOME/memscale-e3sm`) and `MEMSCALE_FACTORY` to an importable `module:function`. This function must accept `rank=...` and return a configured client for that wrapper. Its put/get/delete methods must preserve byte strings. Use a module outside this source tree and keep credentials out of source. Only job-specific keys are deleted. The benchmark distinguishes successful KV reads from misses and times fallback data reads. It cannot infer internal memory-tier hits. The actual client was unavailable during implementation. Never label the test double or a local Python dictionary as MemScale evidence.

## Local verification of the software

The tests create artificial inputs with a distinct source identifier. They cannot emit real experiment claims. The main program requires Perlmutter and a Slurm step for production execution. In a development Python environment with PyTorch, NumPy, SciPy and pytest, from this directory run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

For the optional artificial regional and MPI checks, select a new temporary directory name. The two MPI commands require an MPI development environment and mpi4py. The test is deliberately disabled on NERSC.

```bash
python -m tests.region_smoke /tmp/geopc-artificial
mpiexec -n 1 python -m tests.mpi_check /tmp/geopc-artificial/output
mpiexec -n 2 python -m tests.mpi_check /tmp/geopc-artificial/output
```

References include the [E3SM AI training data catalog](https://docs.e3sm.org/e3sm_data_docs/_build/html/AITraining/simulation_data/simulation_table.html), [NERSC PyTorch environment](https://docs.nersc.gov/machinelearning/pytorch/), [NERSC parallel Python](https://docs.nersc.gov/development/languages/python/parallel-python/) and [queue and charge policies](https://docs.nersc.gov/jobs/policy/).
