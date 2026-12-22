# GeoPC capacity ablation on EAMv2

This supplement covers the ten-model-year validation comparison. It contains the independent model implementation, preparation code, software tests, the 11 reported pooled validation rows and an independent calculation of the reported contrasts. It omits machine logs, personal accounts, a full copy of the external simulation and incomplete test results.

## 1. Reproduce the reported contrasts in seconds

From the repository root, enter this directory and run the checks.

    cd capacity-control

    sha256sum -c SHA256SUMS
    python3 check_scores.py

This calculation uses the four full-precision scores transcribed from the pooled validation output. The CSV was checked against the frozen validation file. It holds standardized scores for one observation mask seed (11) and 942,624 queries per method. It does not estimate uncertainty across training runs. RMSE and CRPS reductions are 100 times (reference minus candidate) divided by reference. For joint NLL per dimension and marginal NLL, subtract the reference from the candidate. Lower scores are better.

| Candidate vs. reference | RMSE reduction | CRPS reduction | Change in joint NLL/d | Change in marginal NLL |
|---|---:|---:|---:|---:|
| GeoPC vs. matched PC | 3.19% | 4.94% | -0.070516 | -0.096455 |
| GeoPC vs. original value-only PC | 3.89% | 5.55% | -0.061014 | -0.096437 |
| Matched PC vs. original value-only PC | 0.73% | 0.65% | +0.009502 | +0.000018 |

The original PC has 44,800 parameters. The matched value-only circuit has 860,160 with 21 repetitions and 16 channels. GeoPC has 865,664. Parameter count alone appears insufficient to explain the validation gap. Width and repetition count also differ. This is a follow-up ablation, and part of the validation split informed checkpoint selection. Five-mask held-out results for the matched control are incomplete.

## 2. Recompute the pooled scores from saved predictions

This step needs NumPy and the separate validation.zip archive, when supplied. Leave it zipped. Use a working directory with sufficient space and I/O capacity. Verify the supplied file checksums first. If the archive is split, concatenate all consecutively numbered parts in order as described in the accompanying download instructions.

    python3 check_scores.py /path/to/validation.zip
    python3 check_scores.py /path/to/validation.zip --all

The first command reads the three circuit methods. The second reads all 11 methods. Each method must cover 936 region and time blocks. The code checks each saved digest, query identifiers, anchor masks, geometry and targets. It recomputes pooled RMSE from predicted means and truths, and averages the per-query saved CRPS and NLL contributions. A successful run prints PASS. This checks score aggregation without retraining. It does not independently recompute the predictive laws from model weights. The test snapshot, if provided separately, is incomplete and should never be pooled with validation.

## 3. Check implementation and reproduce the validation run

Use Python 3.12, NumPy, SciPy, PyTorch and pytest for the research modules. The preparation step requires NumPy, SciPy, xarray, netCDF4 and cftime. The original experiment used a Perlmutter CPU allocation with four PyTorch threads. Numerical results can depend on library versions. Run the small software checks before allocating a large job.

    (cd geopc-research && python3 -m pytest -q tests/test_research.py -k 'enumeration or value_only_and_leaves or crps_and_intervals')

These checks use artificial fixtures. They check conditional inference, parameter counts, geometry invariance and score calculations. The reported validation numbers come from EAMv2 output.

The E3SM project and Ai2 provide the [EAMv2 AI Training Dataset](https://docs.e3sm.org/e3sm_data_docs/_build/html/AITraining/simulation_data/simulation_table.html). Use the HPSS archive link and its archive_contents manifest for e3sm-v2-climsst-180x360-gaussian. Select model years 0012 through 0021. The data have perpetual-2010 forcing and a repeating annual sea surface temperature cycle. E3SM project model output is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived data use a 33-channel state with T, U, V and specific total water (QT) on eight hybrid layers plus surface pressure. QT includes condensate. Processing includes a log transform of QT with epsilon 1e-6, training-only standardization, sampling, masking and prediction. These are simulation results.

Run the following from this directory inside an authorized Perlmutter CPU allocation. Set EAM_ROOT to the staged NetCDF directory and EAM_MANIFEST to the local archive_contents file. Use a fresh scratch subdirectory and leave previously prepared runs untouched. Activate the E3SM Python environment before the preparation commands, and use the research Python environment with PyTorch for the last command. Several allocation windows may be needed. Save the printed paths between sessions.

    export PSCRATCH="$(mktemp -d "$PSCRATCH/review.XXXXXX")"
    echo "$PSCRATCH"
    export START_YEAR=12 MOISTURE=QT REGION=8 TARGETS_PER_TIME=4
    export PERIOD=1y
    python3 geopc-pm/locate.py
    srun -N 1 -n 1 -c 16 python3 -u geopc-pm/pilot.py
    export GEOPC_PILOT="$(python3 geopc-pm/locate.py path)"
    export PERIOD=10y
    python3 geopc-pm/locate.py
    srun -N 1 -n 1 -c 16 python3 -u geopc-pm/pilot.py
    export BASE="$(python3 geopc-pm/locate.py path)"
    echo "$GEOPC_PILOT" "$BASE"
    export GEOPC_PREP_JOB="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["job"])' "$GEOPC_PILOT/pilot_status.json")"
    export GEOPC_SMOKE_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_id"])' "$GEOPC_PILOT/smoke_30d/preprocessed/provenance.json")"
    export GEOPC_ONE_YEAR_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_id"])' "$GEOPC_PILOT/preprocessed/provenance.json")"
    srun -N 1 -n 1 -c 16 python3 -u geopc-research/experiment.py "$BASE" "$PSCRATCH/review-validation" --world --validation-only

Stop after any error and inspect the logs. Validate all data preparation stages before starting the research command. Compare the rows with geometry, fraction and stratum equal to all in review-validation/metrics/validation.csv. Also inspect validation_channels.csv. The chronological split has 10,220 training, 2,182 validation and 2,182 test snapshots with two eight-step gaps. All methods share query masks and targets. The three observation patterns are distributed, clustered and random, crossed with 2%, 0.5% and 0.1% density. Each target uses up to four valid anchors within 3,000 km. Training uses the common sampling and optimizer logic in training.py and experiment.py.

To remove machine-specific references, the review copy reads the pilot directory, preparation job and pilot fingerprints from the local preparation using environment variables. It uses a placeholder allocation in the budget test. Model equations and scoring logic are unchanged from the supplied capacity-control source. Recompute in a fresh directory because implementation fingerprints differ. This portable version runs the validation experiment directly inside an allocation. The original launcher can also be reconstructed below.

## 4. Reconstruct the historical Perlmutter run

The [applied patch](patches/capacity_control.patch) adds the matched model,
training, paired scoring, geometry-invariance and parameter-count tests,
and a separate output tag in the original launcher. The portable implementation
above already includes the scientific changes. Apply the patch once to the
original implementation only. This helper does that in a fresh copy.

From the repository root run the following. The helper prints the new source
directory and submits no jobs. Use an environment with the dependencies in
section 3 for the two focused tests.

```bash
work=$(bash capacity-control/rebuild.sh)
echo "$work"
(cd "$work" && python3 -m pytest -q tests/test_research.py -k 'test_enumeration or test_value_only_and_leaves')
```

The archived launcher expects the original preparation layout, a completed
five-year pilot, ten-year preparation and the ten-year region-8 pilot.
See [the main reproduction guide](../README.md#reproducing-the-experiments-on-perlmutter)
for site-specific paths and preparation identifiers. New sites should use
section 3 above. To reproduce the historical submission, set ACCOUNT to
your CPU allocation and use the following commands in the same shell.

```bash
export ACCOUNT="${ACCOUNT:?Set ACCOUNT to your CPU allocation first}"
GEOPC_TAG=capctl WALL_MINUTES=999 bash "$work/extend.sh" 10y world
bash "$work/extend.sh" 10y status
```

The full job writes to `world-capctl` and proceeds to testing after validation.
The 999-minute window expired during the first test mask. Resubmission with
the same source, environment, tag and inputs reuses verified frozen models
and completed prediction blocks. The reported table uses validation only.
