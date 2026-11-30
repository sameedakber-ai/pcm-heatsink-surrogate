# Walkthrough

A guided reading of the code, in the order the data flows. Each step names
the file, what to look for, and how to check it yourself.

## 0. Configuration: `configs/default.yaml`, `src/phs/config.py`

Every number lives in the YAML file. `config.py` turns it into frozen
dataclasses and refuses unknown or missing keys (`_build`) and inconsistent
values (`validate`). The block `targets:` holds the acceptance criteria; it
was frozen before any experiment ran (`docs/DECISIONS.md`, item 0).

Check: `uv run python -c "from phs.config import load_config; print(load_config('configs/default.yaml').targets)"`.

## 1. Geometry: `src/phs/geometry.py`

`cell_geometry(phi, pitch)` returns the unit-cell dimensions: fin
half-thickness xf = (1 - phi) pitch / 2, PCM half-gap phi pitch / 2, cell width
pitch / 2. `mesh_counts` turns a target cell size into cells per block edge.
`tests/test_geometry.py` checks that the PCM fraction of the finned region
equals phi and that invalid designs are rejected.

## 2. The CFD case: `cases/heatsink_template/`

Read in this order:
1. `system/blockMeshDict`: six blocks (base, fin, PCM, lid, each split at the
   fin face), cell zones `solid` and `fluid`, patches `heater`, `top`,
   `symFin`, `symGap`.
2. `0/solid/T`: the square-wave heater (`externalTemperature` with
   `q square`), the lid convection, `coupledTemperature` on the interface.
3. `constant/fluid/fvModels`: the enthalpy-porosity model
   (`solidificationMelting`).
4. `system/controlDict` and `system/functions`: `foamMultiRun` with the two
   region solvers, time-step limits, and the function objects whose output is
   parsed (base-average T, PCM-average liquid fraction and T, aluminium
   average T, heat flows through heater and lid).

Check: render one case and run it by hand.

```bash
uv run python - <<'PY'
from pathlib import Path
from phs.config import load_config
from phs.simulators.openfoam import CaseVariant, heatsink_context, render_case
cfg = load_config("configs/default.yaml")
render_case(Path("cases/heatsink_template"), Path("runs/manual"),
            heatsink_context(cfg, (0.7, 0.008, 80000.0, 0.5), CaseVariant()))
PY
```

then in `runs/manual`: `blockMesh`, `splitMeshRegions -cellZones -overwrite`,
`foamMultiRun` (one 600 s cycle).

## 3. Running a case to periodic steady state: `src/phs/simulators/openfoam.py`

`HeatSinkSimulator.run` returns a cached result or calls `_execute`, which
meshes, then advances the case one period at a time (`_set_end_time`,
`foamMultiRun` from the latest time), parses the base temperature, and stops
when the cycle peak changes by less than 0.05 K or after 15 cycles. `_parse`
computes the final-cycle outputs and the energy balance. The cache key
(`cache_key`) hashes the inputs, the rendered template values and the template
files, so any change to the case or the settings produces new runs.

## 4. Post-processing: `src/phs/postprocess.py`

Pure functions: parsers for the OpenFOAM output files, `merge_segments` for
the restart directories, `cycle_extrema`, `periodic_converged`,
`final_cycle_metrics`, `integrate_heat` and `cycle_energy`.
`tests/test_postprocess.py` exercises them on synthetic signals with known
answers and on a stored excerpt of real output (`tests/fixtures/`).

## 5. Verification: `src/phs/experiments/e0_verify.py`

The Stefan check compares OpenFOAM with `verification.neumann_front`. The mesh
and time-step study runs six settings for a fixed number of cycles and
compares the averages of the last cycles (`_compare`). Then the energy
balance, the L = 0 run and the 17 corner and centre runs.

## 6. The pool: `src/phs/experiments/e1_pool.py`

Two scrambled Sobol designs (`common.sobol_design`), one run each through the
thread-pool runner (`runner.run_jobs`), written to `data/processed/pool.csv`.

## 7. Surrogates: `src/phs/surrogates/gp.py`, `ensemble.py`

`GP.fit` scales inputs with the fixed box, standardises outputs and fits the
kernel with scikit-learn; with a kernel given it only refactors the Cholesky
factor. `predict` and `latent_cov` use that factor directly
(`tests/test_surrogates.py` checks equality with scikit-learn).
`DeepEnsemble.fit` trains the MLP members on the Gaussian negative
log-likelihood with early stopping; `predict` returns mixture moments.

## 8. Active learning: `src/phs/active_learning.py`

`run_curve` is the whole experiment for one strategy and seed: shared initial
points (`initial_indices`), refit, record test RMSE, pick the next point.
`imse_reduction` is the integrated-variance criterion; it sees only test
inputs. `tests/test_active_learning.py` checks that no strategy repeats a
point and that each is deterministic for a seed.

## 9. Experiments E2 to E5: `src/phs/experiments/`

- `e2_data_efficiency.py` writes the target to `results/e2/target.json`
  before running any strategy, then runs strategies x seeds in parallel
  processes and summarises (N to target, saving, Wilcoxon).
- `e3_gp_vs_ensemble.py` trains both models on the same maximin subsets.
- `e4_design.py` fits the final GPs, optimises per duty cycle
  (`optimize.grid_then_polish`) and runs the CFD checks; `run_bo` is the
  stretch goal.
- `e5_sensitivity.py` calls SALib through `sensitivity.sobol_indices`.

## 10. Report: `src/phs/report.py`, `src/phs/plotting.py`

`build_summary` collects every result file into `results/summary.json` and
the gate table. `README.md` and `docs/RESULTS_SUMMARY.md` are rendered from
`docs/templates/` with that file as the only source of numbers;
`check_docs` re-renders them and fails on any difference.

## Reproduce

```bash
make test      # unit + integration tests, analytic backend, no OpenFOAM
make report    # figures and documents from the committed results
make all       # everything; CFD results come from the committed cache
```
