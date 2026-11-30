# Decisions and deviations

Every default taken where the project specification left a choice open, and
every deviation from it, with the reason. Numbers quoted from exploratory runs
are recorded so that the reasoning can be checked. Reported results are in
`docs/RESULTS_SUMMARY.md` and `results/summary.json`.

## Frozen targets

0. **The acceptance targets (`targets:` in `configs/default.yaml`) were frozen
   at commit `1f175e4`**, before E0 or any experiment ran. They have not
   changed since; `git log -L '/^targets:/,+12:configs/default.yaml'` shows the
   history of that block. Other config values (load box, lid coefficient,
   production mesh) were set during E0 as recorded below; none of them is a
   target.

## Environment

1. **OpenFOAM 12 (openfoam.org), Ubuntu 24.04 apt package `openfoam12`,
   build `12-86e126a7bc4d`**, the installation already used by the author's
   `pcm-bayescal` project.
2. **Keywords checked against the installed sources.** `foamMultiRun` with
   `regionSolvers { fluid fluid; solid solid; }` (tutorial
   `multiRegion/CHT/coolingCylinder2D`); the fvModel is named
   `solidificationMelting` in OpenFOAM 12 (keywords `Tsol`, `Tliq`, `alpha1e`,
   `L`, `relax`, `thermoMode`, `rhoRef`, `beta`, `Cu`, `q` in
   `src/fvModels/general/solidificationMelting/solidificationMelting.C`);
   `externalTemperature` accepts `q`, `h` and `Ta` as `Function1` of time
   (`externalTemperatureFvPatchScalarField.C`); the `square` `Function1` has
   `amplitude`, `frequency`, `start`, `level`, `markSpace` and is on for a
   fraction markSpace / (1 + markSpace) of each period (`SquareI.H`); the
   `solid` module limits the time step by `maxDi` (default 1), which is set
   to 1e9 here because the solid conduction is implicit.
3. **Python 3.11 with uv**, versions pinned in `uv.lock`; torch is the CPU
   build from the PyTorch CPU index. `threadpoolctl` is declared because the
   CLI limits BLAS to one thread while solver processes run.
4. **3 concurrent serial runs** on a 2-core, 4-thread laptop CPU (Intel
   i7-6820HQ), as chosen by the user. The 2D cases are too small to gain from
   MPI.

## Reused code

5. **From `pcm-bayescal` (copied and adapted, no dependency):** the typed YAML
   config loader (`config.py`), the content-addressed result cache
   (`cache.py`), the thread-pool runner with retries and per-run logs
   (`runner.py`), the OpenFOAM output parsers and restart de-duplication
   (`postprocess.py`), the Jinja2 case rendering, the Neumann solution
   (`verification.py`), the 1D Stefan case files (`cases/stefan1d_template`,
   now a standalone single-region case), the plotting style and the CI file.
   The GP surrogate was rewritten for scalar outputs; the PCA emulator was not
   reused.

## Model set-up

6. **Two regions from one block mesh.** `blockMesh` builds six blocks with
   cell zones `solid` and `fluid`; `splitMeshRegions -cellZones -overwrite`
   creates the regions and the `mappedWall` interfaces `solid_to_fluid` and
   `fluid_to_solid`, which carry `coupledTemperature`. The fin and PCM meshes
   are conformal at the interface.
7. **The lid is modelled as a 1 mm aluminium plate (deviation).** The
   specification describes the top as "fin tip and PCM top, assumed covered by
   a thin conductive lid that is not modelled", with convection applied there.
   Applying h separately to the fin tip and the PCM top was tried first: with
   no lateral conduction in the top surface, most heat leaves through the fin
   tip (area fraction 1 - phi), so the rejection area depends on phi and the
   thermal time constant spans several cycles. Mid-range design (phi = 0.7,
   pitch = 8 mm, q = 12.5 kW/m^2, D = 0.5), medium mesh, cycle peaks of the
   base temperature (degC), last value from an incomplete cycle
   (`data/processed/exploration/lid_bc_runs.txt`):

   | h (W/(m^2 K)) | cycle peaks |
   |---|---|
   | 25 | 63.9, 81.6, 121.7, 154.6, 181.6 |
   | 150 | 61.4, 69.4, 82.4, 91.7, 94.4 |
   | 300 | 59.6, 63.8, 66.4, 70.4, 75.4, 78.1 |

   A thin conductive lid spreads heat across the cell, which a 1 mm aluminium
   plate in the solid region represents directly at the cost of about 2% of
   the aluminium heat capacity. The convective condition sits on the top of
   the lid. The PCM top is then a no-slip wall coupled to the lid.
8. **Constant-density PCM, buoyancy through the Boussinesq source of
   `solidificationMelting`** (as in `pcm-bayescal`), sensible internal energy
   with Cv = cp, one set of PCM properties for both phases, laminar flow,
   pressure reference 0 Pa.
9. **Base temperature** is the area average of T over the heated base
   surface (patch `heater`), written every time step.
10. **Run protocol.** The case is advanced one period at a time
    (`startFrom latestTime`, `endTime` raised by P). After each period the
    base-temperature series is parsed; the run stops when the change of the
    cycle peak is below 0.05 K (at least 2 cycles) or at 15 cycles. Field
    writes are kept only for the latest cycle (4 per cycle).
11. **Square-wave heat flux.** `externalTemperature` with `q square` and
    amplitude = level = q/2, markSpace = D/(1 - D). Time steps do not land
    exactly on the switch times; the heat input used in the energy balance is
    the integrated heater flux the solver actually applied.
12. **Energy balance** over the final cycle: heat in through the heater
    against heat out through the lid top (the criterion of the
    specification). The full closure including the change of stored sensible
    and latent energy is also reported.
13. **"No phase change in the final cycle"** means a final-cycle amplitude of
    the PCM-average liquid fraction below 0.01. This threshold was set before
    the corner runs of E0.

## Load box and lid coefficient (E0 activity rule)

14. **The specified loads give no periodic phase change.** With h = 25
    W/(m^2 K) the mean input q D of 1 to 16 kW/m^2 can only leave through the
    lid with a temperature rise q D / h of 40 to 640 K, so the PCM ends fully
    liquid (h = 25 run above). The specification asks to adjust q and h
    before the campaign when more than 20% of the corner and centre runs show
    no phase change.
15. **Screening of q and h.** A conduction-only screening model (lumped
    aluminium node, 1D enthalpy PCM slab across the half-gap, lid at the
    aluminium temperature; a scratch script, not part of the pipeline) showed
    that no single h gives phase change at most corners for q in [5, 20]
    kW/m^2: 12 of 17 inactive at h = 200, 13 of 17 at h = 100, 15 of 17 at
    h = 300. The duty-cycle range alone spans a factor 4 in mean input. Higher
    h with stronger pulses, where the pulse swing straddles the melting point,
    gave 0 of 17 inactive for h = 1000 and q in [50, 100] kW/m^2.
16. **CFD probes corrected the screening model.** The lumped model ignores
    conduction along thin fins. CFD at h = 1000 (coarse mesh) gave a base
    peak of 233 degC and a fully liquid PCM at the hot corner (phi = 0.9,
    pitch = 12 mm, q = 100 kW/m^2, D = 0.8). A colder lid keeps a melting
    front between the hot fin and the lid even at hot corners. CFD at
    h = 3000: hot corner active (liquid fraction 0.81 to 1.00 over the final
    cycle); low corners (phi = 0.5, D = 0.2) at q = 50 kW/m^2 peaked at
    54.0 and 54.7 degC with no melting, and at q = 60 kW/m^2 (pitch 12 mm)
    peaked at 60.0 degC with a liquid-fraction amplitude of 0.031.
17. **Chosen: h = 3000 W/(m^2 K) and q in [60, 100] kW/m^2** (6 to 10
    W/cm^2 pulses); D, phi and pitch ranges as specified. h = 3000 W/(m^2 K)
    corresponds to a liquid-cooled lid. The E0 corner check below is the
    acceptance test of this choice. The mid-range point, the E4 load and the
    snapshot designs use q = 80 kW/m^2, the centre of the new range (the
    specification's 12.5 kW/m^2 was the centre of the old range).

## Unsteady convection and the periodic criterion

18. **Hot, mostly liquid designs have cycle-to-cycle peak variations of
    about 0.5 K that do not decay.** Hot corner (phi = 0.9, pitch = 12 mm,
    q = 80 kW/m^2, D = 0.8, h = 3000, coarse mesh): peaks 141.6, 142.1, 141.9,
    141.6, 141.2, 141.8, ... over 15 cycles at a Courant limit of 2; with a
    Courant limit of 1 the peaks were 140.2, 141.2, 141.0, 141.6, 141.4, 140.4,
    so the variation is not a time-step artefact. It is attributed to unsteady
    natural convection in the melt (gap Rayleigh number of order 1e5). The
    0.05 K criterion is kept unchanged. Such runs either reach 15 cycles and
    are excluded, or meet the criterion when two consecutive peaks happen to
    agree; in the latter case the reported T_peak is one realisation of a
    fluctuating quantity and the GP white-noise term absorbs the spread.

## Time step

19. **Time-step levels are pairs (maximum time step, maximum Courant
    number):** "large" = (1.0 s, 2) and "small" = (0.5 s, 1). The melt
    convection limits the step through the Courant number; a limit on the
    time step alone would not change the cost or the accuracy of convective
    phases.

20. **Mesh study averaged over cycles (decided before the averaged
    comparison was computed).** At the mid-range point the cycle peaks of a
    single setting vary by up to about 0.3 K from cycle to cycle on the medium
    mesh (medium mesh, small step, standard protocol: 84.53, 84.76, 84.52,
    84.86, 84.59, 84.84, 84.58, 84.52, 84.53 degC), the same size as the
    0.3 K tolerance. Comparing single final cycles would mostly compare
    noise. Each setting of the study therefore runs 10 cycles and the
    comparison uses the mean of the last 6 cycle peaks and swings, with the
    unchanged tolerances (0.3 K, 3%). The single final-cycle comparison is
    reported next to it in `docs/RESULTS_SUMMARY.md`.
21. **A third time-step level (0.25 s, Courant number 0.5) on the coarse mesh
    (added after the two-level results were seen).** With two levels the
    smaller step can never be compared with a smaller one, so a setting using
    it could not pass. The two-level results were: large against small step,
    0.15 K on the coarse mesh and 0.31 K on the medium mesh; coarse against
    medium mesh, 0.46 K at the large step and 0.000 K at the small step. The
    extra run gives the small step on the coarse mesh a finer comparison. It
    adds verification and changes no tolerance.
22. **Production setting: coarse mesh, small time step** (cheapest setting
    that passes both comparisons). On the coarse mesh the melt-convection
    Courant limit rarely binds, so the small step costs about 10% more than
    the large one (about 10 s per cycle at the mid-range point).
23. **L = 0 is represented by L = 1 J/kg.** `solidificationMelting` divides by
    L (line 199 of `solidificationMelting.C`) and stopped with a
    floating-point exception at L = 0. With L = 1 J/kg the latent capacity is
    1/180 000 of the real one; the flow is still blocked below the solidus.
24. **Run time.** Two hot corner runs exceeded the 4 min per-run target
    (386 s and 517 s for 11 and 13 cycles; phi = 0.9, pitch = 12 mm, D = 0.8).
    The mean over the 17 corner and centre runs was about 85 s, so the
    campaign fits the 10 h budget with the full pool (160 + 60) and the
    coarse mesh is already the coarsest level allowed by the mesh check. The
    pool was not downscaled.
25. **OpenFOAM prints a warning that `system/functions` and the `functions`
    entry of `controlDict` both exist** and that the latter is ignored. The
    `controlDict` entry only includes `system/functions`, so the function
    objects are read once, from that file. Removing the redundant entry would
    change every cache key, so it was left.

## Surrogates and experiments (set before E2 and E3 ran)

26. **GP input scaling uses the fixed parameter box**, not training statistics,
    so the scaling does not change as points are added during active
    learning. Outputs are standardised with the training mean and standard
    deviation at each fit.
27. **Uncertainty sampling and IMSE use the T_peak GP** (the output of the
    pre-registered target). Uncertainty sampling maximises the latent
    (noise-free) variance; IMSE maximises the summed reduction of latent
    variance over the test inputs.
28. **N to target** is the first training size at which the test RMSE of
    T_peak is at or below the target; a seed that never reaches it counts as
    infinite, and the median is taken over seeds. The best strategy is the
    one with the lowest median N to target (ties broken by the final median
    RMSE). Wilcoxon tests are two-sided, paired by seed, on RMSE(T_peak).
29. **Only runs that reached the periodic steady state enter E2 to E5**
    (158 of 160 pool runs and 59 of 60 test runs). The E2 target range is
    computed from these 59 test outputs.
30. **E3 space-filling selection**: a greedy maximin subset of the pool,
    starting from a random pool point that depends on the seed; the GP and
    the ensemble of a given seed use the same subset, and the GP is refitted
    for each seed. The GP gate is evaluated on the median over seeds of the
    T_peak coverage at N = 64.
31. **Deep-ensemble settings** not fixed by the specification: Adam with
    learning rate 3e-3 and weight decay 1e-4, full batch, at most 3000
    epochs, patience 200 epochs, variance floor 1e-6 in standardised units,
    double precision. Members differ in initialisation and validation split.
32. **E4 load: q = 80 kW/m^2** (centre of the adjusted q range, item 17).
33. **Addition (not pre-registered, computed after the E2 results were seen):
    the best strategy against maximin.** The specification compares each
    strategy with random. Because maximin is the natural non-adaptive
    baseline in a 4D box, `results/e2/e2.json` also reports paired Wilcoxon
    tests of the best strategy against maximin at the same N and the saving
    in N to target relative to maximin. It is computed from the stored
    curves (`e2_data_efficiency.resummarise`); no curve was rerun.
34. **Addition (not pre-registered, after the E4 optima were seen): optimum
    over the whole load box.** All three E4 optima lie at the lower bound of
    phi. To show whether this holds beyond the three load cases, `e4.json`
    also stores the GP-optimal (phi, pitch) on a 9 x 9 grid of (q, D) and
    GP slices of T_peak and fl_amp against phi at the smallest pitch.
35. **Stretch BO settings.** EI is maximised over 4096 Sobol candidates in
    (phi, pitch); candidates closer than 0.01 (unit-box distance) to an
    evaluated point are excluded. A first version without this exclusion
    proposed the same point from the third iteration on, and the cache
    answered those repeats without new CFD; the exclusion makes every
    iteration a fresh run. Runs that do not reach the periodic steady state
    are kept in the history but left out of the BO GP, as in the pool.

## Run times

36. **Measured wall times are upper bounds.** About the first half of the
    pool ran while two fine-mesh E0 runs used the same 4-thread CPU (five
    solver processes on four threads), and the machine was suspended once
    during the campaign. The suspend made two fine-mesh runs exceed their
    time limit; their retries then collided with a solver process that had
    survived the timeout, which led to the process-group fix in
    `simulators/openfoam.py` (`_bash`) and a longer limit (7200 s) for these
    one-off runs. No pool run failed. Total pool wall time: 4.6 h of solver
    time on 3 workers, under 2 h elapsed excluding the suspend.
