# Methods

All numbers below are read from `configs/default.yaml`. Deviations from the
original specification and the reasons for them are in `docs/DECISIONS.md`.

## 1. Physical model

**Unit cell.** A 2D vertical cell of a plate-fin heat sink: an aluminium base
(3 mm), one vertical aluminium fin (height 25 mm), paraffin filling the gap
between fins, and a 1 mm aluminium lid over the fin tips and the PCM. Both
vertical sides are symmetry planes: x = 0 is the fin mid-plane and x = W =
pitch / 2 is the gap mid-plane. The design variables are the PCM volume
fraction of the finned region, phi in [0.5, 0.9], and the fin pitch in
[4, 12] mm. The fin thickness follows as t_fin = (1 - phi) pitch.

**Loads.** The base bottom receives a square-wave heat flux: q for D P, then
0, with period P = 600 s, pulse flux q in [60, 100] kW/m^2 and duty cycle D
in [0.2, 0.8]. The top of the lid loses heat by convection, h = 3000
W/(m^2 K), to an ambient of 25 degC. Everything starts at 25 degC with the PCM
solid.

**Materials.** Paraffin: T_m = 55 degC, L = 180 kJ/kg, k = 0.18 W/(m K),
rho = 920 kg/m^3, c_p = 2890 J/(kg K), mu = 0.00506 Pa s, beta = 0.00058 1/K
(Crnjac, Siddiqui and Straatman 2025, Table 1). Aluminium: k = 200 W/(m K),
rho = 2700 kg/m^3, c_p = 900 J/(kg K).

**Equations.** The PCM region solves the laminar, constant-density
Navier-Stokes and energy equations with the enthalpy-porosity method (Voller
and Prakash 1987) through the OpenFOAM fvModel `solidificationMelting`: the
liquid fraction is linear in T over a 2 K mushy range centred on T_m, latent
heat enters as a source in the energy equation, a Carman-Kozeny sink
-Cu (1 - f)^2 / (f^3 + 1e-3) U with Cu = 1e5 kg/(m^3 s) stops the flow in solid
cells, and buoyancy enters as a Boussinesq source. The aluminium region solves
transient conduction. The regions are coupled by continuity of temperature
and heat flux (`coupledTemperature`) and solved by `foamMultiRun`
(OpenFOAM 12) with implicit Euler time stepping.

**Periodic steady state.** The case is advanced one period at a time. Cycle k
has a peak base-average temperature T_peak,k. The run stops when
|T_peak,k - T_peak,k-1| < 0.05 K (at least 2 cycles) or after 15 cycles; runs
that reach the cap are flagged and excluded. Outputs come from the final
cycle:
- T_peak: maximum of the base-average temperature,
- T_swing: its maximum minus its minimum,
- fl_amp: maximum minus minimum of the PCM-average liquid fraction,
- the base-temperature and liquid-fraction series on 121 phase points.

## 2. Verification (E0)

- **Stefan problem.** A 1D slab (0.1 m, 500 cells) of the same paraffin with
  a 0.1 K mushy range, initially at 23 degC, heated at x = 0 to 80 degC. The
  front position (liquid volume per cross-section) is compared with the
  two-phase Neumann solution at 1200, 2400 and 3600 s.
- **Mesh and time step.** Three uniform meshes (target cell sizes 0.30, 0.20,
  0.133 mm across the gap and 0.75, 0.50, 0.333 mm vertically; ratio 1.5)
  and two time-step levels (maximum step 1.0 s with Courant number 2; 0.5 s
  with Courant number 1), all six combinations at the mid-range point
  phi = 0.7, pitch = 8 mm, q = 80 kW/m^2, D = 0.5. A setting passes if T_peak
  changes by less than 0.3 K and T_swing by less than 3% against both the
  next finer mesh and the smaller time step. The cheapest passing setting is
  used for every production run.
- **Energy balance.** Over the final cycle of the mid-range run, heat in
  through the base against heat out through the lid, within 2%.
- **Latent-heat sanity check.** The same design with L = 0 must swing more.
- **Corner check.** The 16 corners of the (phi, pitch, q, D) box and its
  centre: run time, periodic convergence and phase-change activity
  (fl_amp >= 0.01). At most 20% of the 17 runs may show no phase change.

## 3. Simulation pool (E1)

160 training-pool points and 60 test points from two scrambled Sobol
sequences (different seeds) over the box. Each point is simulated once with
the production setting and cached (`data/processed/cache/openfoam/`). Gate:
at least 95% of the runs succeed and reach the periodic steady state. Only
those runs are used later.

## 4. Gaussian process

Kernel: constant x Matern 5/2 with one length scale per input (ARD) plus white
noise. Inputs are scaled with the fixed box, u = (x - low) / (high - low), then
standardised as for a uniform variable, z = (u - 1/2) / sqrt(1/12), so the
scaling does not change as points are added. Outputs are standardised with the
training mean and standard deviation. Hyperparameters maximise the marginal
likelihood (scikit-learn, L-BFGS-B, 3 restarts). Predictive intervals include
the white-noise variance. T_peak and T_swing have separate GPs (Rasmussen and
Williams 2006).

## 5. Data efficiency (E2)

Pool-based sequential design. For each of 20 seeds, 8 random pool points start
every strategy. Then one point is added at a time, up to 120 points:
- **random:** a uniform draw from the unused pool points;
- **maximin:** the unused point farthest (unit-box distance) from the used set;
- **uncertainty:** the largest latent predictive variance of the T_peak GP
  (Settles 2009);
- **IMSE:** the largest reduction of the summed latent posterior variance of
  the T_peak GP over the 60 test inputs, sum_t k(t, c)^2 / (k(c, c) + s^2).
  Only the test inputs are used, never their outputs.

After each addition both GPs are refitted; hyperparameters are re-optimised
when N - 8 is a multiple of 4 and kept otherwise. The test RMSE of T_peak and
T_swing is recorded at every N.

Pre-registered target: RMSE(T_peak) of 2% of the test-set range of T_peak,
computed once from the test outputs and written to `results/e2/target.json`
before any strategy runs. Reported: median N to reach the target per strategy
(first N at which the RMSE is at or below the target), the saving of the best
strategy against random, and paired Wilcoxon signed-rank tests of each
strategy against random at N = 24, 48 and 96 (paired by seed). Which strategy
wins is a finding, not a pass/fail criterion.

## 6. GP against deep ensemble (E3)

Training sizes N = 16, 32, 64, 120. For each size and each of 10 seeds a
greedy maximin subset of the pool is drawn, starting from a seed-dependent
random point; the GP and the ensemble are trained on the same points. Deep
ensemble (Lakshminarayanan, Pritzel and Blundell 2017): 5 MLPs with two hidden
layers of 64 SiLU units and two outputs (mean, log-variance), Gaussian
negative log-likelihood, Adam (learning rate 3e-3, weight decay 1e-4), full
batch, early stopping (patience 200 epochs) on a random 15% validation split
per member. The ensemble mean and variance are the moments of the equally
weighted mixture. Scores on the test set: RMSE, coverage of the central 90%
Gaussian interval and its mean width. Gate (GP only): median T_peak coverage
at N = 64 between 80% and 97%.

## 7. Design (E4)

Final GPs on all usable training-pool runs. At q = 80 kW/m^2 and
D = 0.25, 0.5, 0.75, minimise the GP mean of T_peak over (phi, pitch): an
81 x 81 grid, then L-BFGS-B from the best grid point. Fresh CFD runs at each
optimum and at the reference design (phi = 0.7, pitch = 8 mm) check the
result. Gate: the CFD T_peak at the optimum lies inside the GP 95%
predictive interval or within 0.5 K of the GP mean. The improvement over the
reference is the CFD difference.

## 8. Sensitivity (E5)

Sobol first-order and total indices (Sobol 2001; Saltelli et al. 2010) of the
GP mean of T_peak and T_swing over the full box, SALib Saltelli sampling with
N = 4096 base samples (40 960 evaluations), bootstrap confidence intervals
(200 resamples).

## 9. Stretch: sequential Bayesian optimisation

D = 0.5, q = 80 kW/m^2: 8 Sobol points in (phi, pitch), then 12 iterations
that each run fresh CFD at the maximiser of expected improvement over 4096
Sobol candidates, with a 2D GP refitted on all runs so far. Compared with the
pool-based optimum of E4.
