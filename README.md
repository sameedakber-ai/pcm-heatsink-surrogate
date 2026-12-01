# Data-efficient surrogates and design of a PCM heat sink under periodic heating

A conjugate CFD model (OpenFOAM 12) of a paraffin-filled aluminium plate-fin
heat sink under pulsed heating, run to a periodic steady state, is used to
measure how many simulations a Gaussian-process surrogate needs, whether
active learning reduces that number, how a GP compares with a deep ensemble
at small training size, and where the optimal PCM fraction and fin pitch lie
for different duty cycles.

## Motivation

A phase-change material (PCM) between the fins of a heat sink absorbs part of
each heat pulse as latent heat and releases it between pulses, which lowers
the peak temperature of the heated base. Replacing aluminium by PCM adds
storage but lengthens the conduction path from base to lid, so the best PCM
fraction depends on the load. Searching this trade-off with a surrogate
model needs many transient conjugate simulations, each run over several
heating cycles. The questions here are how few such runs a surrogate needs
for a given accuracy, and whether choosing the runs adaptively helps.

## Headline result

![Learning curves](results/figures/fig5_learning_curves.png)

*Test RMSE of the GP surrogate against the number of CFD runs, median and
interquartile range over 20 seeds, for four ways of choosing
the runs. Dotted line: the pre-registered target (2% of the
test-set range of T_peak).*

| Exp. | Criterion | Target | Value | Result |
|---|---|---|---|---|
| E0 | Stefan front error, 3 times | < 2% | 1.72% | pass |
| E0 | mesh: T_peak change to finer mesh | < 0.3 K | 0.000 K | pass |
| E0 | mesh: T_swing change to finer mesh | < 3% | 0.07% | pass |
| E0 | time step: T_peak change to smaller step | < 0.3 K | 0.094 K | pass |
| E0 | time step: T_swing change to smaller step | < 3% | 0.24% | pass |
| E0 | cycle energy balance (in vs out) | < 2% | 0.32% | pass |
| E0 | T_swing with L = 0 exceeds T_swing with PCM | L = 0 larger | 62.6 K vs 57.8 K | pass |
| E0 | corners + centre without phase change | <= 20% | 0/17 (0%) | pass |
| E1 | pool runs successful and periodic | >= 95% | 98.6% (158 + 59 usable) | pass |
| E2 | N to reach RMSE target (best strategy, median) | RMSE <= 1.79 K (no pass/fail) | imse: 26 | n/a |
| E3 | GP 90% coverage at N = 64 | 80% to 97% | 94% | pass |
| E4 | optimum check, D = 0.25 | inside GP 95% or within 0.5 K | CFD 69.13 °C vs GP 68.89 ± 2.85 °C | pass |
| E4 | optimum check, D = 0.5 | inside GP 95% or within 0.5 K | CFD 72.69 °C vs GP 72.44 ± 1.46 °C | pass |
| E4 | optimum check, D = 0.75 | inside GP 95% or within 0.5 K | CFD 73.46 °C vs GP 73.69 ± 1.78 °C | pass |

## Findings

**Data efficiency (E2).** With the GP surrogate, the median number of CFD
runs needed to reach the target RMSE of 1.79 K on T_peak
was 35 for random sampling,
29 for maximin space-filling,
26.5 for uncertainty sampling and
26 for the integrated-variance criterion (IMSE).
IMSE saves 26% of the runs against random sampling and is
better than random in paired tests at all three checkpoints (p =
0.002, 1.0e-04 and
1.0e-04 at N = 24, 48 and 96). Against the non-adaptive
maximin design the gain is smaller: 10%
fewer runs to the target, a lower RMSE at N = 24 (p =
0.004) and N = 48 (p =
0.014), and no difference at N = 96 (p =
0.985). In this smooth 4D problem, most of the
benefit comes from spreading the runs over the box; adaptive selection
helps mainly in the first few dozen runs. The comparison with maximin was
added after the results were seen ([DECISIONS](docs/DECISIONS.md), item 33).

**GP against deep ensemble (E3).** On the same space-filling training sets
the GP was more accurate at every size: test RMSE of T_peak
3.13, 1.74,
0.65 and 0.38 K at
N = 16, 32, 64, 120, against 5.85,
2.91, 1.35
and 1.06 K for the ensemble. At N =
64 the GP 90% intervals covered 94% of the
test points; the ensemble covered 99% with intervals
2.0 times
wider, so its uncertainty is conservative rather than calibrated at this
size. This is a small, smooth 4D problem with scalar outputs; it says nothing
about high-dimensional field surrogates, where deep models are the practical
choice.

**Design trade-off (E4).** At q = 80 kW/m^2 the GP
optimum lies at the smallest PCM fraction of the box, phi =
0.5, for all three duty cycles. The pitch at the optimum is
immaterial: the GP put it at the lower bound (4 mm),
and the 12 fresh CFD runs of the Bayesian optimisation at phi
close to 0.5 spread over pitches from
4.1 to 11.6 mm with
T_peak within 0.29 K. Fresh CFD runs at the GP optima
agree with the GP within
0.25 K and are
11.7, 11.9 and
13.7 K cooler than the reference design (phi =
0.7, pitch = 8 mm) for
D = 0.25, 0.5 and 0.75.

The optimal PCM fraction therefore does not shift with the duty cycle in
this load box. On a 9 x 9 grid of (q, D) covering the box the GP optimum is at
the lower bound of phi everywhere (100% of the
grid). The melt data point to the reason: at the optima the PCM-average
liquid fraction swings by 0.50,
0.74 and 0.82 over a cycle
without reaching 1, so even the smallest PCM volume is not used up. What
limits the buffering is the rate at which heat reaches the low-conductivity
paraffin, not the amount of it. Replacing PCM by aluminium lowers the
conduction resistance of the fin, L / (k (1 - phi)) per unit base area, and
the penalty for more PCM grows with the duty cycle because the mean heat
flow q D has to pass through the fin: along the GP slice at the smallest
pitch, raising phi from 0.5 to
0.9 raises T_peak by
50 K
at D = 0.25 and by
64 K
at D = 0.75 (Figure 7b). A shift towards more PCM is expected
where the latent capacity, not the heat path, limits the buffering, for
example with longer pulses or a more conductive PCM composite; such loads
were not simulated here.

![Design maps](results/figures/fig7_design_maps.png)

**Sensitivity (E5).** The total Sobol index of T_peak is
0.73 for phi, 0.26 for q,
0.03 for D and 0.002 for the pitch (T_swing:
0.70, 0.30, 0.01 and
0.008). The duty cycle matters little for the peak because the
cold lid (3000 W/(m^2 K)) returns the base close to ambient between
pulses, so the peak is set by the pulse itself. The pitch drops out because,
at fixed phi, both the fin thickness and the gap scale with the pitch.

**Sequential Bayesian optimisation (stretch).** With fresh CFD runs at D =
0.5, expected-improvement search reached T_peak = 72.66 degC
in 20 runs at phi = 0.500, pitch =
9.26 mm, against 72.69 degC at the
pool-based optimum (-0.02 K difference).

**Cost.** A pool run took 76 s of wall time on average;
one GP evaluation takes 0.17 ms, about
4.6 x 10^5 times faster.

## What was done

- **Model** ([methods](docs/METHODS.md#1-physical-model)): 2D unit cell
  (aluminium base, fin and lid, paraffin), enthalpy-porosity phase change
  with buoyant melt flow, square-wave heat flux at the base, convection at the
  lid, run cycle by cycle to a periodic steady state.
- **E0 verification** ([methods](docs/METHODS.md#2-verification-e0)): Stefan
  problem, mesh and time-step study, cycle energy balance, a zero-latent-heat
  check and the corners of the parameter box.
- **E1 pool** ([methods](docs/METHODS.md#3-simulation-pool-e1)): 160
  training-pool and 60 test runs from separate Sobol sequences, all
  cached.
- **E2 data efficiency** ([methods](docs/METHODS.md#5-data-efficiency-e2)):
  pool-based sequential design with random, maximin, uncertainty and
  integrated-variance (IMSE) selection, 20 seeds each.
- **E3 small-data surrogates** ([methods](docs/METHODS.md#6-gp-against-deep-ensemble-e3)):
  GP against a 5-member deep ensemble on the same maximin training sets.
- **E4 design** ([methods](docs/METHODS.md#7-design-e4)): GP-based
  minimisation of T_peak over PCM fraction and fin pitch for three duty
  cycles, each optimum checked by a fresh CFD run.
- **E5 sensitivity** ([methods](docs/METHODS.md#8-sensitivity-e5)): Sobol
  indices of T_peak and T_swing.
- **Stretch** ([methods](docs/METHODS.md#9-stretch-sequential-bayesian-optimisation)):
  sequential Bayesian optimisation with fresh CFD runs for one duty cycle.

Every choice the specification left open and every deviation from it is
logged in [docs/DECISIONS.md](docs/DECISIONS.md). All numbers are collected in
[docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md). A guided tour of the code
is in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

## Reproduce

Prerequisites: Linux (tested on Ubuntu `24.04` under WSL2), OpenFOAM 12 from
openfoam.org at `/opt/openfoam12` (only needed to rerun CFD), and
[uv](https://docs.astral.sh/uv/). Python and all packages are pinned in
`uv.lock`.

```bash
make all      # every experiment, figure and document
make report   # figures and documents only, from the committed results
make test     # unit and integration tests (analytic backend, no OpenFOAM)
```

Parsed CFD results are committed under `data/processed/`, so a fresh clone
runs `make all` without OpenFOAM: every CFD request is answered from the
cache. Deleting `data/processed/cache/` reruns the campaign. Measured CFD wall
times (3 runs in parallel on a 4-thread laptop CPU):

| Runs | Number | Mean (s) | Median (s) | Maximum (s) | Total (h) |
|---|---|---|---|---|---|
| pool, test | 60 | 83 | 51 | 657 | 1.4 |
| pool, train | 160 | 73 | 43 | 528 | 3.3 |
| E0 corners and centre | 17 | 89 | | 517 | |

## Limitations

- A 2D unit cell with symmetry planes, not a full heat sink: no end effects,
  no spanwise flow, no variation between fins.
- The lid is a 1 mm aluminium plate with a uniform heat-transfer coefficient
  to a fixed ambient; the coolant side is not modelled.
- No contact resistance between base, fin, lid and PCM; no PCM volume change,
  voids or subcooling.
- The enthalpy-porosity parameters (mushy range, Carman-Kozeny constant) are
  fixed, not calibrated against experiments.
- The load box (pulse flux and lid coefficient) differs from the original
  specification so that the PCM changes phase at periodic steady state
  ([DECISIONS](docs/DECISIONS.md), items 14 to 17).
- Hot designs with a large melt pool show cycle-to-cycle variations of the
  peak temperature from unsteady convection; their T_peak is one sample of a
  fluctuating quantity, and runs that did not settle within the cycle cap are
  excluded.
- Active learning is pool-based: queries are restricted to pre-computed pool
  points, which favours fair comparison over the freedom of a continuous
  search.
- A smooth 4D problem. Conclusions about sampling strategies and surrogate
  types need not carry over to high-dimensional geometry spaces or to field
  surrogates.
- The mesh and time step were checked at one point of the box only.

## Next steps

- Field (not scalar) surrogates of the temperature and melt-fraction fields.
- Multi-fidelity learning that combines conduction-only and convective models.
- Higher-dimensional geometry spaces (fin height, base thickness, fin shape).
- Experimental calibration of the enthalpy-porosity parameters.
- Real-time state estimation (a digital twin) of the melt state for the
  thermal control of power electronics.

## References

- V. R. Voller and C. Prakash (1987). A fixed grid numerical modelling
  methodology for convection-diffusion mushy region phase-change problems.
  *International Journal of Heat and Mass Transfer* 30(8), 1709-1719.
  doi:10.1016/0017-9310(87)90317-6
- C. E. Rasmussen and C. K. I. Williams (2006). *Gaussian Processes for
  Machine Learning*. MIT Press, Cambridge, MA.
- B. Lakshminarayanan, A. Pritzel and C. Blundell (2017). Simple and scalable
  predictive uncertainty estimation using deep ensembles. *Advances in Neural
  Information Processing Systems 30 (NeurIPS 2017)*, 6402-6413.
- B. Settles (2009). Active learning literature survey. Computer Sciences
  Technical Report 1648, University of Wisconsin-Madison.
- I. M. Sobol (2001). Global sensitivity indices for nonlinear mathematical
  models and their Monte Carlo estimates. *Mathematics and Computers in
  Simulation* 55(1-3), 271-280. doi:10.1016/S0378-4754(00)00270-6
- A. Saltelli, P. Annoni, I. Azzini, F. Campolongo, M. Ratto and S. Tarantola
  (2010). Variance based sensitivity analysis of model output. Design and
  estimator for the total sensitivity index. *Computer Physics
  Communications* 181(2), 259-270. doi:10.1016/j.cpc.2009.09.018
- T. Ebbs-Picken, D. A. Romero, C. M. Da Silva and C. H. Amon (2024). Deep
  encoder-decoder hierarchical convolutional neural networks for conjugate
  heat transfer surrogate modeling. *Applied Energy* 372, 123723.
  doi:10.1016/j.apenergy.2024.123723. Related work.
- L. Crnjac, K. Siddiqui and A. Straatman (2025). Computational study of
  melting and solidification in a prototype four-pass thermal storage module.
  *Proceedings of the 12th International Conference on Fluid Flow, Heat and
  Mass Transfer (FFHMT 2025)*, London, paper 171. doi:10.11159/ffhmt25.171.
  Source of the PCM properties (their Table 1).
- S. Akber, C. T. DeGroot and K. Siddiqui (2023). Numerical investigation of
  thermo-fluid behaviour in a channel with PCM-filled columns. *International
  Journal of Thermal Sciences* 191, 108354.
  doi:10.1016/j.ijthermalsci.2023.108354

## Acknowledgements

The CFD model uses OpenFOAM 12 (The OpenFOAM Foundation). The surrogates, sampling
and analysis use scikit-learn, PyTorch, SciPy, SALib, NumPy, pandas and Matplotlib.
Material properties are taken from the sources listed under References.

## License

MIT, see [LICENSE](LICENSE).
