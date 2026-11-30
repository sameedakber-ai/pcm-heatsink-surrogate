# CLAUDE.md: rules for this repository

## Purpose
A small, working proof of concept on a PCM heat sink (aluminium fins and
paraffin) under periodic heating:
1. A verified conjugate CFD model (OpenFOAM 12, 2D unit cell) run to a
   periodic steady state.
2. Data efficiency: how many high-fidelity runs a surrogate needs to reach a
   target accuracy, and what active learning saves against random and
   space-filling sampling.
3. Small-data surrogates: a Gaussian process against a deep ensemble at equal
   training size, including calibration of their uncertainty.
4. Design: surrogate-based optimisation of PCM volume fraction and fin pitch
   for several duty cycles, with the optimum checked by fresh CFD runs.

Audience: thermal-design specialists who already use deep-learning surrogates.
They value verification, physical insight and honest reporting. If active
learning does not beat space-filling sampling, report that plainly.

## Content rules
- A neutral technical project. No mention of the author's personal plans or
  of why the repository is shared; no people named except cited authors in
  the README References.
- Related work is cited neutrally in the README References; critique nobody.
- Never copy or digitise figures or data from publications. Material
  properties (facts) may be used, with a citation.

## Non-negotiables
1. Honesty over success. Never fabricate, smooth or hand-edit results. A failed
   criterion is reported with its numbers. Criteria are never loosened after
   seeing results. Targets are frozen in `configs/default.yaml` before the
   experiments run; the freezing commit is recorded in `docs/DECISIONS.md`.
2. No untested code ships. No backend that cannot be run here (ANSYS Fluent,
   PyFluent, COMSOL): future work only.
3. Git: the user's own identity. No Co-Authored-By trailers, no "Generated
   with" lines, no AI attribution in commits, PRs or code comments. Small
   logical commits with conventional messages.
4. The GitHub repo is created private. The user makes it public.
5. Reproducibility: `make all` from a clean clone. Seeds fixed, versions
   pinned, OpenFOAM version recorded. Parsed CFD results are committed.
6. Docs: plain, precise, short. No hype, no em dashes, SI units, no claims
   beyond the results.
7. Every number lives in `configs/default.yaml`. Every default taken or
   deviation from the brief is logged in `docs/DECISIONS.md`.

## Engineering rules
- Pure functions where possible; side effects only in `simulators/`,
  `runner.py`, `cache.py`, `cli.py` and the experiment drivers that write results.
- Type hints; docstrings state units and array shapes.
- The analytic backend is for tests only, never for reported results.
- `ruff check`, `ruff format --check` and `pytest` clean.
