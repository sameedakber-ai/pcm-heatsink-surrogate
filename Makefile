# One command reproduces everything: `make all`.
# Parsed CFD results are cached under data/processed/, so a fresh clone with the
# committed cache regenerates every result and figure without rerunning OpenFOAM.

UV     ?= uv
PHS    := $(UV) run --frozen phs
CONFIG ?= configs/default.yaml
ARGS   := --config $(CONFIG)

.PHONY: all sync verify pool efficiency compare design sensitivity stretch report check-docs test lint format clean-runs

all: verify pool efficiency compare design sensitivity stretch report

sync:
	$(UV) sync --frozen

verify: sync        ## E0: Stefan problem, mesh and time step, energy balance, L = 0, corners
	$(PHS) verify $(ARGS)

pool: sync          ## E1: training pool and test set (CFD campaign) and snapshot runs
	$(PHS) pool $(ARGS)

efficiency: sync    ## E2: learning curves of the sampling strategies
	$(PHS) efficiency $(ARGS)

compare: sync       ## E3: GP against deep ensemble
	$(PHS) compare $(ARGS)

design: sync        ## E4: surrogate optimum per duty cycle, checked by CFD
	$(PHS) design $(ARGS)

sensitivity: sync   ## E5: Sobol indices
	$(PHS) sensitivity $(ARGS)

stretch: sync       ## sequential Bayesian optimisation with fresh CFD runs
	$(PHS) stretch $(ARGS)

report: sync        ## figures, results/summary.json, README and RESULTS_SUMMARY, consistency check
	$(PHS) report $(ARGS)
	$(PHS) check-docs $(ARGS)

check-docs: sync
	$(PHS) check-docs $(ARGS)

test: sync          ## unit and integration tests (analytic backend, no OpenFOAM)
	$(UV) run --frozen pytest

lint: sync
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .

format: sync
	$(UV) run --frozen ruff format .

clean-runs:         ## delete raw OpenFOAM run directories (parsed results are kept)
	rm -rf runs/
