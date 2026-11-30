"""Command-line entry point: ``phs <command> [--config ...] [--backend ...]``."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import typer
from threadpoolctl import threadpool_limits

from phs.config import load_config
from phs.experiments.common import BACKENDS, Paths

app = typer.Typer(add_completion=False, no_args_is_help=True)
REPO = Path(__file__).resolve().parents[2]

ConfigOpt = typer.Option(REPO / "configs" / "default.yaml", "--config", help="YAML config")
BackendOpt = typer.Option("openfoam", "--backend", help=f"one of {BACKENDS}")
WorkersOpt = typer.Option(None, "--workers", help="parallel workers (default: config)")


def _setup(config: Path, backend: str, workers: int | None):
    if backend not in BACKENDS:
        raise typer.BadParameter(f"backend must be one of {BACKENDS}")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", force=True
    )
    threadpool_limits(1)  # BLAS threads would compete with the solver processes
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = load_config(config)
    n = workers if workers is not None else cfg.openfoam.n_workers
    return cfg, Paths(REPO, backend), n


@app.command()
def verify(config: Path = ConfigOpt, workers: int | None = WorkersOpt) -> None:
    """E0: Stefan problem, mesh and time step, energy balance, L = 0 check, corners."""
    from phs.experiments import e0_verify

    cfg, paths, n = _setup(config, "openfoam", workers)
    r = e0_verify.run(cfg, paths, n)
    typer.echo(f"E0 passed: {r['passed']}")


@app.command()
def pool(config: Path = ConfigOpt, backend: str = BackendOpt, workers: int | None = WorkersOpt):
    """E1: simulate the training pool and the test set."""
    from phs.experiments import e1_pool

    cfg, paths, n = _setup(config, backend, workers)
    r = e1_pool.run(cfg, paths, n)
    typer.echo(f"E1 success fraction {r['success_fraction']:.3f}, passed: {r['passed']}")


@app.command()
def efficiency(
    config: Path = ConfigOpt, backend: str = BackendOpt, workers: int | None = WorkersOpt
) -> None:
    """E2: learning curves of the sampling strategies."""
    from phs.experiments import e2_data_efficiency

    cfg, paths, n = _setup(config, backend, workers)
    r = e2_data_efficiency.run(cfg, paths, n)
    typer.echo(f"E2 best strategy {r['best_strategy']}, saving {r['saving_vs_random_pct']}")


@app.command()
def compare(
    config: Path = ConfigOpt, backend: str = BackendOpt, workers: int | None = WorkersOpt
) -> None:
    """E3: GP against deep ensemble."""
    from phs.experiments import e3_gp_vs_ensemble

    cfg, paths, n = _setup(config, backend, workers)
    r = e3_gp_vs_ensemble.run(cfg, paths, n)
    typer.echo(f"E3 GP coverage gate passed: {r['gate']['passed']}")


@app.command()
def design(config: Path = ConfigOpt, backend: str = BackendOpt, workers: int | None = WorkersOpt):
    """E4: surrogate-based optimisation with CFD checks."""
    from phs.experiments import e4_design

    cfg, paths, n = _setup(config, backend, workers)
    r = e4_design.run(cfg, paths, n)
    typer.echo(f"E4 gate passed: {r['passed']}")


@app.command()
def sensitivity(config: Path = ConfigOpt, backend: str = BackendOpt) -> None:
    """E5: Sobol indices of the final GP."""
    from phs.experiments import e5_sensitivity

    cfg, paths, _ = _setup(config, backend, 1)
    e5_sensitivity.run(cfg, paths)
    typer.echo("E5 done")


@app.command()
def stretch(config: Path = ConfigOpt, backend: str = BackendOpt) -> None:
    """Stretch goal: sequential Bayesian optimisation with fresh CFD runs."""
    from phs.experiments import e4_design

    cfg, paths, _ = _setup(config, backend, 1)
    r = e4_design.run_bo(cfg, paths)
    typer.echo(f"BO best T_peak {r['best_T_peak']:.2f}")


@app.command()
def report(config: Path = ConfigOpt, backend: str = BackendOpt) -> None:
    """Figures, results/summary.json, docs/RESULTS_SUMMARY.md and the README gate table."""
    from phs import report as rep

    cfg, paths, _ = _setup(config, backend, 1)
    rep.run(cfg, paths)
    typer.echo("report written")


@app.command("check-docs")
def check_docs(config: Path = ConfigOpt) -> None:
    """Fail if a number in README or RESULTS_SUMMARY does not match results/summary.json."""
    from phs import report as rep

    _, paths, _ = _setup(config, "openfoam", 1)
    problems = rep.check_docs(paths)
    for p in problems:
        typer.echo(p)
    if problems:
        raise typer.Exit(1)
    typer.echo("docs match results/summary.json")


if __name__ == "__main__":
    app()
