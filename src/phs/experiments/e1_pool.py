"""E1: the simulation pool.

Training-pool and test points come from separate scrambled Sobol sequences
over (phi, pitch, q, D) with fixed seeds. Every point is simulated once and
cached; the active-learning experiments then reveal cached outputs. The pool
passes if at least ``targets.pool_success_min`` of the runs succeed and reach
the periodic steady state.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from phs.config import Config
from phs.experiments.common import Paths, make_sim, results_frame, sobol_design, write_json
from phs.runner import Job, run_jobs

log = logging.getLogger(__name__)


def designs(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """(n_train, 4) pool and (n_test, 4) test inputs."""
    sizes = cfg.pool.sizes
    X_train = sobol_design(sizes.n_train, cfg.pool.seed_train, cfg.bounds)
    X_test = sobol_design(sizes.n_test, cfg.pool.seed_test, cfg.bounds)
    return X_train, X_test


def run(cfg: Config, paths: Paths, n_workers: int) -> dict[str, Any]:
    X_train, X_test = designs(cfg)
    sim = make_sim(cfg, paths)
    # interleave train and test so that a partial campaign covers both
    order = []
    for i in range(max(len(X_train), len(X_test))):
        if i < len(X_train):
            order.append(("train", i))
        if i < len(X_test):
            order.append(("test", i))
    jobs = [Job(sim, tuple(X_train[i] if s == "train" else X_test[i])) for s, i in order]
    log.info("E1: %d runs (%d train, %d test)", len(jobs), len(X_train), len(X_test))
    out = run_jobs(jobs, n_workers, cfg.openfoam.max_retries, paths.runs / "logs")
    res_train: list = [None] * len(X_train)
    res_test: list = [None] * len(X_test)
    for (s, i), r in zip(order, out.results, strict=True):
        (res_train if s == "train" else res_test)[i] = r
    df = pd.concat(
        [results_frame(res_train, X_train, "train"), results_frame(res_test, X_test, "test")],
        ignore_index=True,
    )
    paths.table("pool.csv").parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.table("pool.csv"), index=False, float_format="%.10g")
    summary = summarise(df, cfg)
    summary["failures"] = out.failures
    summary["snapshots"] = snapshot_runs(cfg, paths)
    write_json(paths.result("e1", "e1.json"), summary)
    return summary


def summarise(df: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    n = len(df)
    ok = df["ok"].fillna(False).astype(bool)
    conv = ok & df["converged"].fillna(False).astype(bool)
    active = conv & (df["fl_amp"] >= cfg.periodic.phase_change_min_amp)
    walls = df.loc[ok, "wall_time"]
    out: dict[str, Any] = {
        "n_runs": n,
        "n_train": int((df["split"] == "train").sum()),
        "n_test": int((df["split"] == "test").sum()),
        "n_failed": int((~ok).sum()),
        "n_not_converged": int((ok & ~conv).sum()),
        "n_usable_train": int((conv & (df["split"] == "train")).sum()),
        "n_usable_test": int((conv & (df["split"] == "test")).sum()),
        "success_fraction": float(conv.mean()),
        "gate_min": cfg.targets.pool_success_min,
        "passed": bool(conv.mean() >= cfg.targets.pool_success_min),
        "fraction_phase_change": float(active.sum() / max(conv.sum(), 1)),
        "wall_time_total_h": float(walls.sum() / 3600.0),
        "wall_time_mean_s": float(walls.mean()) if len(walls) else float("nan"),
        "wall_time_median_s": float(walls.median()) if len(walls) else float("nan"),
        "wall_time_max_s": float(walls.max()) if len(walls) else float("nan"),
        "n_cycles_mean": float(df.loc[ok, "n_cycles"].mean()) if ok.any() else float("nan"),
        "energy_rel_max_abs": float(df.loc[conv, "energy_rel_in_out"].abs().max())
        if conv.any()
        else float("nan"),
    }
    for c in ("T_peak", "T_swing", "fl_amp"):
        if conv.any():
            out[f"{c}_range"] = [float(df.loc[conv, c].min()), float(df.loc[conv, c].max())]
    return out


def snapshot_runs(cfg: Config, paths: Paths) -> list[dict[str, Any]]:
    """Run the snapshot designs and store their final-cycle fields (Figure 2)."""
    sim = make_sim(cfg, paths)
    out = []
    for x in cfg.snapshots.designs:
        try:
            r = sim.run(tuple(x), snapshots=True)
            out.append({"x": x, "key": r.key, "T_peak": r.T_peak, "fl_amp": r.fl_amp})
        except Exception as exc:  # a missing figure must not stop the campaign
            log.error("snapshot run %s failed: %s", x, exc)
            out.append({"x": x, "error": str(exc)})
    return out
