"""E3: Gaussian process against a deep ensemble at equal training size.

For each size N and seed, a greedy maximin (space-filling) subset of the
training pool is chosen, starting from a seed-dependent random first point.
Both surrogates are trained on exactly those points and scored on the test
set: RMSE, coverage of the central 90% predictive interval and its mean width.
The GP gate (pre-registered) is on the median T_peak coverage at N =
``targets.e3_gate_n``.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from phs.active_learning import maximin_design, rmse
from phs.config import Config
from phs.experiments.common import X_COLS, Paths, load_pool, write_json
from phs.surrogates.ensemble import DeepEnsemble
from phs.surrogates.gp import GP, to_unit

log = logging.getLogger(__name__)


def interval_metrics(mu: np.ndarray, sd: np.ndarray, y: np.ndarray, level: float) -> dict:
    """RMSE, coverage and mean width of the central ``level`` Gaussian interval."""
    z = norm.ppf(0.5 + level / 2.0)
    return {
        "rmse": rmse(mu, y),
        "coverage": float(np.mean(np.abs(y - mu) <= z * sd)),
        "width": float(np.mean(2.0 * z * sd)),
    }


def _task(args: tuple) -> dict[str, Any]:
    n, seed, Xp, Yp, Xt, Yt, bounds, cfg, outs = args
    with threadpool_limits(1):
        first = int(np.random.default_rng(seed).integers(len(Xp)))
        idx = maximin_design(to_unit(Xp, bounds), n, first)
        rec: dict[str, Any] = {"n": n, "seed": seed, "gp": {}, "ensemble": {}}
        for j, o in enumerate(outs):
            gp = GP(cfg.gp, bounds).fit(Xp[idx], Yp[idx, j], seed=seed)
            mu, sd = gp.predict(Xt)
            rec["gp"][o] = interval_metrics(mu, sd, Yt[:, j], cfg.e3.coverage_level)
            ens = DeepEnsemble(cfg.ensemble, bounds).fit(Xp[idx], Yp[idx, j], seed=seed)
            mu, sd = ens.predict(Xt)
            rec["ensemble"][o] = interval_metrics(mu, sd, Yt[:, j], cfg.e3.coverage_level)
            rec["ensemble"][o]["epochs"] = ens.epochs
    return rec


def run(cfg: Config, paths: Paths, n_workers: int) -> dict[str, Any]:
    train, test = load_pool(paths)
    outs = cfg.e2.outputs
    Xp, Yp = train[X_COLS].to_numpy(), train[outs].to_numpy()
    Xt, Yt = test[X_COLS].to_numpy(), test[outs].to_numpy()
    sizes = [min(n, len(Xp)) for n in cfg.e3.sizes]
    seeds = [cfg.e3.seed + s for s in range(cfg.e3.n_seeds)]
    tasks = [(n, s, Xp, Yp, Xt, Yt, cfg.bounds, cfg, outs) for n in sizes for s in seeds]
    with ProcessPoolExecutor(max_workers=max(1, n_workers)) as ex:
        records = list(ex.map(_task, tasks))
    for r in records:
        log.info(
            "E3 N=%d seed=%d GP cov %.2f ens cov %.2f",
            r["n"],
            r["seed"],
            r["gp"][outs[0]]["coverage"],
            r["ensemble"][outs[0]]["coverage"],
        )
    summary: dict[str, Any] = {"sizes": sizes, "outputs": outs, "level": cfg.e3.coverage_level}
    for model in ("gp", "ensemble"):
        summary[model] = {}
        for o in outs:
            summary[model][o] = {}
            for metric in ("rmse", "coverage", "width"):
                arr = np.array(
                    [[r[model][o][metric] for r in records if r["n"] == n] for n in sizes]
                )
                summary[model][o][metric] = {
                    "median": np.median(arr, axis=1).tolist(),
                    "q25": np.percentile(arr, 25, axis=1).tolist(),
                    "q75": np.percentile(arr, 75, axis=1).tolist(),
                }
    gate_n = min(cfg.targets.e3_gate_n, len(Xp))
    i = sizes.index(gate_n)
    cov = summary["gp"][outs[0]]["coverage"]["median"][i]
    lo, hi = cfg.targets.e3_gp_coverage
    summary["gate"] = {
        "n": gate_n,
        "output": outs[0],
        "gp_coverage": cov,
        "ensemble_coverage": summary["ensemble"][outs[0]]["coverage"]["median"][i],
        "range": [lo, hi],
        "passed": bool(lo <= cov <= hi),
    }
    summary["records"] = records
    write_json(paths.result("e3", "e3.json"), summary)
    return summary
