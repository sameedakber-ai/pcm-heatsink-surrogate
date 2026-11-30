"""E2: data efficiency of pool-based sampling strategies for the GP surrogate.

For each seed, all strategies start from the same random initial points and
add one pool point at a time. The pre-registered accuracy target is an RMSE of
``targets.e2_target_rel_rmse`` times the test-set range of T_peak; it is
computed from the test outputs once, written to ``results/e2/target.json``,
and only then are the strategies run.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

from phs.active_learning import n_to_target, run_curve
from phs.config import Config
from phs.experiments.common import X_COLS, Paths, load_pool, read_json, write_json

log = logging.getLogger(__name__)


def _task(args: tuple) -> tuple[str, int, np.ndarray, np.ndarray, np.ndarray]:
    strategy, seed, Xp, Yp, Xt, Yt, bounds, gp_cfg, n_init, n_max, refit = args
    with threadpool_limits(1):
        c = run_curve(
            strategy, Xp, Yp, Xt, Yt, bounds, gp_cfg, n_init, n_max, refit, seed, fit_seed=seed
        )
    return strategy, seed, c.n, c.rmse, c.order


def run(cfg: Config, paths: Paths, n_workers: int) -> dict[str, Any]:
    train, test = load_pool(paths)
    outs = cfg.e2.outputs
    Xp, Yp = train[X_COLS].to_numpy(), train[outs].to_numpy()
    Xt, Yt = test[X_COLS].to_numpy(), test[outs].to_numpy()

    # Pre-registered target: fixed from the test outputs before any strategy runs.
    t_range = float(Yt[:, 0].max() - Yt[:, 0].min())
    target = cfg.targets.e2_target_rel_rmse * t_range
    write_json(
        paths.result("e2", "target.json"),
        {
            "output": outs[0],
            "test_range": t_range,
            "rel": cfg.targets.e2_target_rel_rmse,
            "target_rmse": target,
            "n_test": len(Yt),
        },
    )
    log.info("E2 target RMSE for %s: %.4f (range %.3f)", outs[0], target, t_range)

    n_max = min(cfg.e2.n_max, len(Xp))
    seeds = [cfg.e2.seed + s for s in range(cfg.e2.n_seeds)]
    tasks = [
        (s, seed, Xp, Yp, Xt, Yt, cfg.bounds, cfg.gp, cfg.e2.n_init, n_max, cfg.e2.refit_every)
        for s in cfg.e2.strategies
        for seed in seeds
    ]
    curves: dict[str, dict[int, tuple]] = {s: {} for s in cfg.e2.strategies}
    with ProcessPoolExecutor(max_workers=max(1, n_workers)) as ex:
        for strategy, seed, n, err, order in ex.map(_task, tasks):
            curves[strategy][seed] = (n, err, order)
            log.info("E2 %s seed %d done: final RMSE %s", strategy, seed, err[-1].round(3))

    sizes = curves[cfg.e2.strategies[0]][seeds[0]][0]
    rmse = {s: np.stack([curves[s][k][1] for k in seeds]) for s in cfg.e2.strategies}
    orders = {s: np.stack([curves[s][k][2] for k in seeds]) for s in cfg.e2.strategies}
    npz = paths.result("e2", "curves.npz")
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz,
        sizes=sizes,
        seeds=np.array(seeds),
        **{f"rmse_{s}": v for s, v in rmse.items()},
        **{f"order_{s}": v for s, v in orders.items()},
    )
    summary = summarise(cfg, sizes, rmse, target, t_range, outs)
    summary["n_pool"] = len(Xp)
    summary["n_test"] = len(Xt)
    summary["n_max"] = n_max
    write_json(paths.result("e2", "e2.json"), summary)
    return summary


def summarise(
    cfg: Config,
    sizes: np.ndarray,
    rmse: dict[str, np.ndarray],
    target: float,
    t_range: float,
    outs: list[str],
) -> dict[str, Any]:
    """Medians, interquartile ranges, N-to-target, saving and Wilcoxon tests.

    ``rmse[s]`` has shape (n_seeds, n_sizes, n_outputs).
    """
    per: dict[str, Any] = {}
    for s, r in rmse.items():
        n_hit = [n_to_target(sizes, r[k, :, 0], target) for k in range(r.shape[0])]
        med = float(np.median(n_hit))
        per[s] = {
            "n_to_target_per_seed": n_hit,
            "n_to_target_median": med,
            "n_reached": int(np.sum(np.isfinite(n_hit))),
            "median": {o: np.median(r[:, :, j], axis=0).tolist() for j, o in enumerate(outs)},
            "q25": {o: np.percentile(r[:, :, j], 25, axis=0).tolist() for j, o in enumerate(outs)},
            "q75": {o: np.percentile(r[:, :, j], 75, axis=0).tolist() for j, o in enumerate(outs)},
            "final_median": {o: float(np.median(r[:, -1, j])) for j, o in enumerate(outs)},
        }
    ranked = sorted(
        rmse, key=lambda s: (per[s]["n_to_target_median"], per[s]["final_median"][outs[0]])
    )
    best = ranked[0]
    n_rand = per["random"]["n_to_target_median"] if "random" in per else math.nan
    n_best = per[best]["n_to_target_median"]
    saving = (
        (n_rand - n_best) / n_rand * 100.0
        if math.isfinite(n_rand) and math.isfinite(n_best)
        else math.nan
    )
    tests: dict[str, Any] = {}
    for n in cfg.e2.wilcoxon_at:
        idx = np.flatnonzero(sizes == n)
        if idx.size == 0:
            continue
        i = int(idx[0])
        tests[str(n)] = {}
        for s in rmse:
            if s == "random":
                continue
            d = rmse[s][:, i, 0] - rmse["random"][:, i, 0]
            if np.allclose(d, 0):
                p = math.nan
            else:
                p = float(wilcoxon(rmse[s][:, i, 0], rmse["random"][:, i, 0]).pvalue)
            tests[str(n)][s] = {
                "median_rmse": float(np.median(rmse[s][:, i, 0])),
                "median_rmse_random": float(np.median(rmse["random"][:, i, 0])),
                "median_diff": float(np.median(d)),
                "n_better": int(np.sum(d < 0)),
                "p_value": p,
            }
    # Addition to the specification (not pre-registered): best strategy against maximin.
    vs_maximin: dict[str, Any] = {}
    if best != "maximin" and "maximin" in rmse:
        for n in cfg.e2.wilcoxon_at:
            idx = np.flatnonzero(sizes == n)
            if idx.size == 0:
                continue
            i = int(idx[0])
            a, b = rmse[best][:, i, 0], rmse["maximin"][:, i, 0]
            vs_maximin[str(n)] = {
                "median_rmse_best": float(np.median(a)),
                "median_rmse_maximin": float(np.median(b)),
                "n_better": int(np.sum(a < b)),
                "p_value": math.nan if np.allclose(a, b) else float(wilcoxon(a, b).pvalue),
            }
        nb = np.array(per[best]["n_to_target_per_seed"])
        nm = np.array(per["maximin"]["n_to_target_per_seed"])
        vs_maximin["n_to_target_saving_pct"] = (
            (per["maximin"]["n_to_target_median"] - per[best]["n_to_target_median"])
            / per["maximin"]["n_to_target_median"]
            * 100.0
        )
        vs_maximin["n_to_target_seeds_fewer"] = int(np.sum(nb < nm))
    return {
        "best_vs_maximin": vs_maximin,
        "sizes": sizes.tolist(),
        "outputs": outs,
        "target_rmse": target,
        "test_range": t_range,
        "strategies": per,
        "best_strategy": best,
        "saving_vs_random_pct": saving,
        "wilcoxon": tests,
        "n_seeds": int(next(iter(rmse.values())).shape[0]),
    }


def resummarise(cfg: Config, paths: Paths) -> dict[str, Any]:
    """Recompute e2.json from the stored curves and target (no refitting)."""
    old = read_json(paths.result("e2", "e2.json"))
    tgt = read_json(paths.result("e2", "target.json"))
    z = np.load(paths.result("e2", "curves.npz"))
    rmse = {s: z[f"rmse_{s}"] for s in cfg.e2.strategies}
    summary = summarise(
        cfg, z["sizes"], rmse, tgt["target_rmse"], tgt["test_range"], old["outputs"]
    )
    for k in ("n_pool", "n_test", "n_max"):
        summary[k] = old[k]
    write_json(paths.result("e2", "e2.json"), summary)
    return summary


def load(paths: Paths) -> dict[str, Any]:
    return read_json(paths.result("e2", "e2.json"))
