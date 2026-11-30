"""E4: surrogate-based design of (phi, pitch) for several duty cycles, checked by CFD.

The final GPs are fitted on every usable training-pool run. For each duty
cycle D at the fixed pulse flux q, the GP mean of T_peak is minimised over
(phi, pitch) on a dense grid followed by an L-BFGS-B polish. Fresh CFD runs at
each optimum and at the reference design check the prediction. The gate
(pre-registered): the CFD T_peak lies inside the GP 95% predictive interval or
within ``targets.e4_abs_K`` of the GP mean.

The stretch goal (``run_bo``) runs sequential Bayesian optimisation with
expected improvement and fresh CFD queries for one duty cycle.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from scipy.stats import norm, qmc

from phs.config import Config
from phs.experiments.common import X_COLS, Paths, load_pool, make_sim, read_json, write_json
from phs.optimize import expected_improvement, grid_points, grid_then_polish
from phs.runner import Job, run_jobs
from phs.surrogates.gp import GP, from_unit

log = logging.getLogger(__name__)
OUTPUTS = ("T_peak", "T_swing", "fl_amp")


def final_gps(cfg: Config, paths: Paths) -> tuple[dict[str, GP], int]:
    """GPs for each output, fitted on all usable training-pool runs."""
    train, _ = load_pool(paths)
    X = train[X_COLS].to_numpy()
    gps = {o: GP(cfg.gp, cfg.bounds).fit(X, train[o].to_numpy()) for o in OUTPUTS}
    return gps, len(X)


def _full(cfg: Config, XY: np.ndarray, D: float) -> np.ndarray:
    """(m, 2) (phi, pitch) at the E4 load -> (m, 4) inputs."""
    m = len(XY)
    return np.column_stack([XY, np.full(m, cfg.e4.q), np.full(m, D)])


def timing(cfg: Config, gp: GP) -> dict[str, float]:
    """Wall time of one GP evaluation, from a batch and from single-point calls."""
    rng = np.random.default_rng(0)
    X = from_unit(rng.random((cfg.timing.n_eval, 4)), cfg.bounds)
    t0 = time.perf_counter()
    gp.predict(X)
    batch = (time.perf_counter() - t0) / len(X)
    n1 = min(200, len(X))
    t0 = time.perf_counter()
    for i in range(n1):
        gp.predict(X[i : i + 1])
    single = (time.perf_counter() - t0) / n1
    return {"gp_eval_batch_s": batch, "gp_eval_single_s": single}


def phi_over_loads(cfg: Config, gps: dict[str, GP], n_load: int = 9) -> dict[str, Any]:
    """Addition (not pre-registered): GP-optimal (phi, pitch) over a grid of loads,
    and T_peak and fl_amp against phi at the smallest pitch for the E4 loads."""
    b = cfg.bounds
    G = grid_points(b[:2], cfg.e4.grid_n // 2 + 1)
    qs, Ds = np.linspace(*b[2], n_load), np.linspace(*b[3], n_load)
    phi_opt = np.empty((n_load, n_load))
    pitch_opt = np.empty((n_load, n_load))
    for i, q in enumerate(qs):
        for j, D in enumerate(Ds):
            X = np.column_stack([G, np.full(len(G), q), np.full(len(G), D)])
            k = int(np.argmin(gps["T_peak"].predict(X)[0]))
            phi_opt[i, j], pitch_opt[i, j] = G[k]
    phis = np.linspace(*b[0], 9)
    slices = {}
    for D in cfg.e4.duties:
        X = np.column_stack([phis, np.full(9, b[1, 0]), np.full(9, cfg.e4.q), np.full(9, D)])
        slices[str(D)] = {
            "T_peak": gps["T_peak"].predict(X)[0].tolist(),
            "fl_amp": gps["fl_amp"].predict(X)[0].tolist(),
        }
    return {
        "q": qs.tolist(),
        "D": Ds.tolist(),
        "phi_opt": phi_opt.tolist(),
        "pitch_opt": pitch_opt.tolist(),
        "fraction_phi_at_lower_bound": float(np.mean(phi_opt <= b[0, 0] + 1e-12)),
        "phi_slices": {"phi": phis.tolist(), "pitch": float(b[1, 0]), "by_D": slices},
    }


def run(cfg: Config, paths: Paths, n_workers: int) -> dict[str, Any]:
    gps, n_train = final_gps(cfg, paths)
    gp = gps["T_peak"]
    b2 = cfg.bounds[:2]
    z95 = norm.ppf(0.5 + cfg.e4.interval_level / 2.0)
    grid = grid_points(b2, cfg.e4.grid_n)
    cases: list[dict[str, Any]] = []
    maps = {"phi": np.unique(grid[:, 0]), "pitch": np.unique(grid[:, 1])}
    for D in cfg.e4.duties:
        opt = grid_then_polish(lambda XY, D=D: gp.predict(_full(cfg, XY, D))[0], b2, cfg.e4.grid_n)
        x_opt = _full(cfg, opt.x[None, :], D)
        x_ref = _full(cfg, np.array([cfg.e4.reference]), D)
        pred = {o: [float(v[0]) for v in gps[o].predict(x_opt)] for o in OUTPUTS}
        pred_ref = {o: [float(v[0]) for v in gps[o].predict(x_ref)] for o in OUTPUTS}
        mu_map, sd_map = gp.predict(_full(cfg, grid, D))
        maps[f"mean_D{D}"] = mu_map.reshape(cfg.e4.grid_n, cfg.e4.grid_n)
        maps[f"sd_D{D}"] = sd_map.reshape(cfg.e4.grid_n, cfg.e4.grid_n)
        cases.append(
            {
                "D": D,
                "q": cfg.e4.q,
                "x_opt": x_opt[0].tolist(),
                "x_ref": x_ref[0].tolist(),
                "gp_T_peak_opt": pred["T_peak"][0],
                "gp_sd_opt": pred["T_peak"][1],
                "gp_interval_opt": [
                    pred["T_peak"][0] - z95 * pred["T_peak"][1],
                    pred["T_peak"][0] + z95 * pred["T_peak"][1],
                ],
                "gp_T_peak_ref": pred_ref["T_peak"][0],
                "gp_sd_ref": pred_ref["T_peak"][1],
                "gp_fl_amp_opt": pred["fl_amp"][0],
                "gp_T_swing_opt": pred["T_swing"][0],
                "gp_fl_amp_ref": pred_ref["fl_amp"][0],
                "grid_best": opt.grid_best.tolist(),
            }
        )
    sim = make_sim(cfg, paths)
    jobs = [Job(sim, tuple(c["x_opt"])) for c in cases] + [
        Job(sim, tuple(c["x_ref"])) for c in cases
    ]
    out = run_jobs(jobs, n_workers, cfg.openfoam.max_retries)
    n = len(cases)
    for i, c in enumerate(cases):
        r_opt, r_ref = out.results[i], out.results[n + i]
        c["cfd_ok"] = r_opt is not None and r_ref is not None
        if not c["cfd_ok"]:
            c["passed"] = False
            continue
        err = r_opt.T_peak - c["gp_T_peak_opt"]
        c.update(
            cfd_T_peak_opt=r_opt.T_peak,
            cfd_T_peak_ref=r_ref.T_peak,
            cfd_converged_opt=r_opt.converged,
            cfd_converged_ref=r_ref.converged,
            cfd_T_swing_opt=r_opt.T_swing,
            cfd_T_swing_ref=r_ref.T_swing,
            cfd_fl_amp_opt=r_opt.fl_amp,
            cfd_fl_amp_ref=r_ref.fl_amp,
            cfd_fl_range_opt=[r_opt.extra["fl_min"], r_opt.extra["fl_max"]],
            cfd_fl_range_ref=[r_ref.extra["fl_min"], r_ref.extra["fl_max"]],
            cfd_minus_gp_K=err,
            inside_interval=bool(abs(err) <= z95 * c["gp_sd_opt"]),
            within_abs=bool(abs(err) <= cfg.targets.e4_abs_K),
            improvement_K=r_ref.T_peak - r_opt.T_peak,
            cfd_wall_time_opt_s=r_opt.wall_time,
        )
        c["passed"] = bool(c["inside_interval"] or c["within_abs"])
    maps_path = paths.result("e4", "maps.npz")
    maps_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(maps_path, **maps)
    result = {
        "n_train": n_train,
        "cases": cases,
        "kernels": {o: str(g.kernel) for o, g in gps.items()},
        "interval_level": cfg.e4.interval_level,
        "abs_tolerance_K": cfg.targets.e4_abs_K,
        "passed": all(c["passed"] for c in cases),
        "timing": timing(cfg, gp),
        "loads": phi_over_loads(cfg, gps),
    }
    write_json(paths.result("e4", "e4.json"), result)
    return result


def run_bo(cfg: Config, paths: Paths) -> dict[str, Any]:
    """Sequential EI Bayesian optimisation of T_peak over (phi, pitch) with fresh CFD."""
    st = cfg.stretch
    b2 = cfg.bounds[:2]
    sim = make_sim(cfg, paths)
    s = qmc.Sobol(d=2, scramble=True, seed=st.seed)
    XY = from_unit(s.random(st.n_init), b2)
    cand = from_unit(qmc.Sobol(d=2, scramble=True, seed=st.seed + 1).random(st.n_candidates), b2)
    full = lambda A: np.column_stack(  # noqa: E731
        [A, np.full(len(A), cfg.e4.q), np.full(len(A), st.D)]
    )
    ys: list[float] = []
    ok: list[bool] = []
    hist: list[dict[str, Any]] = []
    for i, xy in enumerate(XY):
        r = sim.run(tuple(full(xy[None, :])[0]))
        ys.append(r.T_peak)
        ok.append(r.converged)
        hist.append({"iter": -1, "x": xy.tolist(), "T_peak": r.T_peak, "converged": r.converged})
        log.info("BO init %d: x=%s T_peak=%.2f", i, xy, r.T_peak)
    span = b2[:, 1] - b2[:, 0]
    for it in range(st.n_iter):
        use = np.array(ok)  # runs that reached the periodic steady state, as for the pool
        gp = GP(cfg.gp, b2).fit(XY[use], np.array(ys)[use])
        # never propose a point that has been run (unit-box distance below min_separation)
        d = np.linalg.norm((cand[:, None, :] - XY[None, :, :]) / span, axis=2).min(axis=1)
        free = d > st.min_separation
        mu, sd = gp.predict(cand[free], include_noise=False)
        ei = expected_improvement(mu, sd, float(np.min(np.array(ys)[use])))
        xy = cand[free][int(np.argmax(ei))]
        r = sim.run(tuple(full(xy[None, :])[0]))
        XY = np.vstack([XY, xy])
        ys.append(r.T_peak)
        ok.append(r.converged)
        hist.append(
            {
                "iter": it,
                "x": xy.tolist(),
                "T_peak": r.T_peak,
                "converged": r.converged,
                "max_ei": float(ei.max()),
            }
        )
        log.info("BO iter %d: x=%s T_peak=%.2f", it, xy, r.T_peak)
    ys_arr = np.where(np.array(ok), np.array(ys), np.inf)
    k = int(np.argmin(ys_arr))
    out: dict[str, Any] = {
        "D": st.D,
        "q": cfg.e4.q,
        "history": hist,
        "best_x": XY[k].tolist(),
        "best_T_peak": ys[k],
        "n_runs": len(ys),
        "n_not_converged": int(np.sum(~np.array(ok))),
    }
    e4p = paths.result("e4", "e4.json")
    if e4p.exists():
        e4 = read_json(e4p)
        match = [c for c in e4["cases"] if abs(c["D"] - st.D) < 1e-12]
        if match and "cfd_T_peak_opt" in match[0]:
            out["pool_opt_x"] = match[0]["x_opt"][:2]
            out["pool_opt_cfd_T_peak"] = match[0]["cfd_T_peak_opt"]
            out["bo_minus_pool_K"] = ys[k] - match[0]["cfd_T_peak_opt"]
    write_json(paths.result("e4", "bo.json"), out)
    return out
