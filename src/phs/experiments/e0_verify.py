"""E0: verification before the campaign.

1. 1D Stefan problem against the two-phase Neumann solution.
2. Mesh (3 levels) and time-step (2 levels) check at the mid-range point.
3. Cycle energy balance at the periodic steady state (production settings).
4. Physical sanity: the same design with zero latent heat must swing more.
5. Corners of the parameter box plus the centre: run time, periodic
   convergence and phase-change activity in the final cycle.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import numpy as np

from phs.config import Config
from phs.experiments.common import Paths, make_sim, write_json
from phs.runner import Job, run_jobs
from phs.simulators.openfoam import CaseVariant, run_stefan
from phs.verification import neumann_front, neumann_lambda

log = logging.getLogger(__name__)


def stefan_check(cfg: Config, paths: Paths) -> dict[str, Any]:
    s, pcm = cfg.stefan, cfg.pcm
    run = run_stefan(cfg, paths.repo, paths.runs / "stefan", paths.stefan_cache)
    ste_l = pcm.cp * (s.T_wall_C - pcm.T_melt_C) / pcm.latent_heat
    ste_s = pcm.cp * (pcm.T_melt_C - s.T_init_C) / pcm.latent_heat
    lam = neumann_lambda(ste_l, ste_s)
    exact = neumann_front(np.array(s.check_times), lam, pcm.diffusivity)
    num = np.array(run["front_m"])
    rel = (num - exact) / exact
    return {
        "lambda": lam,
        "stefan_liquid": ste_l,
        "stefan_solid": ste_s,
        "check_times_s": s.check_times,
        "front_exact_m": exact.tolist(),
        "front_cfd_m": num.tolist(),
        "rel_error": rel.tolist(),
        "max_abs_rel_error": float(np.max(np.abs(rel))),
        "tolerance": cfg.targets.stefan_front_rel,
        "passed": bool(np.max(np.abs(rel)) < cfg.targets.stefan_front_rel),
        "max_delta_t_s": run["max_delta_t"],
        "n_cells": run["n_cells"],
        "series_t_s": run["times"],
        "series_front_m": run["front_series_m"],
        "series_exact_m": neumann_front(np.array(run["times"]), lam, pcm.diffusivity).tolist(),
        "wall_time_s": run["wall_time"],
    }


def _compare(a: dict[str, float], b: dict[str, float], cfg: Config) -> dict[str, Any]:
    """Change of setting ``a`` relative to the finer setting ``b``.

    Uses the cycle-averaged values (``T_peak_mean``, ``T_swing_mean``) for the
    pass decision and reports the single final-cycle comparison alongside.
    """
    out: dict[str, Any] = {}
    for tag, kp, ks in (("mean", "T_peak_mean", "T_swing_mean"), ("final", "T_peak", "T_swing")):
        dTp = abs(a[kp] - b[kp])
        dTs = abs(a[ks] - b[ks]) / abs(b[ks])
        out[f"dT_peak_K_{tag}"] = dTp
        out[f"dT_swing_rel_{tag}"] = dTs
        out[f"passed_{tag}"] = bool(
            dTp < cfg.targets.mesh_T_peak_K and dTs < cfg.targets.mesh_T_swing_rel
        )
    out["dT_peak_K"] = out["dT_peak_K_mean"]
    out["dT_swing_rel"] = out["dT_swing_rel_mean"]
    out["passed"] = out["passed_mean"]
    return out


def mesh_time_check(cfg: Config, paths: Paths, n_workers: int) -> dict[str, Any]:
    """All mesh x time-step combinations at the mid-range point.

    Each setting runs a fixed number of cycles; the cycle peaks and swings of
    the last ``mesh_average_last`` cycles are averaged, because unsteady melt
    convection makes single-cycle values fluctuate by a few tenths of a kelvin.
    """
    v = cfg.verification
    meshes = list(cfg.mesh.levels)  # coarse to fine
    times = list(cfg.time.levels)  # large to small time step
    combos = list(itertools.product(meshes, v.study_times))
    combos += [tuple(p) for p in v.extra_settings if tuple(p) not in combos]
    x = tuple(v.mid_point)
    jobs = [
        Job(make_sim(cfg, paths, CaseVariant(mesh=m, time=t, fixed_cycles=v.mesh_cycles)), x)
        for m, t in combos
    ]
    out = run_jobs(jobs, n_workers, cfg.openfoam.max_retries)
    k = v.mesh_average_last
    table: dict[str, dict[str, Any]] = {}
    for (m, t), r in zip(combos, out.results, strict=True):
        if r is None:
            table[f"{m}/{t}"] = {"mesh": m, "time": t, "ok": False}
            continue
        peaks = np.asarray(r.cycle_peaks)[-k:]
        swings = np.asarray(r.extra["cycle_swings"])[-k:]
        table[f"{m}/{t}"] = {
            "mesh": m,
            "time": t,
            "ok": True,
            "T_peak": r.T_peak,
            "T_swing": r.T_swing,
            "T_peak_mean": float(peaks.mean()),
            "T_peak_sd": float(peaks.std(ddof=1)),
            "T_swing_mean": float(swings.mean()),
            "T_swing_sd": float(swings.std(ddof=1)),
            "fl_amp": r.fl_amp,
            "n_cycles": r.n_cycles,
            "wall_time_s": r.wall_time,
            "wall_per_cycle_s": r.wall_time / r.n_cycles,
            "n_cells": r.extra["n_cells_solid"] + r.extra["n_cells_fluid"],
            "n_steps": r.extra["n_steps"],
            "cycle_peaks": list(r.cycle_peaks),
            "cycle_swings": list(r.extra["cycle_swings"]),
        }
    candidates = []
    for i, m in enumerate(meshes):
        for j, t in enumerate(times):
            row = table.get(f"{m}/{t}")
            if row is None or not row["ok"]:
                continue
            checks: dict[str, Any] = {}
            finer = table.get(f"{meshes[i + 1]}/{t}") if i + 1 < len(meshes) else None
            if finer is not None and finer["ok"]:
                checks["vs_finer_mesh"] = _compare(row, finer, cfg)
            else:
                checks["vs_finer_mesh"] = {"passed": False, "note": "no finer mesh to compare"}
            smaller = table.get(f"{m}/{times[j + 1]}") if j + 1 < len(times) else None
            if smaller is not None and smaller["ok"]:
                checks["vs_smaller_dt"] = _compare(row, smaller, cfg)
            else:
                checks["vs_smaller_dt"] = {"passed": False, "note": "no smaller time step"}
            passed = all(c["passed"] for c in checks.values())
            cand = {"mesh": m, "time": t, "wall_per_cycle_s": row["wall_per_cycle_s"]}
            candidates.append({**cand, "passed": passed, **checks})
    passing = sorted((c for c in candidates if c["passed"]), key=lambda c: c["wall_per_cycle_s"])
    chosen = passing[0] if passing else None
    production = {"mesh": cfg.mesh.production, "time": cfg.time.production}
    return {
        "point": list(x),
        "cycles": v.mesh_cycles,
        "averaged_last": k,
        "table": table,
        "candidates": candidates,
        "cheapest_passing": None
        if chosen is None
        else {"mesh": chosen["mesh"], "time": chosen["time"]},
        "production": production,
        "production_is_cheapest_passing": chosen is not None
        and chosen["mesh"] == production["mesh"]
        and chosen["time"] == production["time"],
        "passed": chosen is not None,
        "tolerance_T_peak_K": cfg.targets.mesh_T_peak_K,
        "tolerance_T_swing_rel": cfg.targets.mesh_T_swing_rel,
    }


def box_points(cfg: Config) -> np.ndarray:
    """The 16 corners of the parameter box followed by its centre; shape (17, 4)."""
    b = cfg.bounds
    corners = np.array(list(itertools.product(*b)))
    return np.vstack([corners, b.mean(axis=1)])


def run(cfg: Config, paths: Paths, n_workers: int) -> dict[str, Any]:
    if paths.backend != "openfoam":
        raise ValueError("E0 verifies the OpenFOAM backend only")
    x_mid = tuple(cfg.verification.mid_point)
    log.info("E0: Stefan problem")
    stefan = stefan_check(cfg, paths)
    log.info("E0: mesh and time-step check")
    mesh = mesh_time_check(cfg, paths, n_workers)

    log.info("E0: energy balance, latent-heat sanity check and box corners")
    pts = box_points(cfg)
    jobs = [
        Job(make_sim(cfg, paths), x_mid),
        Job(make_sim(cfg, paths, CaseVariant(latent=False)), x_mid),
    ]
    jobs += [Job(make_sim(cfg, paths), tuple(p)) for p in pts]
    out = run_jobs(jobs, n_workers, cfg.openfoam.max_retries)
    mid, no_latent = out.results[0], out.results[1]
    corner_res = out.results[2:]

    energy: dict[str, Any] = {"passed": False}
    if mid is not None:
        e = mid.extra
        energy = {
            "q_in_J": e["energy_q_in_J"],
            "q_out_J": e["energy_q_out_J"],
            "de_stored_J": e["energy_de_stored_J"],
            "rel_in_out": e["energy_rel_in_out"],
            "rel_closure": e["energy_rel_closure"],
            "converged": mid.converged,
            "tolerance": cfg.targets.energy_rel,
            "passed": bool(mid.converged and abs(e["energy_rel_in_out"]) < cfg.targets.energy_rel),
        }
    sanity: dict[str, Any] = {"passed": False}
    if mid is not None and no_latent is not None:
        sanity = {
            "T_swing_pcm_K": mid.T_swing,
            "T_swing_no_latent_K": no_latent.T_swing,
            "T_peak_pcm_C": mid.T_peak,
            "T_peak_no_latent_C": no_latent.T_peak,
            "fl_amp_pcm": mid.fl_amp,
            "converged": bool(mid.converged and no_latent.converged),
            "phase": mid.phase.tolist(),
            "T_base_pcm": mid.T_base.tolist(),
            "T_base_no_latent": no_latent.T_base.tolist(),
            "fl_pcm": mid.fl.tolist(),
            "passed": bool(no_latent.T_swing > mid.T_swing),
        }

    rows = []
    for p, r in zip(pts, corner_res, strict=True):
        row: dict[str, Any] = {"x": p.tolist(), "ok": r is not None}
        if r is not None:
            row.update(
                converged=r.converged,
                n_cycles=r.n_cycles,
                wall_time_s=r.wall_time,
                T_peak=r.T_peak,
                T_swing=r.T_swing,
                fl_amp=r.fl_amp,
                fl_min=r.extra["fl_min"],
                fl_max=r.extra["fl_max"],
                phase_change=bool(r.fl_amp >= cfg.periodic.phase_change_min_amp),
            )
        rows.append(row)
    n_inactive = sum(1 for r in rows if not r.get("phase_change", False))
    walls = [r["wall_time_s"] for r in rows if r["ok"]]
    corners = {
        "rows": rows,
        "n_points": len(rows),
        "n_failed": sum(1 for r in rows if not r["ok"]),
        "n_not_converged": sum(1 for r in rows if r["ok"] and not r["converged"]),
        "n_no_phase_change": n_inactive,
        "fraction_no_phase_change": n_inactive / len(rows),
        "max_fraction": cfg.targets.corner_no_phase_change_max,
        "phase_change_min_amp": cfg.periodic.phase_change_min_amp,
        "wall_time_mean_s": float(np.mean(walls)) if walls else float("nan"),
        "wall_time_max_s": float(np.max(walls)) if walls else float("nan"),
        "runtime_budget_s": cfg.verification.runtime_budget_s,
        "passed": n_inactive / len(rows) <= cfg.targets.corner_no_phase_change_max,
    }
    result = {
        "stefan": stefan,
        "mesh_time": mesh,
        "energy": energy,
        "latent_sanity": sanity,
        "corners": corners,
        "openfoam_build": mid.extra["openfoam_build"] if mid is not None else "unknown",
        "h_top": cfg.load.h_top,
        "passed": bool(
            stefan["passed"]
            and mesh["passed"]
            and mesh["production_is_cheapest_passing"]
            and energy["passed"]
            and sanity["passed"]
            and corners["passed"]
        ),
    }
    write_json(paths.result("e0", "e0.json"), result)
    return result
