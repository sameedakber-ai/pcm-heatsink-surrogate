"""Figures, ``results/summary.json`` and the generated documents.

``README.md`` and ``docs/RESULTS_SUMMARY.md`` are rendered from Jinja2
templates in ``docs/templates/`` with ``results/summary.json`` as the only
source of numbers. ``check_docs`` re-renders both and fails if either file
differs, and scans the templates for numbers typed outside placeholders.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import jinja2
import numpy as np
import pandas as pd

from phs import plotting
from phs.config import Config, to_dict
from phs.experiments.common import Paths, read_json, write_json
from phs.geometry import cell_geometry, mesh_counts

log = logging.getLogger(__name__)

TEMPLATES = {"README.md": "README.md.j2", "docs/RESULTS_SUMMARY.md": "RESULTS_SUMMARY.md.j2"}
PARAM_TEX = {"phi": "phi", "pitch": "pitch", "q": "q", "D": "D"}


def _maybe(path: Path) -> Any:
    return read_json(path) if path.exists() else None


def gate(id_: str, name: str, target: str, value: str, passed: bool | None) -> dict[str, Any]:
    status = "n/a" if passed is None else ("pass" if passed else "FAIL")
    return {"id": id_, "name": name, "target": target, "value": value, "status": status}


def build_summary(cfg: Config, paths: Paths) -> dict[str, Any]:
    e0 = _maybe(paths.result("e0", "e0.json"))
    e1 = _maybe(paths.result("e1", "e1.json"))
    e2 = _maybe(paths.result("e2", "e2.json"))
    e2t = _maybe(paths.result("e2", "target.json"))
    e3 = _maybe(paths.result("e3", "e3.json"))
    e4 = _maybe(paths.result("e4", "e4.json"))
    e5 = _maybe(paths.result("e5", "e5.json"))
    bo = _maybe(paths.result("e4", "bo.json"))
    t = cfg.targets
    b = {p.name: [p.low, p.high] for p in cfg.parameters}
    s: dict[str, Any] = {
        "setup": {
            "period_s": cfg.load.period,
            "h_top": cfg.load.h_top,
            "T_ambient_C": cfg.load.T_ambient_C,
            "phi": b["phi"],
            "pitch_mm": [v * 1e3 for v in b["pitch"]],
            "q_kW": [v / 1e3 for v in b["q"]],
            "D": b["D"],
            "fin_height_mm": cfg.geometry.fin_height * 1e3,
            "base_mm": cfg.geometry.base_thickness * 1e3,
            "lid_mm": cfg.geometry.lid_thickness * 1e3,
            "mushy_K": cfg.phase_change.mushy_range,
            "Cu": cfg.phase_change.Cu,
            "mesh": cfg.mesh.production,
            "mesh_dx_mm": cfg.mesh.levels[cfg.mesh.production].dx * 1e3,
            "mesh_dy_mm": cfg.mesh.levels[cfg.mesh.production].dy * 1e3,
            "time_level": cfg.time.production,
            "max_delta_t": cfg.time.levels[cfg.time.production].max_delta_t,
            "max_courant": cfg.time.levels[cfg.time.production].max_courant,
            "tolerance_K": cfg.periodic.tolerance_K,
            "max_cycles": cfg.periodic.max_cycles,
            "phase_change_min_amp": cfg.periodic.phase_change_min_amp,
            "n_workers": cfg.openfoam.n_workers,
        },
        "targets": to_dict(t),
    }
    gates: list[dict[str, Any]] = []
    if e0:
        st, mt, en, ls, co = (
            e0[k] for k in ("stefan", "mesh_time", "energy", "latent_sanity", "corners")
        )
        prod = next(
            c
            for c in mt["candidates"]
            if c["mesh"] == mt["production"]["mesh"] and c["time"] == mt["production"]["time"]
        )
        s["e0"] = {
            "openfoam_build": e0["openfoam_build"],
            "stefan_rel_error_pct": [100 * v for v in st["rel_error"]],
            "stefan_max_pct": 100 * st["max_abs_rel_error"],
            "mesh_table": list(mt["table"].values()),
            "mesh_cycles": mt["cycles"],
            "mesh_averaged": mt["averaged_last"],
            "production": mt["production"],
            "cheapest_passing": mt["cheapest_passing"],
            "prod_vs_finer_mesh": prod["vs_finer_mesh"],
            "prod_vs_smaller_dt": prod["vs_smaller_dt"],
            "energy_rel_pct": 100 * en.get("rel_in_out", math.nan),
            "energy_closure_pct": 100 * en.get("rel_closure", math.nan),
            "T_swing_pcm": ls.get("T_swing_pcm_K"),
            "T_swing_no_latent": ls.get("T_swing_no_latent_K"),
            "T_peak_pcm": ls.get("T_peak_pcm_C"),
            "T_peak_no_latent": ls.get("T_peak_no_latent_C"),
            "corners_inactive": co["n_no_phase_change"],
            "corners_n": co["n_points"],
            "corners_fraction_pct": 100 * co["fraction_no_phase_change"],
            "corners_not_converged": co["n_not_converged"],
            "corners_wall_mean_s": co["wall_time_mean_s"],
            "corners_wall_max_s": co["wall_time_max_s"],
            "corner_rows": co["rows"],
            "passed": e0["passed"],
        }
        fm, sd = prod["vs_finer_mesh"], prod["vs_smaller_dt"]
        gates += [
            gate(
                "E0",
                "Stefan front error, 3 times",
                f"< {100 * t.stefan_front_rel:g}%",
                f"{100 * st['max_abs_rel_error']:.2f}%",
                st["passed"],
            ),
            gate(
                "E0",
                "mesh: T_peak change to finer mesh",
                f"< {t.mesh_T_peak_K:g} K",
                f"{fm.get('dT_peak_K', math.nan):.3f} K",
                fm.get("dT_peak_K", math.inf) < t.mesh_T_peak_K,
            ),
            gate(
                "E0",
                "mesh: T_swing change to finer mesh",
                f"< {100 * t.mesh_T_swing_rel:g}%",
                f"{100 * fm.get('dT_swing_rel', math.nan):.2f}%",
                fm.get("dT_swing_rel", math.inf) < t.mesh_T_swing_rel,
            ),
            gate(
                "E0",
                "time step: T_peak change to smaller step",
                f"< {t.mesh_T_peak_K:g} K",
                f"{sd.get('dT_peak_K', math.nan):.3f} K",
                sd.get("dT_peak_K", math.inf) < t.mesh_T_peak_K,
            ),
            gate(
                "E0",
                "time step: T_swing change to smaller step",
                f"< {100 * t.mesh_T_swing_rel:g}%",
                f"{100 * sd.get('dT_swing_rel', math.nan):.2f}%",
                sd.get("dT_swing_rel", math.inf) < t.mesh_T_swing_rel,
            ),
            gate(
                "E0",
                "cycle energy balance (in vs out)",
                f"< {100 * t.energy_rel:g}%",
                f"{100 * abs(en.get('rel_in_out', math.nan)):.2f}%",
                en["passed"],
            ),
            gate(
                "E0",
                "T_swing with L = 0 exceeds T_swing with PCM",
                "L = 0 larger",
                f"{ls.get('T_swing_no_latent_K', math.nan):.1f} K vs "
                f"{ls.get('T_swing_pcm_K', math.nan):.1f} K",
                ls["passed"],
            ),
            gate(
                "E0",
                "corners + centre without phase change",
                f"<= {100 * t.corner_no_phase_change_max:g}%",
                f"{co['n_no_phase_change']}/{co['n_points']} "
                f"({100 * co['fraction_no_phase_change']:.0f}%)",
                co["passed"],
            ),
        ]
    if e1:
        s["e1"] = e1
        gates.append(
            gate(
                "E1",
                "pool runs successful and periodic",
                f">= {100 * t.pool_success_min:g}%",
                f"{100 * e1['success_fraction']:.1f}% ({e1['n_usable_train']} + "
                f"{e1['n_usable_test']} usable)",
                e1["passed"],
            )
        )
    if e2 and e2t:
        st2 = e2["strategies"]
        s["e2"] = {
            "target_rmse": e2["target_rmse"],
            "test_range": e2["test_range"],
            "n_to_target": {k: v["n_to_target_median"] for k, v in st2.items()},
            "n_reached": {k: v["n_reached"] for k, v in st2.items()},
            "final_rmse": {k: v["final_median"] for k, v in st2.items()},
            "best": e2["best_strategy"],
            "saving_pct": e2["saving_vs_random_pct"],
            "wilcoxon": e2["wilcoxon"],
            "best_vs_maximin": e2.get("best_vs_maximin", {}),
            "n_seeds": e2["n_seeds"],
            "n_pool": e2["n_pool"],
            "n_test": e2["n_test"],
            "n_max": e2["n_max"],
            "sizes": e2["sizes"],
        }
        gates.append(
            gate(
                "E2",
                "N to reach RMSE target (best strategy, median)",
                f"RMSE <= {e2['target_rmse']:.2f} K (no pass/fail)",
                f"{e2['best_strategy']}: "
                + (
                    f"{st2[e2['best_strategy']]['n_to_target_median']:.0f}"
                    if math.isfinite(st2[e2["best_strategy"]]["n_to_target_median"])
                    else "not reached"
                ),
                None,
            )
        )
    if e3:
        g = e3["gate"]
        s["e3"] = {k: v for k, v in e3.items() if k != "records"}
        gates.append(
            gate(
                "E3",
                f"GP 90% coverage at N = {g['n']}",
                f"{100 * g['range'][0]:.0f}% to {100 * g['range'][1]:.0f}%",
                f"{100 * g['gp_coverage']:.0f}%",
                g["passed"],
            )
        )
    if e4:
        s["e4"] = e4
        for c in e4["cases"]:
            val = (
                f"CFD {c['cfd_T_peak_opt']:.2f} °C vs GP {c['gp_T_peak_opt']:.2f} ± "
                f"{1.96 * c['gp_sd_opt']:.2f} °C"
                if c.get("cfd_ok")
                else "CFD failed"
            )
            gates.append(
                gate(
                    "E4",
                    f"optimum check, D = {c['D']:g}",
                    f"inside GP 95% or within {t.e4_abs_K:g} K",
                    val,
                    c["passed"],
                )
            )
    if e5:
        s["e5"] = e5
    if bo:
        lo = cfg.bounds[0, 0]
        near = [
            h
            for h in bo["history"]
            if h["converged"] and h["x"][0] <= lo + 0.01 * (cfg.bounds[0, 1] - lo)
        ]
        if near:
            bo = dict(bo)
            bo["n_phi_low"] = len(near)
            bo["phi_low_pitch_range"] = [min(h["x"][1] for h in near), max(h["x"][1] for h in near)]
            bo["phi_low_T_range_K"] = max(h["T_peak"] for h in near) - min(
                h["T_peak"] for h in near
            )
        s["bo"] = bo
    if e1 and e4:
        cfd_mean = e1["wall_time_mean_s"]
        gp_t = e4["timing"]["gp_eval_single_s"]
        s["timing"] = {
            "cfd_mean_s": cfd_mean,
            "cfd_median_s": e1["wall_time_median_s"],
            "gp_eval_single_s": gp_t,
            "gp_eval_batch_s": e4["timing"]["gp_eval_batch_s"],
            "speedup_single": cfd_mean / gp_t,
        }
    s["gates"] = gates
    return s


def make_figures(cfg: Config, paths: Paths, s: dict[str, Any]) -> list[Path]:
    plotting.style()
    out, dpi = paths.figures, cfg.plotting.dpi
    made: list[Path] = []
    mid = cfg.verification.mid_point
    geo = cell_geometry(mid[0], mid[1], cfg.geometry)
    made += plotting.fig_geometry(geo, cfg.load.period, mid[3], cfg.load.h_top, out, dpi)
    e0p = paths.result("e0", "e0.json")
    if e0p.exists():
        e0 = read_json(e0p)
        made += plotting.fig_base_temperature(e0, mid[3], out, dpi)
        made += plotting.fig_verification(e0, out, dpi)
    snaps = []
    from phs.experiments.common import make_sim

    sim = make_sim(cfg, paths)
    for x in cfg.snapshots.designs:
        p = paths.snapshots / f"{sim.cache_key(x)}.npz"
        if p.exists():
            d = dict(np.load(p))
            d["geo"] = cell_geometry(x[0], x[1], cfg.geometry)
            d["counts"] = mesh_counts(d["geo"], cfg.mesh.levels[cfg.mesh.production], cfg.mesh)
            d["label"] = f"phi = {x[0]:g}, pitch = {x[1] * 1e3:g} mm"
            snaps.append(d)
    if len(snaps) == len(cfg.snapshots.designs):
        made += plotting.fig_snapshots(snaps, out, dpi)
    if "e2" in s:
        made += plotting.fig_learning_curves(read_json(paths.result("e2", "e2.json")), out, dpi)
    if "e3" in s:
        made += plotting.fig_gp_vs_ensemble(s["e3"], cfg.targets.e3_gp_coverage, out, dpi)
    if "e4" in s:
        maps = dict(np.load(paths.result("e4", "maps.npz")))
        made += plotting.fig_design_maps(s["e4"], maps, out, dpi)
        if "loads" in s["e4"]:
            made += plotting.fig_phi_tradeoff(s["e4"], out, dpi)
    if "e5" in s:
        made += plotting.fig_sensitivity(s["e5"], PARAM_TEX, out, dpi)
    if "bo" in s:
        made += plotting.fig_bo(s["bo"], out, dpi)
    return made


def pool_runtime_table(paths: Paths) -> list[dict[str, Any]]:
    p = paths.table("pool.csv")
    if not p.exists():
        return []
    df = pd.read_csv(p)
    df = df[df["ok"]]
    return [
        {
            "split": split,
            "n": len(g),
            "mean_s": float(g["wall_time"].mean()),
            "median_s": float(g["wall_time"].median()),
            "max_s": float(g["wall_time"].max()),
            "total_h": float(g["wall_time"].sum() / 3600),
        }
        for split, g in df.groupby("split")
    ]


def _env() -> jinja2.Environment:
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(
            str(Path(__file__).resolve().parents[2] / "docs" / "templates")
        ),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["f0"] = lambda v: "n/a" if v is None or not math.isfinite(v) else f"{v:.0f}"
    env.filters["f1"] = lambda v: "n/a" if v is None or not math.isfinite(v) else f"{v:.1f}"
    env.filters["f2"] = lambda v: "n/a" if v is None or not math.isfinite(v) else f"{v:.2f}"
    env.filters["f3"] = lambda v: "n/a" if v is None or not math.isfinite(v) else f"{v:.3f}"
    env.filters["g"] = lambda v: f"{v:g}"
    env.filters["pct"] = lambda v: "n/a" if v is None or not math.isfinite(v) else f"{100 * v:.0f}%"
    env.filters["p"] = lambda v: "n/a" if v is None else (f"{v:.1e}" if v < 1e-3 else f"{v:.3f}")
    env.filters["sci"] = lambda v: f"{v:.1e}"
    env.filters["sci10"] = lambda v: (
        f"{v / 10 ** math.floor(math.log10(v)):.1f} x 10^{math.floor(math.log10(v))}"
    )
    return env


def render_docs(repo: Path, s: dict[str, Any]) -> dict[str, str]:
    """Rendered text of each generated document (path relative to the repo)."""
    env = _env()
    tdir = repo / "docs" / "templates"
    out = {}
    for rel, tpl in TEMPLATES.items():
        if (tdir / tpl).exists():
            out[rel] = env.get_template(tpl).render(s=_none_to_nan(s))
    return out


def _none_to_nan(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return float("nan")
    if isinstance(obj, dict):
        return {k: _none_to_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_none_to_nan(v) for v in obj]
    if obj is None:
        return float("nan")
    return obj


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    s = build_summary(cfg, paths)
    s["runtime_table"] = pool_runtime_table(paths)
    made = make_figures(cfg, paths, s)
    s["figures"] = sorted(p.name for p in made)
    summary_path = paths.results / (
        "summary.json" if paths.backend == "openfoam" else f"summary_{paths.backend}.json"
    )
    write_json(summary_path, s)
    if paths.backend == "openfoam":
        for rel, text in render_docs(paths.repo, read_json(summary_path)).items():
            (paths.repo / rel).write_text(text)
    return s


# Result-like numbers typed into a template outside a placeholder: decimals,
# percentages, and numbers followed by a temperature unit.
NUM_RE = re.compile(r"(?<![\w.^])\d+\.\d+|(?<![\w.^])\d+(?:\.\d+)?\s*(?:%|K\b|°C|degC)")


def check_docs(paths: Paths) -> list[str]:
    """Problems found; empty if the generated documents match results/summary.json."""
    problems = []
    sp = paths.results / "summary.json"
    if not sp.exists():
        return ["results/summary.json does not exist; run `make report` first"]
    s = read_json(sp)
    for rel, text in render_docs(paths.repo, s).items():
        p = paths.repo / rel
        if not p.exists():
            problems.append(f"{rel} is missing")
        elif p.read_text() != text:
            problems.append(f"{rel} differs from its rendering with results/summary.json")
    tdir = paths.repo / "docs" / "templates"
    for tpl in TEMPLATES.values():
        tp = tdir / tpl
        if not tp.exists():
            continue
        body = tp.read_text().split("## References")[0]
        stripped = re.sub(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", " ", body, flags=re.S)
        stripped = re.sub(r"\]\([^)]*\)", "]", stripped)  # link targets
        stripped = re.sub(r"`[^`]*`", " ", stripped)  # code spans
        for line in stripped.splitlines():
            for m in NUM_RE.finditer(line):
                problems.append(
                    f"{tpl}: number '{m.group()}' typed outside a placeholder: {line.strip()[:90]}"
                )
    return problems
