"""OpenFOAM backend: render a case from a Jinja2 template, run it, parse the output.

Supported version: OpenFOAM 12 (openfoam.org). The heat-sink case is a
two-region conjugate case run with ``foamMultiRun``: region ``solid``
(aluminium base and fin, solver module ``solid``) and region ``fluid`` (PCM,
solver module ``fluid`` with the ``solidificationMelting`` fvModel), coupled by
``coupledTemperature`` on the ``mappedWall`` interfaces that
``splitMeshRegions -cellZones`` creates. Keywords were checked against the
installed sources (see docs/DECISIONS.md).

The case is advanced one heating period at a time: after each period the base
temperature series is parsed and the run stops when the cycle peak changes by
less than the periodic tolerance, or at the cycle cap.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jinja2
import numpy as np

from phs.cache import ResultCache, canonical_x, hash_files, hash_payload
from phs.config import KELVIN_OFFSET, Config, to_dict
from phs.geometry import block_mesh_context, cell_geometry, mesh_counts
from phs.postprocess import (
    cycle_energy,
    cycle_extrema,
    final_cycle_metrics,
    integrate_heat,
    merge_segments,
    parse_field_value,
    parse_scalar_field,
    parse_vector_field,
    parse_wall_heat_flux,
    periodic_converged,
)
from phs.simulators.base import SimResult

log = logging.getLogger(__name__)

FIELD_ALPHA = "phaseChange:alpha1"
TEMPLATE_RENAMES = {"liquidFraction": FIELD_ALPHA}
SOLVER_LOG = "log.foamMultiRun"
DONE_MARKER = "phs_done.json"
BACKEND_VERSION = 1  # bump when parsing or the run protocol changes


class SimulationError(RuntimeError):
    """A CFD run failed; ``log_path`` points to the solver log."""

    def __init__(self, message: str, log_path: Path) -> None:
        super().__init__(f"{message} (log: {log_path})")
        self.log_path = log_path


@dataclass(frozen=True)
class CaseVariant:
    """Options that change the case without changing the design-and-load vector.

    Attributes:
        mesh: mesh level name in ``cfg.mesh.levels`` (None: production level).
        time: time-step level name in ``cfg.time.levels`` (None: production level).
        latent: False replaces the latent heat by a negligible value (E0 sanity check;
            the fvModel divides by L, so exactly zero is not possible).
        h_top: lid heat-transfer coefficient in W/(m^2 K) (None: config value).
        fixed_cycles: run exactly this many cycles whatever the convergence
            (None: stop at the periodic criterion or the cap). Used by the E0
            mesh and time-step study, which averages over the last cycles.
    """

    mesh: str | None = None
    time: str | None = None
    latent: bool = True
    h_top: float | None = None
    fixed_cycles: int | None = None

    def key_dict(self) -> dict[str, Any]:
        """Fields entering the cache key. ``fixed_cycles`` is omitted when unset so
        that keys of runs made before the option existed stay valid."""
        d = asdict(self)
        if d["fixed_cycles"] is None:
            del d["fixed_cycles"]
        return d


def template_files(template_dir: Path) -> list[Path]:
    return sorted(p for p in template_dir.rglob("*") if p.is_file())


def render_case(template_dir: Path, out_dir: Path, context: dict[str, Any]) -> list[Path]:
    """Render every file of ``template_dir`` into ``out_dir`` (undefined variables raise)."""
    env = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=True)
    written = []
    for src in template_files(template_dir):
        rel = src.relative_to(template_dir)
        dest = out_dir / rel.parent / TEMPLATE_RENAMES.get(rel.name, rel.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(env.from_string(src.read_text()).render(**context))
        written.append(dest)
    return written


def heatsink_context(
    cfg: Config, x: np.ndarray | tuple[float, ...], variant: CaseVariant
) -> dict[str, Any]:
    """All template values for one heat-sink case (pure function).

    x = (phi, pitch m, q W/m^2, D). The square wave of ``externalTemperature``
    is amplitude a, level l and mark/space ratio r: q(t) = a + l during the
    mark and l - a otherwise, with the mark lasting r / (1 + r) of the period.
    a = l = q / 2 and r = D / (1 - D) give q for D P, then 0.
    """
    phi, pitch, q, D = (float(v) for v in x)
    geo = cell_geometry(phi, pitch, cfg.geometry)
    level = cfg.mesh.levels[variant.mesh or cfg.mesh.production]
    counts = mesh_counts(geo, level, cfg.mesh)
    pcm, fin, pc, ld, tm = cfg.pcm, cfg.fin, cfg.phase_change, cfg.load, cfg.time
    tl = tm.levels[variant.time or tm.production]
    T_m = pcm.T_melt_C + KELVIN_OFFSET
    ctx: dict[str, Any] = block_mesh_context(geo, counts, cfg.geometry.depth)
    ctx.update(
        end_time=ld.period,
        initial_delta_t=tm.initial_delta_t,
        write_interval=ld.period / cfg.periodic.writes_per_cycle,
        purge_write=0,
        max_courant=tl.max_courant,
        max_di=tm.max_di,
        max_delta_t=tl.max_delta_t,
        n_outer=tm.n_outer,
        gravity=cfg.gravity,
        pcm_mol_weight=pcm.mol_weight,
        pcm_rho=pcm.density,
        pcm_cp=pcm.cp,
        pcm_mu=pcm.viscosity,
        pcm_prandtl=pcm.prandtl,
        pcm_beta=pcm.beta,
        T_sol=T_m - 0.5 * pc.mushy_range,
        T_liq=T_m + 0.5 * pc.mushy_range,
        latent_heat=pcm.latent_heat if variant.latent else pc.latent_off_value,
        relax=pc.relax,
        Cu=pc.Cu,
        cu_q=pc.q,
        al_rho=fin.density,
        al_cp=fin.cp,
        al_k=fin.conductivity,
        h_top=variant.h_top if variant.h_top is not None else ld.h_top,
        T_amb=ld.T_ambient_C + KELVIN_OFFSET,
        T_init=ld.T_init_C + KELVIN_OFFSET,
        q_half=0.5 * q,
        frequency=1.0 / ld.period,
        mark_space=D / (1.0 - D),
    )
    return ctx


def _bash(cmd: str, cfg: Config, cwd: Path, timeout: float) -> subprocess.CompletedProcess:
    """Run ``cmd`` in an OpenFOAM environment, in its own process group.

    On timeout the whole group is killed, so that no solver process outlives
    its driver and writes into a directory that a retry has cleared.
    """
    full = (
        f"source {cfg.openfoam.bashrc} && "
        f'[ "$WM_PROJECT_VERSION" = "{cfg.openfoam.expected_version}" ] && {cmd}'
    )
    proc = subprocess.Popen(
        ["bash", "-c", full],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def _time_dirs(case: Path) -> dict[float, Path]:
    out = {}
    for p in case.iterdir():
        if not p.is_dir():
            continue
        try:
            out[float(p.name)] = p
        except ValueError:
            continue
    return out


def _read_series(pp: Path, rel: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Merge a field-value file over all restart directories ``pp/<t0>/rel``."""
    segs = [parse_field_value(p.read_text()) for p in sorted(pp.glob(f"*/{rel}"))]
    if not segs:
        raise FileNotFoundError(f"no {rel} under {pp}")
    return merge_segments(segs)


def _read_heat_flux(pp: Path, patch: str) -> tuple[np.ndarray, np.ndarray]:
    segs = []
    for p in sorted(pp.glob("*/wallHeatFlux.dat")):
        t, Q = parse_wall_heat_flux(p.read_text(), patch)
        segs.append((t, {"Q": Q}))
    if not segs:
        raise FileNotFoundError(f"no wallHeatFlux.dat under {pp}")
    t, cols = merge_segments(segs)
    return t, cols["Q"]


class HeatSinkSimulator:
    """Runs the conjugate heat-sink case with OpenFOAM and caches parsed results.

    Args:
        cfg: configuration.
        repo_root: repository root (templates are read from ``cases/``).
        runs_dir: where raw run directories ``<key>/`` are created.
        cache: parsed-result cache.
        variant: mesh, time step, latent heat and lid options.
        snapshot_dir: where snapshot ``.npz`` files are written (optional).
    """

    name = "openfoam"

    def __init__(
        self,
        cfg: Config,
        repo_root: Path,
        runs_dir: Path,
        cache: ResultCache,
        variant: CaseVariant | None = None,
        snapshot_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.repo_root = Path(repo_root)
        self.runs_dir = Path(runs_dir)
        self.cache = cache
        self.variant = variant or CaseVariant()
        self.snapshot_dir = snapshot_dir

    @property
    def template_dir(self) -> Path:
        return self.repo_root / "cases" / "heatsink_template"

    def cache_key(self, x: np.ndarray | tuple[float, ...]) -> str:
        x = canonical_x(x)
        payload = {
            "backend": self.name,
            "backend_version": BACKEND_VERSION,
            "openfoam_version": self.cfg.openfoam.expected_version,
            "variant": self.variant.key_dict(),
            "x": canonical_x(x),
            "context": heatsink_context(self.cfg, x, self.variant),
            "templates": hash_files(template_files(self.template_dir)),
            "periodic": to_dict(self.cfg.periodic),
            "period": self.cfg.load.period,
        }
        return hash_payload(payload)

    # ---- side effects ---------------------------------------------------
    def run(self, x: np.ndarray | tuple[float, ...], snapshots: bool = False) -> SimResult:
        """Return the cached result or run the case. Raises SimulationError on failure."""
        x = tuple(canonical_x(x))
        key = self.cache_key(x)
        run_dir = self.runs_dir / key
        hit = self.cache.get(key)
        if hit is not None and (not snapshots or self._snapshot_path(key).exists()):
            return hit
        if hit is not None and (run_dir / DONE_MARKER).exists():
            self._extract_snapshots(run_dir, key, hit.n_cycles)
            return hit
        result = self._execute(x, key, run_dir)
        if snapshots:
            self._extract_snapshots(run_dir, key, result.n_cycles)
        self.cache.put(result)
        return result

    def _snapshot_path(self, key: str) -> Path:
        if self.snapshot_dir is None:
            raise ValueError("snapshot_dir is not set")
        return self.snapshot_dir / f"{key}.npz"

    def _execute(self, x: np.ndarray | tuple[float, ...], key: str, run_dir: Path) -> SimResult:
        cfg = self.cfg
        if run_dir.exists():
            for old in run_dir.iterdir():  # clear a previous attempt, keep the driver log
                if old.name == "phs.log":
                    continue
                shutil.rmtree(old) if old.is_dir() else old.unlink()
        run_dir.mkdir(parents=True, exist_ok=True)
        ctx = heatsink_context(cfg, x, self.variant)
        render_case(self.template_dir, run_dir, ctx)
        t_start = time.perf_counter()
        proc = _bash(
            "blockMesh > log.blockMesh 2>&1 && "
            "splitMeshRegions -cellZones -overwrite > log.splitMeshRegions 2>&1",
            cfg,
            run_dir,
            cfg.openfoam.timeout_s,
        )
        if proc.returncode != 0:
            raise SimulationError("meshing failed", run_dir / "log.splitMeshRegions")
        P = cfg.load.period
        peaks: list[float] = []
        converged = False
        n = 0
        fixed = self.variant.fixed_cycles
        for n in range(1, (fixed or cfg.periodic.max_cycles) + 1):
            self._set_end_time(run_dir, n * P)
            remaining = cfg.openfoam.timeout_s - (time.perf_counter() - t_start)
            if remaining <= 0:
                raise SimulationError("timeout", run_dir / SOLVER_LOG)
            try:
                proc = _bash(f"foamMultiRun >> {SOLVER_LOG} 2>&1", cfg, run_dir, remaining)
            except subprocess.TimeoutExpired as exc:
                raise SimulationError("timeout", run_dir / SOLVER_LOG) from exc
            if proc.returncode != 0:
                raise SimulationError(f"exit code {proc.returncode}", run_dir / SOLVER_LOG)
            t_b, cols = _read_series(
                run_dir / "postProcessing/solid/baseT", "surfaceFieldValue.dat"
            )
            if abs(t_b[-1] - n * P) > 1e-6 * P:
                raise SimulationError(f"output ends at {t_b[-1]} s, expected {n * P}", run_dir)
            mx, _ = cycle_extrema(t_b, cols["areaAverage(T)"], P, n)
            peaks = list(mx - KELVIN_OFFSET)
            self._prune(run_dir, (n - 1) * P)
            converged = n >= cfg.periodic.min_cycles and periodic_converged(
                np.array(peaks), cfg.periodic.tolerance_K, cfg.periodic.min_cycles
            )
            if converged and fixed is None:
                break
        wall = time.perf_counter() - t_start
        (run_dir / DONE_MARKER).write_text(
            f'{{"n_cycles": {n}, "converged": {str(converged).lower()}}}'
        )
        return self._parse(run_dir, x, key, ctx, n, converged, wall)

    @staticmethod
    def _set_end_time(run_dir: Path, end: float) -> None:
        p = run_dir / "system/controlDict"
        text = re.sub(r"^endTime\s+[^;]+;", f"endTime         {end!r};", p.read_text(), flags=re.M)
        p.write_text(text)

    @staticmethod
    def _prune(run_dir: Path, keep_from: float) -> None:
        """Delete field writes before ``keep_from`` s (keeps 0 and the latest cycle)."""
        for t, p in _time_dirs(run_dir).items():
            if 0.0 < t < keep_from - 1e-9:
                shutil.rmtree(p)

    def _parse(
        self,
        run_dir: Path,
        x: np.ndarray | tuple[float, ...],
        key: str,
        ctx: dict[str, Any],
        n_cycles: int,
        converged: bool,
        wall: float,
    ) -> SimResult:
        cfg = self.cfg
        P = cfg.load.period
        pp = run_dir / "postProcessing"
        t_b, cb = _read_series(pp / "solid/baseT", "surfaceFieldValue.dat")
        T_b = cb["areaAverage(T)"] - KELVIN_OFFSET
        t_f, cf = _read_series(pp / "fluid/pcmAverages", "volFieldValue.dat")
        fl = cf[f"volAverage({FIELD_ALPHA})"]
        T_pcm = cf["volAverage(T)"]
        t_s, cs = _read_series(pp / "solid/solidAverages", "volFieldValue.dat")
        T_al = cs["volAverage(T)"]
        t_h, Q_h = _read_heat_flux(pp / "solid/solidHeatFlux", "heater")
        t_ts, Q_ts = _read_heat_flux(pp / "solid/solidHeatFlux", "top")

        mx, mn = cycle_extrema(t_b, T_b, P, n_cycles)
        m = final_cycle_metrics(t_b, T_b, t_f, fl, P, n_cycles, cfg.periodic.n_phase)

        t0, t1 = (n_cycles - 1) * P, n_cycles * P
        depth = ctx["dz"]
        geo = cell_geometry(float(x[0]), float(x[1]), cfg.geometry)
        V_pcm, V_al = geo.pcm_area * depth, geo.solid_area * depth
        q_in = integrate_heat(t_h, Q_h, t0, t1)
        q_out = -integrate_heat(t_ts, Q_ts, t0, t1)

        def at(t: np.ndarray, y: np.ndarray, tt: float) -> float:
            return float(np.interp(tt, t, y))

        de = (
            cfg.fin.density * V_al * cfg.fin.cp * (at(t_s, T_al, t1) - at(t_s, T_al, t0))
            + cfg.pcm.density * V_pcm * cfg.pcm.cp * (at(t_f, T_pcm, t1) - at(t_f, T_pcm, t0))
            + cfg.pcm.density * V_pcm * ctx["latent_heat"] * (at(t_f, fl, t1) - at(t_f, fl, t0))
        )
        eb = cycle_energy(q_in, q_out, de)

        text = (run_dir / SOLVER_LOG).read_text()
        build = re.search(r"Build\s*:\s*(\S+)", text)
        n_steps = len(re.findall(r"^\s*Time = ", text, flags=re.M))
        co = [float(v) for v in re.findall(r"Courant Number mean: \S+ max: (\S+)", text)]
        extra = {
            "energy_q_in_J": eb.q_in,
            "energy_q_out_J": eb.q_out,
            "energy_de_stored_J": eb.de_stored,
            "energy_rel_in_out": eb.rel_in_out,
            "energy_rel_closure": eb.rel_closure,
            "fl_mean": float(np.mean(m.fl)),
            "fl_min": float(np.min(m.fl)),
            "fl_max": float(np.max(m.fl)),
            "T_base_min": float(np.min(m.T_base)),
            "n_cells_solid": int(
                (ctx["nx_fin"] + ctx["nx_pcm"]) * (ctx["ny_base"] + ctx["ny_lid"])
                + ctx["nx_fin"] * ctx["ny_fin"]
            ),
            "n_cells_fluid": int(ctx["nx_pcm"] * ctx["ny_fin"]),
            "n_steps": n_steps,
            "max_courant_observed": max(co) if co else math.nan,
            "openfoam_build": build.group(1) if build else "unknown",
            "variant": asdict(self.variant),
            "h_top": ctx["h_top"],
            "cycle_swings": (mx - mn).tolist(),
        }
        return SimResult(
            x=tuple(float(v) for v in x),
            T_peak=m.T_peak,
            T_swing=m.T_swing,
            fl_amp=m.fl_amp,
            converged=converged,
            n_cycles=n_cycles,
            cycle_peaks=mx,
            phase=m.phase,
            T_base=m.T_base,
            fl=m.fl,
            wall_time=wall,
            backend=self.name,
            key=key,
            extra=extra,
        )

    def _extract_snapshots(self, run_dir: Path, key: str, n_cycles: int) -> Path:
        """Save T (both regions) and the liquid fraction at the final-cycle writes.

        Writes ``<key>.npz`` with: times (n_t,), phases (n_t,), solid_xy (n_s, 2),
        fluid_xy (n_f, 2) cell centres in m, T_solid (n_t, n_s) and T_fluid
        (n_t, n_f) in degC, and alpha (n_t, n_f).
        """
        P = self.cfg.load.period
        t0 = (n_cycles - 1) * P
        dirs = {t: p for t, p in _time_dirs(run_dir).items() if t > t0 + 1e-9}
        if not dirs:
            raise SimulationError("no final-cycle field writes", run_dir)
        times = sorted(dirs)
        proc = _bash(
            f"foamPostProcess -func writeCellCentres -region solid -time {times[0]!r} "
            "> log.cellCentres.solid 2>&1 && "
            f"foamPostProcess -func writeCellCentres -region fluid -time {times[0]!r} "
            "> log.cellCentres.fluid 2>&1",
            self.cfg,
            run_dir,
            self.cfg.openfoam.timeout_s,
        )
        if proc.returncode != 0:
            raise SimulationError("writeCellCentres failed", run_dir / "log.cellCentres.solid")
        d0 = dirs[times[0]]
        solid_xy = parse_vector_field((d0 / "solid/C").read_text())[:, :2]
        fluid_xy = parse_vector_field((d0 / "fluid/C").read_text())[:, :2]
        T_s, T_f, al = [], [], []

        def field(path: Path, n: int) -> np.ndarray:
            v = parse_scalar_field(path.read_text())
            return np.full(n, v[0]) if v.size == 1 else v  # "uniform" fields

        n_s, n_f = len(solid_xy), len(fluid_xy)
        for t in times:
            d = dirs[t]
            T_s.append(field(d / "solid/T", n_s) - KELVIN_OFFSET)
            T_f.append(field(d / "fluid/T", n_f) - KELVIN_OFFSET)
            al.append(field(d / f"fluid/{FIELD_ALPHA}", n_f))
        out = self._snapshot_path(key)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            times=np.array(times),
            phases=(np.array(times) - t0) / P,
            solid_xy=solid_xy,
            fluid_xy=fluid_xy,
            T_solid=np.array(T_s),
            T_fluid=np.array(T_f),
            alpha=np.array(al),
        )
        return out


# ---------------------------------------------------------------- Stefan


def stefan_context(cfg: Config, max_delta_t: float | None = None) -> dict[str, Any]:
    """Template values for the 1D Stefan case (pure function)."""
    s, pcm, pc = cfg.stefan, cfg.pcm, cfg.phase_change
    T_m = pcm.T_melt_C + KELVIN_OFFSET
    return {
        "density": pcm.density,
        "cp": pcm.cp,
        "viscosity": pcm.viscosity,
        "prandtl": pcm.prandtl,
        "mol_weight": pcm.mol_weight,
        "beta": pcm.beta,
        "latent_heat": pcm.latent_heat,
        "T_sol": T_m - 0.5 * s.mushy_range,
        "T_liq": T_m + 0.5 * s.mushy_range,
        "Cu": pc.Cu,
        "q": pc.q,
        "relax": pc.relax,
        "alpha1e": 0.0,
        "initial_delta_t": cfg.time.initial_delta_t,
        "max_courant": cfg.time.levels[cfg.time.production].max_courant,
        "write_precision": 10,
        "p_ref": 0.0,
        "width": s.length,
        "height": s.thickness,
        "depth": s.thickness,
        "nx": s.n_cells,
        "gravity": 0.0,
        "end_time": s.end_time,
        "max_delta_t": max_delta_t if max_delta_t is not None else s.max_delta_t,
        "write_interval": s.end_time,
        "T_init": s.T_init_C + KELVIN_OFFSET,
        "T_wall": s.T_wall_C + KELVIN_OFFSET,
        "liquid_init": 0.0,
    }


def run_stefan(
    cfg: Config, repo_root: Path, runs_dir: Path, cache_dir: Path, max_delta_t: float | None = None
) -> dict[str, Any]:
    """Run (or load from cache) the 1D Stefan case; return front positions.

    The front position is the liquid volume divided by the cross-section,
    s = f_l,avg * length.
    """
    tpl = Path(repo_root) / "cases" / "stefan1d_template"
    ctx = stefan_context(cfg, max_delta_t)
    key = hash_payload(
        {
            "backend": "openfoam-stefan",
            "backend_version": BACKEND_VERSION,
            "context": ctx,
            "templates": hash_files(template_files(tpl)),
            "check_times": cfg.stefan.check_times,
        }
    )
    hit = Path(cache_dir) / f"{key}.json"
    if hit.exists():
        return json.loads(hit.read_text())
    run_dir = Path(runs_dir) / key
    if run_dir.exists():
        shutil.rmtree(run_dir)
    render_case(tpl, run_dir, ctx)
    t_start = time.perf_counter()
    proc = _bash(
        "blockMesh > log.blockMesh 2>&1 && foamRun > log.foamRun 2>&1",
        cfg,
        run_dir,
        cfg.openfoam.timeout_s,
    )
    wall = time.perf_counter() - t_start
    if proc.returncode != 0:
        raise SimulationError(f"exit code {proc.returncode}", run_dir / "log.foamRun")
    t, cols = parse_field_value(
        (run_dir / "postProcessing/volAverages/0/volFieldValue.dat").read_text()
    )
    fl = cols[f"volAverage({FIELD_ALPHA})"]
    out = {
        "key": key,
        "max_delta_t": ctx["max_delta_t"],
        "n_cells": cfg.stefan.n_cells,
        "check_times": list(cfg.stefan.check_times),
        "front_m": [float(np.interp(tc, t, fl)) * ctx["width"] for tc in cfg.stefan.check_times],
        "times": t[:: max(1, len(t) // 400)].tolist(),
        "front_series_m": (fl[:: max(1, len(t) // 400)] * ctx["width"]).tolist(),
        "wall_time": wall,
    }
    hit.parent.mkdir(parents=True, exist_ok=True)
    hit.write_text(json.dumps(out))
    return out
