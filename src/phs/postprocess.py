"""Parsing of OpenFOAM function-object output, periodic steady-state detection,
final-cycle metrics and the cycle energy balance.

All functions here are pure: they take text or arrays and return arrays or
small records. Parsers are adapted from the author's ``pcm-bayescal`` project.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _numeric_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        rows.append(s.split())
    return rows


def parse_field_value(text: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Parse a ``volFieldValue.dat`` or ``surfaceFieldValue.dat`` file.

    Returns:
        times: (n,) s.
        columns: mapping from column header (e.g. ``volAverage(T)``) to (n,) values.
    """
    header: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("# Time"):
            header = line.lstrip("#").split()
    if header is None:
        raise ValueError("field-value file has no '# Time' header")
    rows = _numeric_rows(text)
    data = np.array([[float(v) for v in r] for r in rows], dtype=float).reshape(-1, len(header))
    times = data[:, 0]
    cols = {name: data[:, i] for i, name in enumerate(header) if i > 0}
    return dedupe_restarts(times, cols)


def parse_wall_heat_flux(text: str, patch: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``wallHeatFlux.dat`` for one patch.

    Returns:
        times: (n,) s.
        Q: (n,) heat flow into the region through ``patch`` in W, for the case depth.
    """
    header: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("# Time"):
            header = re.split(r"\t+|\s{2,}", line.lstrip("#").strip())
    if header is None:
        raise ValueError("wallHeatFlux file has no '# Time' header")
    q_col = next(i for i, h in enumerate(header) if h.startswith("Q"))
    times, qs = [], []
    for r in _numeric_rows(text):
        if r[1] != patch:
            continue
        times.append(float(r[0]))
        qs.append(float(r[q_col]))
    if not times:
        raise ValueError(f"no rows for patch {patch!r} in wallHeatFlux file")
    t, cols = dedupe_restarts(np.array(times), {"Q": np.array(qs)})
    return t, cols["Q"]


def dedupe_restarts(
    times: np.ndarray, cols: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Keep the last occurrence of any repeated time and sort by time."""
    order = np.argsort(times, kind="stable")
    t_sorted = times[order]
    keep = np.ones(len(t_sorted), dtype=bool)
    keep[:-1] = t_sorted[1:] != t_sorted[:-1]
    idx = order[keep]
    return times[idx], {k: v[idx] for k, v in cols.items()}


def merge_segments(
    segments: Sequence[tuple[np.ndarray, dict[str, np.ndarray]]],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Concatenate series written by successive restarts and drop repeated times.

    A restart from time t0 writes a new output directory whose first row repeats
    t0; the later segment wins.
    """
    if not segments:
        raise ValueError("no segments to merge")
    keys = segments[0][1].keys()
    t = np.concatenate([s[0] for s in segments])
    cols = {k: np.concatenate([s[1][k] for s in segments]) for k in keys}
    return dedupe_restarts(t, cols)


def parse_scalar_field(text: str) -> np.ndarray:
    """Parse the internalField of an ASCII OpenFOAM volScalarField; returns (n_cells,).

    Handles both ``uniform`` and ``nonuniform List<scalar>`` forms (the uniform
    form returns a length-1 array).
    """
    m = re.search(r"internalField\s+uniform\s+([^;]+);", text)
    if m:
        return np.array([float(m.group(1))])
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", text)
    if not m:
        raise ValueError("could not find internalField")
    n = int(m.group(1))
    body = text[m.end() :]
    vals = np.array(body[: body.index(")")].split(), dtype=float)
    if len(vals) != n:
        raise ValueError(f"expected {n} values, found {len(vals)}")
    return vals


def parse_vector_field(text: str) -> np.ndarray:
    """Parse the internalField of an ASCII volVectorField; returns (n_cells, 3)."""
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", text)
    if not m:
        raise ValueError("could not find a nonuniform vector internalField")
    n = int(m.group(1))
    body = text[m.end() :]
    vecs = re.findall(r"\(([^()]+)\)", body[: body.index("\n)")])
    arr = np.array([v.split() for v in vecs[:n]], dtype=float)
    if arr.shape != (n, 3):
        raise ValueError(f"expected ({n}, 3) values, found {arr.shape}")
    return arr


# ---------------------------------------------------------------- cycles


def cycle_extrema(
    t: np.ndarray, y: np.ndarray, period: float, n_cycles: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cycle maximum and minimum of a sampled signal.

    Cycle k (k = 0..n_cycles-1) holds the samples with k P <= t <= (k + 1) P.

    Args:
        t: (n,) times in s. y: (n,) values.
        period: cycle length P in s. n_cycles: number of complete cycles.
    Returns:
        (n_cycles,) maxima and (n_cycles,) minima.
    """
    tol = 1e-9 * period
    mx, mn = np.empty(n_cycles), np.empty(n_cycles)
    for k in range(n_cycles):
        sel = (t >= k * period - tol) & (t <= (k + 1) * period + tol)
        if sel.sum() < 2:
            raise ValueError(f"cycle {k} has fewer than two samples")
        mx[k], mn[k] = y[sel].max(), y[sel].min()
    return mx, mn


def periodic_converged(peaks: np.ndarray, tolerance: float, min_cycles: int) -> bool:
    """True if the last two cycle peaks differ by less than ``tolerance``.

    Args:
        peaks: (n_cycles,) per-cycle peak values.
        tolerance: allowed cycle-to-cycle change (same unit as peaks).
        min_cycles: at least this many cycles are required.
    """
    if len(peaks) < max(2, min_cycles):
        return False
    return bool(abs(peaks[-1] - peaks[-2]) < tolerance)


@dataclass(frozen=True)
class CycleMetrics:
    """Final-cycle outputs.

    Attributes:
        T_peak: maximum of the base-average temperature (unit of the input).
        T_swing: maximum minus minimum of the base-average temperature.
        fl_amp: maximum minus minimum of the PCM-average liquid fraction.
        phase: (n_phase,) phase grid from 0 to 1.
        T_base: (n_phase,) base-average temperature on the phase grid.
        fl: (n_phase,) liquid fraction on the phase grid.
    """

    T_peak: float
    T_swing: float
    fl_amp: float
    phase: np.ndarray
    T_base: np.ndarray
    fl: np.ndarray


def final_cycle_metrics(
    t_T: np.ndarray,
    T_base: np.ndarray,
    t_fl: np.ndarray,
    fl: np.ndarray,
    period: float,
    n_cycles: int,
    n_phase: int,
) -> CycleMetrics:
    """Metrics of cycle ``n_cycles - 1`` (the last complete one).

    Extrema use every native sample of the cycle; the stored series are
    interpolated onto a uniform phase grid for figures.
    """
    t0 = (n_cycles - 1) * period
    tol = 1e-9 * period
    selT = (t_T >= t0 - tol) & (t_T <= t0 + period + tol)
    self_ = (t_fl >= t0 - tol) & (t_fl <= t0 + period + tol)
    if selT.sum() < 2 or self_.sum() < 2:
        raise ValueError("final cycle has too few samples")
    phase = np.linspace(0.0, 1.0, n_phase)
    tg = t0 + phase * period
    return CycleMetrics(
        T_peak=float(T_base[selT].max()),
        T_swing=float(T_base[selT].max() - T_base[selT].min()),
        fl_amp=float(fl[self_].max() - fl[self_].min()),
        phase=phase,
        T_base=np.interp(tg, t_T, T_base),
        fl=np.interp(tg, t_fl, fl),
    )


def integrate_heat(t: np.ndarray, Q: np.ndarray, t0: float, t1: float) -> float:
    """Heat in J that flowed over (t0, t1].

    The heat flow Q_n (W) reported at the end of each implicit Euler step is the
    flow that step used, so the integral is sum Q_n (t_n - t_{n-1}) over steps
    with t0 < t_n <= t1. Requires a sample at t0 (cycle ends are write times).
    """
    tol = 1e-9 * max(abs(t1), 1.0)
    i0 = np.flatnonzero(np.abs(t - t0) <= tol)
    if i0.size == 0:
        raise ValueError(f"no sample at the cycle start {t0}")
    sel = (t > t0 + tol) & (t <= t1 + tol)
    idx = np.flatnonzero(sel)
    if idx.size == 0:
        raise ValueError("no samples in the integration window")
    dt = t[idx] - t[idx - 1]
    return float(np.sum(Q[idx] * dt))


@dataclass(frozen=True)
class CycleEnergy:
    """Energy balance over one cycle, J per case depth.

    Attributes:
        q_in: heat that entered through the heated base.
        q_out: heat that left through the lid top.
        de_stored: change in stored energy (sensible plus latent) over the cycle.
        rel_in_out: (q_in - q_out) / q_in, the periodic criterion of E0.
        rel_closure: (q_in - q_out - de_stored) / q_in, conservation check.
    """

    q_in: float
    q_out: float
    de_stored: float
    rel_in_out: float
    rel_closure: float


def cycle_energy(q_in: float, q_out: float, de_stored: float) -> CycleEnergy:
    """Combine integrated heat flows and the stored-energy change into a record."""
    if q_in <= 0:
        raise ValueError("heat input must be positive")
    return CycleEnergy(
        q_in=q_in,
        q_out=q_out,
        de_stored=de_stored,
        rel_in_out=(q_in - q_out) / q_in,
        rel_closure=(q_in - q_out - de_stored) / q_in,
    )


def stored_energy_change(T0: float, T1: float, volume: float, density: float, cp: float) -> float:
    """Sensible energy change rho V cp (T1 - T0) in J."""
    return density * volume * cp * (T1 - T0)
