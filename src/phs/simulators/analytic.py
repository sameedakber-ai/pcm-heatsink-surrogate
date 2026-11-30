"""Analytic test backend: a smooth closed-form stand-in for the CFD model.

For tests and pipeline development only; never used for reported results. The
functions have plausible trends (temperatures rise with q and D, the swing
falls with the PCM fraction) but no physical derivation.
"""

from __future__ import annotations

import numpy as np

from phs.cache import ResultCache, canonical_x, hash_payload
from phs.config import Config
from phs.simulators.base import SimResult

ANALYTIC_VERSION = 1


def analytic_outputs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """T_peak (degC), T_swing (K) and fl_amp (-) for (n, 4) inputs (phi, pitch m, q W/m^2, D)."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    phi, pitch, q, D = x[:, 0], x[:, 1] * 1e3, x[:, 2] * 1e-3, x[:, 3]
    mean_rise = 2.5 * q * D * (1.0 + 0.4 * (phi - 0.7))
    swing = q * (1.0 - D) * (1.2 - phi) * (0.5 + 0.05 * pitch) * 2.0
    T_peak = 25.0 + mean_rise + 0.5 * swing + 0.6 * np.sin(3.0 * phi) * (pitch / 8.0)
    fl_amp = np.clip(0.05 + 0.02 * q * D * (1.0 - phi), 0.0, 1.0)
    return T_peak, swing, fl_amp


class AnalyticSimulator:
    """Closed-form backend with the same interface as the OpenFOAM backend."""

    name = "analytic"

    def __init__(self, cfg: Config, cache: ResultCache | None = None) -> None:
        self.cfg = cfg
        self.cache = cache

    def cache_key(self, x: np.ndarray | tuple[float, ...]) -> str:
        return hash_payload(
            {"backend": self.name, "version": ANALYTIC_VERSION, "x": canonical_x(x)}
        )

    def run(self, x: np.ndarray | tuple[float, ...], snapshots: bool = False) -> SimResult:
        key = self.cache_key(x)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        Tp, Ts, fa = (float(v[0]) for v in analytic_outputs(np.asarray(x)))
        D = float(x[3])
        phase = np.linspace(0.0, 1.0, self.cfg.periodic.n_phase)
        on = phase <= D
        rise = (1.0 - np.exp(-phase / max(D, 1e-9) * 3.0)) / (1.0 - np.exp(-3.0))
        fall = np.exp(-(phase - D) / max(1.0 - D, 1e-9) * 3.0)
        shape = np.where(on, rise, fall)
        shape = (shape - shape.min()) / (shape.max() - shape.min())
        T_base = Tp - Ts + Ts * shape
        fl = 0.5 + fa * (shape - 0.5)
        res = SimResult(
            x=tuple(float(v) for v in x),
            T_peak=Tp,
            T_swing=Ts,
            fl_amp=fa,
            converged=True,
            n_cycles=self.cfg.periodic.min_cycles,
            cycle_peaks=np.array([Tp - 1.0, Tp]),
            phase=phase,
            T_base=T_base,
            fl=fl,
            wall_time=0.0,
            backend=self.name,
            key=key,
            extra={
                "energy_rel_in_out": 0.0,
                "fl_min": float(fl.min()),
                "fl_max": float(fl.max()),
                "n_cells_solid": 0,
                "n_cells_fluid": 0,
            },
        )
        if self.cache is not None:
            self.cache.put(res)
        return res
