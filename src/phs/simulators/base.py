"""Simulator protocol and the result record shared by all backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

OUTPUTS = ("T_peak", "T_swing", "fl_amp")


@dataclass
class SimResult:
    """Parsed outputs of one periodic-heating simulation.

    Attributes:
        x: design and load (phi, pitch m, q W/m^2, D).
        T_peak: maximum base-average temperature over the final cycle, degC.
        T_swing: peak minus minimum base-average temperature over the final cycle, K.
        fl_amp: max minus min of the PCM-average liquid fraction over the final cycle (-).
        converged: True if the periodic steady-state criterion was met.
        n_cycles: number of cycles simulated.
        cycle_peaks: (n_cycles,) base-average peak temperature of each cycle, degC.
        phase: (n_phase,) phase t/P within the final cycle, 0 to 1.
        T_base: (n_phase,) base-average temperature over the final cycle, degC.
        fl: (n_phase,) PCM-average liquid fraction over the final cycle (-).
        wall_time: simulator wall-clock time in s.
        backend: name of the backend that produced the result.
        key: cache key (empty if uncached).
        extra: backend-specific scalars (energy balance, cell counts, ...).
    """

    x: tuple[float, ...]
    T_peak: float
    T_swing: float
    fl_amp: float
    converged: bool
    n_cycles: int
    cycle_peaks: np.ndarray
    phase: np.ndarray
    T_base: np.ndarray
    fl: np.ndarray
    wall_time: float
    backend: str
    key: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def output(self, name: str) -> float:
        if name not in OUTPUTS:
            raise KeyError(f"unknown output {name!r}")
        return float(getattr(self, name))

    def to_json(self) -> dict[str, Any]:
        return {
            "x": list(self.x),
            "T_peak": self.T_peak,
            "T_swing": self.T_swing,
            "fl_amp": self.fl_amp,
            "converged": self.converged,
            "n_cycles": self.n_cycles,
            "cycle_peaks": np.asarray(self.cycle_peaks).tolist(),
            "phase": np.asarray(self.phase).tolist(),
            "T_base": np.asarray(self.T_base).tolist(),
            "fl": np.asarray(self.fl).tolist(),
            "wall_time": self.wall_time,
            "backend": self.backend,
            "key": self.key,
            "extra": self.extra,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> SimResult:
        return cls(
            x=tuple(float(v) for v in d["x"]),
            T_peak=float(d["T_peak"]),
            T_swing=float(d["T_swing"]),
            fl_amp=float(d["fl_amp"]),
            converged=bool(d["converged"]),
            n_cycles=int(d["n_cycles"]),
            cycle_peaks=np.asarray(d["cycle_peaks"], dtype=float),
            phase=np.asarray(d["phase"], dtype=float),
            T_base=np.asarray(d["T_base"], dtype=float),
            fl=np.asarray(d["fl"], dtype=float),
            wall_time=float(d["wall_time"]),
            backend=d["backend"],
            key=d.get("key", ""),
            extra=dict(d.get("extra", {})),
        )


class Simulator(Protocol):
    """A backend that maps a design-and-load vector x to a :class:`SimResult`."""

    name: str

    def run(self, x: np.ndarray | tuple[float, ...]) -> SimResult: ...

    def cache_key(self, x: np.ndarray | tuple[float, ...]) -> str: ...
