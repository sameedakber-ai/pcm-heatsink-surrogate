"""Shared paths, backend factory, design generation and JSON output for the experiments."""

from __future__ import annotations

import json
import logging
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import qmc

from phs.cache import ResultCache
from phs.config import Config
from phs.simulators.analytic import AnalyticSimulator
from phs.simulators.base import SimResult
from phs.simulators.openfoam import CaseVariant, HeatSinkSimulator
from phs.surrogates.gp import from_unit

log = logging.getLogger(__name__)

BACKENDS = ("openfoam", "analytic")


@dataclass(frozen=True)
class Paths:
    """Repository layout. ``backend`` separates analytic test output from CFD output."""

    repo: Path
    backend: str = "openfoam"

    @property
    def processed(self) -> Path:
        return self.repo / "data" / "processed"

    @property
    def cache(self) -> Path:
        return self.processed / "cache" / self.backend

    @property
    def stefan_cache(self) -> Path:
        return self.processed / "cache" / "stefan"

    @property
    def snapshots(self) -> Path:
        return self.processed / "snapshots"

    @property
    def runs(self) -> Path:
        return self.repo / "runs"

    @property
    def results(self) -> Path:
        return self.repo / "results"

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    def result(self, exp: str, name: str) -> Path:
        """Per-experiment result file; analytic-backend files get a suffix."""
        stem, ext = name.rsplit(".", 1)
        suffix = "" if self.backend == "openfoam" else f"_{self.backend}"
        return self.results / exp / f"{stem}{suffix}.{ext}"

    def table(self, name: str) -> Path:
        stem, ext = name.rsplit(".", 1)
        suffix = "" if self.backend == "openfoam" else f"_{self.backend}"
        return self.processed / f"{stem}{suffix}.{ext}"


def make_sim(cfg: Config, paths: Paths, variant: CaseVariant | None = None) -> Any:
    """Simulator for the configured backend (the analytic one ignores the variant)."""
    if paths.backend == "openfoam":
        return HeatSinkSimulator(
            cfg,
            paths.repo,
            paths.runs / "heatsink",
            ResultCache(paths.cache),
            variant,
            snapshot_dir=paths.snapshots,
        )
    if paths.backend == "analytic":
        return AnalyticSimulator(cfg, ResultCache(paths.cache))
    raise ValueError(f"unknown backend {paths.backend!r}")


def sobol_design(n: int, seed: int, bounds: np.ndarray) -> np.ndarray:
    """First ``n`` points of a scrambled Sobol sequence over the box; shape (n, d)."""
    s = qmc.Sobol(d=len(bounds), scramble=True, seed=seed)
    m = math.ceil(math.log2(n))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # n not a power of two
        U = s.random_base2(m)[:n]
    return from_unit(U, np.asarray(bounds))


def results_frame(results: list[SimResult | None], X: np.ndarray, split: str) -> pd.DataFrame:
    """One row per design point with inputs, outputs and run diagnostics."""
    rows = []
    for i, (x, r) in enumerate(zip(X, results, strict=True)):
        row: dict[str, Any] = {
            "split": split,
            "index": i,
            "phi": x[0],
            "pitch": x[1],
            "q": x[2],
            "D": x[3],
        }
        if r is None:
            row.update(ok=False, converged=False)
        else:
            e = r.extra
            row.update(
                ok=True,
                converged=r.converged,
                T_peak=r.T_peak,
                T_swing=r.T_swing,
                fl_amp=r.fl_amp,
                n_cycles=r.n_cycles,
                wall_time=r.wall_time,
                energy_rel_in_out=e.get("energy_rel_in_out", math.nan),
                fl_min=e.get("fl_min", math.nan),
                fl_max=e.get("fl_max", math.nan),
                key=r.key,
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def _clean(obj: Any) -> Any:
    """Replace non-finite floats by None so that the JSON is standard."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    return obj


def write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2, default=_default) + "\n")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_pool(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training-pool and test tables of the converged runs written by E1."""
    df = pd.read_csv(paths.table("pool.csv"))
    ok = df["ok"] & df["converged"]
    return df[(df["split"] == "train") & ok].copy(), df[(df["split"] == "test") & ok].copy()


X_COLS = ["phi", "pitch", "q", "D"]
