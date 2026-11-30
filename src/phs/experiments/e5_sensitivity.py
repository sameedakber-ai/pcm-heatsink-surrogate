"""E5: Sobol sensitivity indices of T_peak and T_swing on the final GP mean."""

from __future__ import annotations

from typing import Any

from phs.config import Config
from phs.experiments.common import Paths, write_json
from phs.experiments.e4_design import final_gps
from phs.sensitivity import sobol_indices


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    gps, n_train = final_gps(cfg, paths)
    out: dict[str, Any] = {"n_train": n_train, "n_base": cfg.e5.n_base}
    for o in ("T_peak", "T_swing"):
        gp = gps[o]
        out[o] = sobol_indices(
            lambda X, gp=gp: gp.predict(X, include_noise=False)[0],
            cfg.param_names,
            cfg.bounds,
            cfg.e5.n_base,
            cfg.e5.n_bootstrap,
            cfg.e5.seed,
        )
    write_json(paths.result("e5", "e5.json"), out)
    return out
