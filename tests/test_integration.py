"""End-to-end run of E1 to E5, the stretch BO and the report on the analytic backend."""

import numpy as np

from phs import report
from phs.experiments import (
    e1_pool,
    e2_data_efficiency,
    e3_gp_vs_ensemble,
    e4_design,
    e5_sensitivity,
)
from phs.experiments.common import Paths, read_json


def test_pipeline_end_to_end(fast_cfg, tmp_path):
    cfg = fast_cfg
    paths = Paths(tmp_path, "analytic")
    e1 = e1_pool.run(cfg, paths, 2)
    assert e1["passed"] and e1["n_usable_train"] == cfg.pool.n_train

    e2 = e2_data_efficiency.run(cfg, paths, 2)
    target = read_json(paths.result("e2", "target.json"))
    assert target["target_rmse"] > 0
    assert set(e2["strategies"]) == set(cfg.e2.strategies)
    assert e2["sizes"][0] == cfg.e2.n_init and e2["sizes"][-1] == cfg.e2.n_max
    for s in e2["strategies"].values():
        assert len(s["median"]["T_peak"]) == len(e2["sizes"])
    curves = np.load(paths.result("e2", "curves.npz"))
    for s in cfg.e2.strategies:
        order = curves[f"order_{s}"]
        assert all(len(set(row)) == len(row) for row in order)

    e3 = e3_gp_vs_ensemble.run(cfg, paths, 2)
    assert 0.0 <= e3["gate"]["gp_coverage"] <= 1.0

    e4 = e4_design.run(cfg, paths, 2)
    assert len(e4["cases"]) == len(cfg.e4.duties)
    for c in e4["cases"]:
        b = cfg.bounds
        assert b[0, 0] <= c["x_opt"][0] <= b[0, 1] and b[1, 0] <= c["x_opt"][1] <= b[1, 1]
        assert "cfd_T_peak_opt" in c

    bo = e4_design.run_bo(cfg, paths)
    assert bo["n_runs"] == cfg.stretch.n_init + cfg.stretch.n_iter

    e5 = e5_sensitivity.run(cfg, paths)
    st = np.array(e5["T_peak"]["ST"])
    assert st.shape == (4,) and np.all(st > -0.1)
    # the analytic T_peak depends mostly on q and D
    names = e5["T_peak"]["names"]
    assert st[names.index("q")] > st[names.index("pitch")]

    s = report.run(cfg, paths)
    assert (tmp_path / "results" / "summary_analytic.json").exists()
    assert "fig5_learning_curves.png" in s["figures"]
    assert "fig7_design_maps.png" in s["figures"]
    assert any(g["id"] == "E3" for g in s["gates"])
