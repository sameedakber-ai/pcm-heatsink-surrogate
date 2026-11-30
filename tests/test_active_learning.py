import dataclasses

import numpy as np
import pytest

from phs.active_learning import (
    STRATEGIES,
    imse_reduction,
    initial_indices,
    maximin_design,
    n_to_target,
    run_curve,
)
from phs.simulators.analytic import analytic_outputs
from phs.surrogates.gp import GP, from_unit, to_unit


@pytest.fixture(scope="module")
def pool(cfg):
    rng = np.random.default_rng(0)
    X = from_unit(rng.random((30, 4)), cfg.bounds)
    Xt = from_unit(rng.random((15, 4)), cfg.bounds)
    Y = np.column_stack(analytic_outputs(X)[:2])
    Yt = np.column_stack(analytic_outputs(Xt)[:2])
    return X, Y, Xt, Yt


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategy_never_repeats_and_is_deterministic(cfg, pool, strategy):
    X, Y, Xt, Yt = pool
    gp_cfg = dataclasses.replace(cfg.gp, n_restarts=0)
    kw = dict(n_init=5, n_max=14, refit_every=4, seed=3)
    a = run_curve(strategy, X, Y, Xt, Yt, cfg.bounds, gp_cfg, **kw)
    b = run_curve(strategy, X, Y, Xt, Yt, cfg.bounds, gp_cfg, **kw)
    assert len(set(a.order.tolist())) == len(a.order) == 14
    assert a.order.tolist() == b.order.tolist()
    assert a.rmse == pytest.approx(b.rmse)
    assert a.n.tolist() == list(range(5, 15))
    assert a.order[:5].tolist() == initial_indices(30, 5, 3).tolist()


def test_strategies_share_initial_points(cfg, pool):
    X, Y, Xt, Yt = pool
    gp_cfg = dataclasses.replace(cfg.gp, n_restarts=0)
    firsts = {
        s: run_curve(s, X, Y, Xt, Yt, cfg.bounds, gp_cfg, 5, 6, 4, seed=9).order[:5].tolist()
        for s in STRATEGIES
    }
    assert len({tuple(v) for v in firsts.values()}) == 1


def test_curve_can_exhaust_pool(cfg, pool):
    X, Y, Xt, Yt = pool
    gp_cfg = dataclasses.replace(cfg.gp, n_restarts=0)
    c = run_curve("maximin", X[:10], Y[:10], Xt, Yt, cfg.bounds, gp_cfg, 4, 50, 4, seed=1)
    assert sorted(c.order.tolist()) == list(range(10))


def test_imse_prefers_points_near_reference_inputs(cfg):
    rng = np.random.default_rng(1)
    X = from_unit(rng.random((12, 4)), cfg.bounds)
    y = analytic_outputs(X)[0]
    gp = GP(dataclasses.replace(cfg.gp, n_restarts=0), cfg.bounds).fit(X, y)
    ref = from_unit(np.full((5, 4), 0.95) + 0.01 * rng.random((5, 4)), cfg.bounds)
    cand = np.vstack(
        [from_unit(np.full((1, 4), 0.95), cfg.bounds), from_unit(np.full((1, 4), 0.05), cfg.bounds)]
    )
    red = imse_reduction(gp, cand, ref)
    assert red[0] > red[1]


def test_maximin_design_spreads_points():
    U = np.random.default_rng(0).random((200, 2))
    idx = maximin_design(U, 4, first=0)
    assert len(set(idx.tolist())) == 4
    d = np.linalg.norm(U[idx][:, None] - U[idx][None], axis=2)
    assert d[np.triu_indices(4, 1)].min() > 0.3


def test_n_to_target():
    assert n_to_target(np.array([8, 9, 10]), np.array([3.0, 1.0, 0.5]), 1.0) == 9
    assert n_to_target(np.array([8, 9]), np.array([3.0, 2.0]), 1.0) == float("inf")


def test_to_unit_round_trip(cfg):
    U = np.random.default_rng(0).random((5, 4))
    assert to_unit(from_unit(U, cfg.bounds), cfg.bounds) == pytest.approx(U)
