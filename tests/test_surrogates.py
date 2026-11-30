import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor

from phs.simulators.analytic import analytic_outputs
from phs.surrogates.ensemble import DeepEnsemble
from phs.surrogates.gp import GP, from_unit, scale_inputs


def _data(cfg, n, seed):
    rng = np.random.default_rng(seed)
    X = from_unit(rng.random((n, 4)), cfg.bounds)
    return X, analytic_outputs(X)[0]


def test_scale_inputs_standardises_box(cfg):
    Z = scale_inputs(cfg.bounds.T, cfg.bounds)
    assert Z[0] == pytest.approx(np.full(4, -np.sqrt(3.0)))
    assert Z[1] == pytest.approx(np.full(4, np.sqrt(3.0)))


def test_gp_recovers_analytic_function(cfg):
    X, y = _data(cfg, 60, 0)
    Xt, yt = _data(cfg, 200, 1)
    gp = GP(cfg.gp, cfg.bounds).fit(X, y)
    mu, sd = gp.predict(Xt)
    rel = np.sqrt(np.mean((mu - yt) ** 2)) / (yt.max() - yt.min())
    assert rel < 0.02
    cover = np.mean(np.abs(mu - yt) <= 1.645 * sd)
    assert cover > 0.6


def test_gp_direct_prediction_matches_sklearn(cfg):
    X, y = _data(cfg, 30, 2)
    Xt, _ = _data(cfg, 20, 3)
    gp = GP(cfg.gp, cfg.bounds).fit(X, y)
    s = gp.state
    ref = GaussianProcessRegressor(kernel=s.kernel, optimizer=None).fit(
        s.Z, (y - s.y_mean) / s.y_std
    )
    m_ref, sd_ref = ref.predict(scale_inputs(Xt, cfg.bounds), return_std=True)
    mu, sd = gp.predict(Xt, include_noise=True)
    assert mu == pytest.approx(s.y_mean + s.y_std * m_ref, rel=1e-8, abs=1e-8)
    assert sd == pytest.approx(s.y_std * sd_ref, rel=1e-5, abs=1e-8)


def test_gp_refit_with_fixed_kernel_keeps_hyperparameters(cfg):
    X, y = _data(cfg, 30, 4)
    gp = GP(cfg.gp, cfg.bounds).fit(X[:20], y[:20])
    k = gp.kernel
    gp.fit(X, y, kernel=k)
    assert gp.kernel.get_params()["k1__k2__length_scale"] == pytest.approx(
        k.get_params()["k1__k2__length_scale"]
    )


def test_ensemble_recovers_analytic_function(cfg):
    X, y = _data(cfg, 120, 5)
    Xt, yt = _data(cfg, 200, 6)
    ens = DeepEnsemble(cfg.ensemble, cfg.bounds).fit(X, y, seed=0)
    mu, sd = ens.predict(Xt)
    rel = np.sqrt(np.mean((mu - yt) ** 2)) / (yt.max() - yt.min())
    assert rel < 0.08
    assert np.all(sd > 0)


def test_ensemble_is_deterministic_given_seed(cfg):
    import dataclasses

    c = dataclasses.replace(cfg.ensemble, n_members=2, max_epochs=50)
    X, y = _data(cfg, 20, 7)
    a = DeepEnsemble(c, cfg.bounds).fit(X, y, seed=3).predict(X[:5])[0]
    b = DeepEnsemble(c, cfg.bounds).fit(X, y, seed=3).predict(X[:5])[0]
    assert a == pytest.approx(b)
