"""Pool-based sequential design: strategies, bookkeeping and learning curves.

A strategy picks the next point from the not-yet-used training pool; the cached
simulator output at that point is then revealed. Every strategy starts from the
same random initial points for a given seed. The test set enters only through
its inputs, in the integrated-variance criterion (d), and through the RMSE that
is recorded after each step; it is never used to select points or to fit.

Strategies:
    random:      uniform choice among unused pool points.
    maximin:     greedy maximin distance (unit-box coordinates) to the used points.
    uncertainty: largest latent GP predictive variance of the first output (T_peak).
    imse:        largest reduction of the summed latent posterior variance of the
                 first-output GP over the test inputs (integrated mean squared error).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from phs.config import GPConfig
from phs.surrogates.gp import GP, to_unit

STRATEGIES = ("random", "maximin", "uncertainty", "imse")


def initial_indices(n_pool: int, n_init: int, seed: int) -> np.ndarray:
    """The ``n_init`` random initial pool indices for one seed (sorted)."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_pool, size=n_init, replace=False))


def pick_random(unused: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(unused))


def pick_maximin(U_pool: np.ndarray, used: np.ndarray, unused: np.ndarray) -> int:
    """Unused index whose minimum distance to the used points is largest (ties: lowest index)."""
    d = np.linalg.norm(U_pool[unused, None, :] - U_pool[None, used, :], axis=2).min(axis=1)
    return int(unused[np.argmax(d)])


def pick_uncertainty(gp: GP, X_pool: np.ndarray, unused: np.ndarray) -> int:
    """Unused index with the largest latent predictive variance."""
    _, sd = gp.predict(X_pool[unused], include_noise=False)
    return int(unused[np.argmax(sd)])


def imse_reduction(gp: GP, X_cand: np.ndarray, X_ref: np.ndarray) -> np.ndarray:
    """Reduction of sum_t var(t) over reference inputs if each candidate were added.

    For a candidate c with latent posterior covariance k(t, c) and noise s^2,
    adding c reduces var(t) by k(t, c)^2 / (k(c, c) + s^2). Returns (n_cand,),
    in standardised output units.
    """
    assert gp.state is not None
    C = gp.latent_cov(X_ref, X_cand)  # (n_ref, n_cand)
    v = (gp.predict(X_cand, include_noise=False)[1] / gp.state.y_std) ** 2
    return (C**2).sum(axis=0) / (np.maximum(v, 0.0) + gp.state.noise)


def pick_imse(gp: GP, X_pool: np.ndarray, unused: np.ndarray, X_ref: np.ndarray) -> int:
    red = imse_reduction(gp, X_pool[unused], X_ref)
    return int(unused[np.argmax(red)])


def rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(truth)) ** 2)))


@dataclass
class Curve:
    """Learning curve of one strategy and seed.

    Attributes:
        n: (k,) training-set sizes.
        rmse: (k, n_outputs) test RMSE per output after fitting on n points.
        order: (n_max,) pool indices in the order they were added.
    """

    n: np.ndarray
    rmse: np.ndarray
    order: np.ndarray


def run_curve(
    strategy: str,
    X_pool: np.ndarray,
    Y_pool: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    bounds: np.ndarray,
    gp_cfg: GPConfig,
    n_init: int,
    n_max: int,
    refit_every: int,
    seed: int,
    fit_seed: int | None = None,
    on_step: Callable[[int], None] | None = None,
) -> Curve:
    """Grow the training set one point at a time and record the test RMSE.

    Args:
        strategy: one of STRATEGIES.
        X_pool: (n_pool, d) inputs; Y_pool: (n_pool, n_out) outputs.
        X_test: (n_test, d) inputs; Y_test: (n_test, n_out) outputs (RMSE only).
        bounds: (d, 2) input box.
        n_init: random initial points; n_max: final training size (<= n_pool).
        refit_every: hyperparameters are re-optimised when (n - n_init) is a
            multiple of this; otherwise the previous hyperparameters are reused.
        seed: selects the initial points and drives the random strategy.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    n_pool, n_out = Y_pool.shape
    n_max = min(n_max, n_pool)
    rng = np.random.default_rng(seed + 7919)  # random-strategy stream, separate from the init
    used = list(initial_indices(n_pool, n_init, seed))
    U_pool = to_unit(X_pool, bounds)
    gps = [GP(gp_cfg, bounds) for _ in range(n_out)]
    kernels: list = [None] * n_out
    sizes, errors = [], []
    while True:
        n = len(used)
        idx = np.array(used)
        optimise = (n - n_init) % refit_every == 0
        for j in range(n_out):
            gps[j].fit(
                X_pool[idx],
                Y_pool[idx, j],
                kernel=None if optimise or kernels[j] is None else kernels[j],
                seed=fit_seed,
            )
            kernels[j] = gps[j].kernel
        sizes.append(n)
        errors.append([rmse(gps[j].predict(X_test)[0], Y_test[:, j]) for j in range(n_out)])
        if on_step is not None:
            on_step(n)
        if n >= n_max:
            break
        unused = np.setdiff1d(np.arange(n_pool), idx)
        if strategy == "random":
            nxt = pick_random(unused, rng)
        elif strategy == "maximin":
            nxt = pick_maximin(U_pool, idx, unused)
        elif strategy == "uncertainty":
            nxt = pick_uncertainty(gps[0], X_pool, unused)
        else:
            nxt = pick_imse(gps[0], X_pool, unused, X_test)
        assert nxt not in used
        used.append(nxt)
    return Curve(n=np.array(sizes), rmse=np.array(errors), order=np.array(used))


def maximin_design(U: np.ndarray, n: int, first: int) -> np.ndarray:
    """Greedy maximin subset of ``n`` rows of the unit-box array U (m, d), starting at ``first``."""
    used = [first]
    while len(used) < n:
        unused = np.setdiff1d(np.arange(len(U)), used)
        used.append(pick_maximin(U, np.array(used), unused))
    return np.array(used)


def n_to_target(sizes: np.ndarray, errors: np.ndarray, target: float) -> float:
    """First training size at which the error is at or below ``target`` (inf if never)."""
    hit = np.flatnonzero(np.asarray(errors) <= target)
    return float(sizes[hit[0]]) if hit.size else float("inf")
