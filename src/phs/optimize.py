"""Bound-constrained minimisation of a cheap surrogate: dense grid, then L-BFGS-B polish."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class OptResult:
    """Minimiser and value; ``grid_best`` is the best grid point before polishing."""

    x: np.ndarray
    value: float
    grid_best: np.ndarray
    grid_value: float


def grid_points(bounds: np.ndarray, n: int) -> np.ndarray:
    """Full tensor grid with ``n`` points per dimension; shape (n^d, d)."""
    axes = [np.linspace(lo, hi, n) for lo, hi in np.asarray(bounds, dtype=float)]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([m.ravel() for m in mesh])


def grid_then_polish(
    f: Callable[[np.ndarray], np.ndarray], bounds: np.ndarray, n: int
) -> OptResult:
    """Minimise a vectorised function f((m, d)) -> (m,) over a box.

    The best point of an n^d grid starts an L-BFGS-B run (finite-difference
    gradients) in box-normalised coordinates. The polished point is kept only
    if it improves on the grid value.
    """
    b = np.asarray(bounds, dtype=float)
    G = grid_points(b, n)
    vals = f(G)
    i = int(np.argmin(vals))
    x0, v0 = G[i], float(vals[i])
    span = b[:, 1] - b[:, 0]

    def g(u: np.ndarray) -> float:
        return float(f((b[:, 0] + u * span)[None, :])[0])

    res = minimize(g, (x0 - b[:, 0]) / span, method="L-BFGS-B", bounds=[(0.0, 1.0)] * len(b))
    x1 = b[:, 0] + np.clip(res.x, 0.0, 1.0) * span
    v1 = float(f(x1[None, :])[0])
    if v1 <= v0:
        return OptResult(x=x1, value=v1, grid_best=x0, grid_value=v0)
    return OptResult(x=x0, value=v0, grid_best=x0, grid_value=v0)


def expected_improvement(mean: np.ndarray, sd: np.ndarray, best: float) -> np.ndarray:
    """Expected improvement below ``best`` for a minimisation problem."""
    from scipy.stats import norm

    sd = np.maximum(np.asarray(sd, dtype=float), 1e-12)
    z = (best - mean) / sd
    return (best - mean) * norm.cdf(z) + sd * norm.pdf(z)
