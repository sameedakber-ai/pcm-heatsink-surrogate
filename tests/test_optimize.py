import numpy as np
import pytest

from phs.optimize import expected_improvement, grid_points, grid_then_polish


def test_finds_known_minimum_of_analytic_function():
    x_star = np.array([0.63, 0.0071])
    bounds = np.array([[0.5, 0.9], [0.004, 0.012]])
    scale = bounds[:, 1] - bounds[:, 0]

    def f(X):
        return 40.0 + np.sum(((X - x_star) / scale) ** 2 * np.array([30.0, 12.0]), axis=1)

    r = grid_then_polish(f, bounds, 21)
    assert r.x == pytest.approx(x_star, rel=1e-3)
    assert r.value == pytest.approx(40.0, abs=1e-6)
    assert r.value <= r.grid_value


def test_minimum_on_the_boundary():
    bounds = np.array([[0.0, 1.0], [0.0, 1.0]])
    r = grid_then_polish(lambda X: X[:, 0] + 2 * X[:, 1], bounds, 11)
    assert r.x == pytest.approx([0.0, 0.0], abs=1e-9)


def test_grid_points_shape():
    assert grid_points(np.array([[0, 1], [0, 1], [0, 1]]), 4).shape == (64, 3)


def test_expected_improvement_properties():
    ei = expected_improvement(np.array([0.0, 1.0, 1.0]), np.array([1.0, 1.0, 1e-9]), best=1.0)
    assert ei[0] > ei[1] > ei[2] >= 0.0
