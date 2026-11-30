import numpy as np
import pytest

from phs.postprocess import (
    cycle_energy,
    cycle_extrema,
    final_cycle_metrics,
    integrate_heat,
    merge_segments,
    parse_field_value,
    parse_scalar_field,
    parse_vector_field,
    parse_wall_heat_flux,
    periodic_converged,
)

from .conftest import FIXTURES

P = 600.0


def _signal(n_cycles: int, tau: float, dt: float = 0.5):
    """Periodic square-wave response approaching its periodic state as exp(-t / tau)."""
    t = np.arange(0.0, n_cycles * P + dt / 2, dt)
    periodic = 60.0 + 10.0 * np.sin(2 * np.pi * t / P)
    return t, periodic - 30.0 * np.exp(-t / tau)


def test_cycle_extrema_and_convergence_on_synthetic_signal():
    t, y = _signal(8, tau=300.0)
    mx, mn = cycle_extrema(t, y, P, 8)
    assert mx.shape == (8,)
    assert np.all(np.diff(mx) > 0)  # approaching from below
    assert mx[-1] == pytest.approx(70.0, abs=0.01)
    assert mn[-1] == pytest.approx(50.0, abs=0.05)
    # change between cycles k-1 and k is ~ 30 exp(-kP/tau) (1 - exp(P/tau))
    assert not periodic_converged(mx[:3], 0.05, 2)
    assert periodic_converged(mx, 0.05, 2)


def test_convergence_needs_min_cycles():
    peaks = np.array([70.0, 70.0])
    assert periodic_converged(peaks, 0.05, 2)
    assert not periodic_converged(peaks, 0.05, 3)
    assert not periodic_converged(peaks[:1], 0.05, 1)


def test_slow_signal_never_converges_within_cap():
    t, y = _signal(15, tau=20000.0)
    mx, _ = cycle_extrema(t, y, P, 15)
    assert not periodic_converged(mx, 0.05, 2)


def test_final_cycle_metrics():
    t, y = _signal(6, tau=100.0)
    fl = 0.5 + 0.2 * np.sin(2 * np.pi * t / P)
    m = final_cycle_metrics(t, y, t, fl, P, 6, 121)
    assert m.T_peak == pytest.approx(70.0, abs=1e-3)
    assert m.T_swing == pytest.approx(20.0, abs=1e-2)
    assert m.fl_amp == pytest.approx(0.4, abs=1e-3)
    assert m.phase[0] == 0.0 and m.phase[-1] == 1.0
    assert m.T_base.shape == (121,)


def test_cycle_energy_balance_on_synthetic_case():
    # a body of capacity C with q_in = q0 for D P and q_out = G (T - Ta), integrated with
    # implicit Euler, reaches a periodic state where heat in equals heat out
    C, G, q0, D, Ta, dt = 500.0, 1.0, 50.0, 0.4, 25.0, 0.5  # time constant C / G = 500 s
    n = int(10 * P / dt)
    t = np.arange(n + 1) * dt
    T = np.empty(n + 1)
    T[0] = Ta
    Qin, Qout = np.zeros(n + 1), np.zeros(n + 1)
    for k in range(1, n + 1):
        Qin[k] = q0 if (t[k] % P) <= D * P and (t[k] % P) > 0 else 0.0
        T[k] = (C * T[k - 1] + dt * (Qin[k] + G * Ta)) / (C + G * dt)
        Qout[k] = -G * (T[k] - Ta)
    t0, t1 = 9 * P, 10 * P
    q_in = integrate_heat(t, Qin, t0, t1)
    q_out = -integrate_heat(t, Qout, t0, t1)
    de = C * (np.interp(t1, t, T) - np.interp(t0, t, T))
    eb = cycle_energy(q_in, q_out, de)
    assert q_in == pytest.approx(q0 * D * P, rel=1e-3)
    assert abs(eb.rel_closure) < 1e-9
    assert abs(eb.rel_in_out) < 0.02


def test_integrate_heat_requires_cycle_start_sample():
    t = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        integrate_heat(t, np.ones(3), 0.5, 2.0)


def test_merge_segments_drops_restart_duplicates():
    a = (np.array([0.0, 1.0, 2.0]), {"v": np.array([0.0, 1.0, 2.0])})
    b = (np.array([2.0, 3.0]), {"v": np.array([2.5, 3.0])})
    t, c = merge_segments([a, b])
    assert t.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert c["v"].tolist() == [0.0, 1.0, 2.5, 3.0]


def test_parsers_on_stored_real_output():
    t, cols = parse_field_value((FIXTURES / "surfaceFieldValue.dat").read_text())
    assert t[0] == 0.0 and np.all(np.diff(t) > 0)
    assert "areaAverage(T)" in cols
    assert cols["areaAverage(T)"][0] == pytest.approx(298.15)
    _, cols2 = parse_field_value((FIXTURES / "volFieldValue.dat").read_text())
    assert {"volAverage(phaseChange:alpha1)", "volAverage(T)"} <= set(cols2)
    assert np.all(
        (cols2["volAverage(phaseChange:alpha1)"] >= 0)
        & (cols2["volAverage(phaseChange:alpha1)"] <= 1)
    )
    th, Qh = parse_wall_heat_flux((FIXTURES / "wallHeatFlux.dat").read_text(), "heater")
    tt, Qt = parse_wall_heat_flux((FIXTURES / "wallHeatFlux.dat").read_text(), "top")
    assert len(th) == len(tt)
    assert Qh.max() > 0 and Qt.min() <= 0
    with pytest.raises(ValueError):
        parse_wall_heat_flux((FIXTURES / "wallHeatFlux.dat").read_text(), "nonexistent")


def test_field_parsers():
    s = "internalField   nonuniform List<scalar> 3(1 2 3);\n"
    assert parse_scalar_field(s).tolist() == [1.0, 2.0, 3.0]
    assert parse_scalar_field("internalField   uniform 300;").tolist() == [300.0]
    v = "internalField   nonuniform List<vector> 2\n(\n(1 2 3)\n(4 5 6)\n)\n;\n"
    assert parse_vector_field(v).tolist() == [[1, 2, 3], [4, 5, 6]]
