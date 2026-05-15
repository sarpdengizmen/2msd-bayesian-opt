import numpy as np
from src.simulator import SimResult, simulate
from src.system import SystemParams


def test_zero_amplitude_feasible_and_x_r_constant():
    params = SystemParams()
    p = [500.0, 0.0, 1.5, 2.0, 0.0]
    result = simulate(p, params)
    assert result.feasible
    # A=0: x_r is constant at d_max/2; base is pulled to its static equilibrium
    np.testing.assert_allclose(result.x_r, params.d_max / 2)


def test_amplitude_within_half_d_max_feasible():
    params = SystemParams(d_max=0.5)
    p = [500.0, 0.2, 1.5, 2.0, 0.0]  # A=0.2 <= d_max/2=0.25
    result = simulate(p, params)
    assert result.feasible
    assert result.max_outreach > -np.inf


def test_amplitude_exceeds_half_d_max_infeasible():
    params = SystemParams(d_max=0.5)
    p = [500.0, 0.3, 1.5, 2.0, 0.0]  # A=0.3 > d_max/2=0.25
    result = simulate(p, params)
    assert not result.feasible
    assert result.max_outreach == -np.inf


def test_result_arrays_have_1000_points():
    params = SystemParams()
    p = [500.0, 0.2, 1.5, 2.0, 0.0]
    result = simulate(p, params)
    assert len(result.t) == 1000
    assert len(result.x_b) == 1000
    assert len(result.x_r) == 1000
    assert len(result.outreach) == 1000


def test_outreach_equals_x_b_plus_x_r():
    params = SystemParams()
    p = [500.0, 0.2, 1.5, 2.0, 0.0]
    result = simulate(p, params)
    np.testing.assert_allclose(result.outreach, result.x_b + result.x_r)


def test_x_r_stays_positive():
    params = SystemParams(d_max=0.5)
    p = [500.0, 0.2, 1.5, 5.0, 0.0]
    result = simulate(p, params)
    assert result.feasible
    assert float(np.min(result.x_r)) >= 0.0


def test_x_r_nominal_offset_is_half_d_max():
    params = SystemParams(d_max=0.5)
    p = [500.0, 0.0, 1.5, 2.0, 0.0]  # A=0, so x_r = d_max/2 always
    result = simulate(p, params)
    np.testing.assert_allclose(result.x_r, params.d_max / 2)


def test_v_max_violation_returns_infeasible():
    params = SystemParams()
    # A=0.1, f=5Hz -> v_peak = 0.1 * 2*pi*5 ≈ 3.14 m/s, above v_max=1.0
    p = [500.0, 0.1, 5.0, 2.0, 0.0]
    result = simulate(p, params, v_max=1.0)
    assert not result.feasible


def test_max_outreach_matches_array_peak():
    params = SystemParams()
    p = [500.0, 0.2, 1.5, 5.0, 0.0]
    result = simulate(p, params)
    assert abs(result.max_outreach - float(np.max(result.outreach))) < 1e-12
