import numpy as np
from src.simulator import SimResult, simulate
from src.system import SystemParams


def test_zero_amplitude_feasible_and_base_stays_still():
    params = SystemParams()
    p = [500.0, 0.0, 1.5, 2.0, 0.0]
    result = simulate(p, params)
    assert result.feasible
    assert np.max(np.abs(result.x_b)) < 1e-10


def test_amplitude_within_d_max_feasible():
    params = SystemParams(d_max=0.5)
    p = [500.0, 0.3, 1.5, 2.0, 0.0]
    result = simulate(p, params)
    assert result.feasible
    assert result.max_outreach > -np.inf


def test_amplitude_exceeds_d_max_infeasible():
    params = SystemParams(d_max=0.5)
    p = [500.0, 0.6, 1.5, 2.0, 0.0]
    result = simulate(p, params)
    assert not result.feasible
    assert result.max_outreach == -np.inf


def test_result_arrays_have_1000_points():
    params = SystemParams()
    p = [500.0, 0.3, 1.5, 2.0, 0.0]
    result = simulate(p, params)
    assert len(result.t) == 1000
    assert len(result.x_b) == 1000
    assert len(result.x_r) == 1000
    assert len(result.outreach) == 1000


def test_outreach_equals_x_b_plus_x_r():
    params = SystemParams()
    p = [500.0, 0.3, 1.5, 2.0, 0.0]
    result = simulate(p, params)
    np.testing.assert_allclose(result.outreach, result.x_b + result.x_r)


def test_v_max_violation_returns_infeasible():
    params = SystemParams()
    # A=0.3, f=5Hz -> v_peak = 0.3 * 2*pi*5 ≈ 9.4 m/s, well above v_max=1.0
    p = [500.0, 0.3, 5.0, 2.0, 0.0]
    result = simulate(p, params, v_max=1.0)
    assert not result.feasible


def test_max_outreach_matches_array_peak():
    params = SystemParams()
    p = [500.0, 0.3, 1.5, 5.0, 0.0]
    result = simulate(p, params)
    assert abs(result.max_outreach - float(np.max(result.outreach))) < 1e-12
