from math import sqrt, isclose
from src.system import SystemParams, base_ode


def test_default_d_b():
    p = SystemParams()
    expected = 2 * 0.05 * sqrt(50.0 * 4000.0)
    assert isclose(p.d_b, expected)


def test_d_r_scales_with_k_r():
    assert isclose(SystemParams(k_r=500.0).d_r, 2 * 0.05 * sqrt(10.0 * 500.0))
    assert isclose(SystemParams(k_r=2000.0).d_r, 2 * 0.05 * sqrt(10.0 * 2000.0))


def test_d_r_zero_when_k_r_zero():
    assert isclose(SystemParams(k_r=0.0).d_r, 0.0)


def test_omega_b():
    p = SystemParams()
    assert isclose(p.omega_b, sqrt(4000.0 / 50.0))


def test_custom_params():
    p = SystemParams(m_b=5.0, k_b=200.0, zeta=0.1)
    assert isclose(p.d_b, 2 * 0.1 * sqrt(5.0 * 200.0))


def test_base_ode_returns_two_elements():
    p = SystemParams(k_r=500.0)
    result = base_ode(0.0, [0.0, 0.0], p, lambda t: (0.0, 0.0))
    assert len(result) == 2


def test_base_ode_equilibrium_zero_acceleration():
    p = SystemParams(k_r=500.0)
    v_b, a_b = base_ode(0.0, [0.0, 0.0], p, lambda t: (0.0, 0.0))
    assert v_b == 0.0
    assert a_b == 0.0


def test_base_ode_restoring_force_sign():
    # x_b=1 (displaced right), no input -> acceleration must be negative (restoring)
    p = SystemParams(k_r=500.0)
    v_b, a_b = base_ode(0.0, [1.0, 0.0], p, lambda t: (0.0, 0.0))
    assert v_b == 0.0
    assert a_b < 0.0


def test_base_ode_driven_by_trajectory():
    # x_r=1, dx_r=0, x_b=0 -> k_r drives acceleration positive
    # a_b = k_r * x_r / m_b = 500 * 1 / 50 = 10
    p = SystemParams(k_r=500.0)
    v_b, a_b = base_ode(0.0, [0.0, 0.0], p, lambda t: (1.0, 0.0))
    assert abs(a_b - 10.0) < 1e-10
