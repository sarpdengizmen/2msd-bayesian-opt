from math import sqrt, isclose
from src.system import SystemParams


def test_default_d_b():
    p = SystemParams()
    expected = 2 * 0.05 * sqrt(10.0 * 500.0)
    assert isclose(p.d_b, expected)


def test_d_r_scales_with_k_r():
    p = SystemParams()
    assert isclose(p.d_r(500.0), 2 * 0.05 * sqrt(10.0 * 500.0))
    assert isclose(p.d_r(2000.0), 2 * 0.05 * sqrt(10.0 * 2000.0))


def test_d_r_zero_when_k_r_zero():
    p = SystemParams()
    assert isclose(p.d_r(0.0), 0.0)


def test_omega_b():
    p = SystemParams()
    assert isclose(p.omega_b, sqrt(500.0 / 10.0))


def test_custom_params():
    p = SystemParams(m_b=5.0, k_b=200.0, zeta=0.1)
    assert isclose(p.d_b, 2 * 0.1 * sqrt(5.0 * 200.0))
