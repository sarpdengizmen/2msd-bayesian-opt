import numpy as np
import pytest
from src.simulator import SimResult, T_H_HOLD, simulate
from src.system import SystemParams

# p = [alpha, f0, f1, T_c]  — T_h=T_H_HOLD and phi=0 are fixed


def test_zero_alpha_x_r_constant():
    # alpha=0 means no pumping; x_r stays at d_max/2 regardless of feasibility
    params = SystemParams()
    p = [0.0, 0.5, 1.5, 3.0]
    result = simulate(p, params)
    np.testing.assert_allclose(result.x_r, params.d_max / 2)


def test_moderate_alpha_feasible():
    # f0 near base resonance (1.42 Hz), short T_c so x_b is still rising at hold
    params = SystemParams(d_max=0.5)
    p = [0.8, 1.0, 1.5, 1.0]
    result = simulate(p, params)
    assert result.feasible
    assert result.max_outreach > -np.inf


def test_full_alpha_feasible():
    # alpha=1, near-resonant chirp — A_max is constrained by v/a limits but solution is feasible
    params = SystemParams()
    p = [1.0, 1.0, 1.5, 1.0]
    result = simulate(p, params)
    assert result.feasible


def test_result_arrays_have_1000_points():
    params = SystemParams()
    p = [0.8, 0.5, 1.5, 3.0]
    result = simulate(p, params)
    assert len(result.t) == 1000
    assert len(result.x_b) == 1000
    assert len(result.x_r) == 1000
    assert len(result.outreach) == 1000


def test_outreach_equals_x_b_plus_x_r():
    params = SystemParams()
    p = [0.8, 0.5, 1.5, 3.0]
    result = simulate(p, params)
    np.testing.assert_allclose(result.outreach, result.x_b + result.x_r)


def test_x_r_stays_non_negative():
    # A ≤ d_max/2 and x_r_nom = d_max/2 guarantees x_r ≥ 0 for all alpha ∈ [0,1]
    params = SystemParams(d_max=0.5)
    p = [1.0, 1.0, 1.5, 1.0]
    result = simulate(p, params)
    assert result.feasible
    assert float(np.min(result.x_r)) >= 0.0


def test_x_r_nominal_offset_is_half_d_max():
    params = SystemParams(d_max=0.5)
    p = [0.0, 0.5, 1.5, 3.0]  # alpha=0 → A=0, x_r = d_max/2 everywhere
    result = simulate(p, params)
    np.testing.assert_allclose(result.x_r, params.d_max / 2)


def test_amplitude_scales_with_alpha():
    params = SystemParams()
    f0, f1, T_c = 0.5, 1.5, 3.0
    r_half = simulate([0.5, f0, f1, T_c], params)
    r_full = simulate([1.0, f0, f1, T_c], params)
    dev_half = float(np.max(np.abs(r_half.x_r - params.d_max / 2)))
    dev_full = float(np.max(np.abs(r_full.x_r - params.d_max / 2)))
    np.testing.assert_allclose(dev_full, 2 * dev_half, rtol=1e-6)


def test_max_outreach_matches_hold_phase_peak():
    # max_outreach must equal the peak of outreach during the hold phase only
    params = SystemParams()
    T_c = 4.0
    p = [0.8, 0.5, 1.5, T_c]
    result = simulate(p, params)
    if result.feasible:
        hold_mask = result.t > T_c
        assert abs(result.max_outreach - float(np.max(result.outreach[hold_mask]))) < 1e-12


def test_x_r_constant_during_hold():
    params = SystemParams()
    T_c = 3.0
    p = [0.8, 0.5, 2.0, T_c]
    result = simulate(p, params)
    hold_mask = result.t > T_c
    assert np.any(hold_mask), "No hold-phase samples found"
    hold_x_r = result.x_r[hold_mask]
    np.testing.assert_allclose(hold_x_r, hold_x_r[0], rtol=1e-10)


def test_total_simulation_time_is_T_c_plus_T_h():
    params = SystemParams()
    T_c = 3.0
    p = [0.8, 0.5, 2.0, T_c]
    result = simulate(p, params)
    assert abs(result.t[-1] - (T_c + T_H_HOLD)) < 1e-10


def test_x_r_continuous_at_chirp_hold_boundary():
    """x_r must not jump at the chirp→hold transition."""
    params = SystemParams()
    T_c = 3.0
    p = [0.8, 0.5, 2.0, T_c]
    result = simulate(p, params)
    idx = int(np.searchsorted(result.t, T_c))
    if 0 < idx < len(result.t) - 1:
        assert abs(result.x_r[idx] - result.x_r[idx - 1]) < 0.05


def test_bo_score_equals_scaled_hold_when_no_penalty():
    """bo_score == 5*(hold_max - d_max) when hold phase peaks above chirp (no penalty)."""
    params = SystemParams()
    T_c = 1.0
    p = [0.8, 1.0, 1.5, T_c]  # near-resonant, short chirp — hold peaks above chirp
    result = simulate(p, params)
    assert result.feasible
    hold_mask = result.t > T_c
    if np.max(result.outreach[hold_mask]) >= np.max(result.outreach[~hold_mask]):
        expected = 5.0 * (result.max_outreach - params.d_max)
        np.testing.assert_allclose(result.bo_score, expected, rtol=1e-10)


def test_bo_score_penalized_when_chirp_peaks_above_hold():
    """bo_score < 5*(hold_max - d_max) when chirp peaks higher than hold."""
    params = SystemParams()
    T_c = 3.0
    p = [0.8, 0.5, 1.5, T_c]  # long chirp at low freq — chirp likely peaks above hold
    result = simulate(p, params)
    assert result.feasible
    hold_mask = result.t > T_c
    chirp_max = np.max(result.outreach[~hold_mask])
    hold_max = np.max(result.outreach[hold_mask])
    if chirp_max > hold_max:
        unpenalised = 5.0 * (result.max_outreach - params.d_max)
        assert result.bo_score < unpenalised
