import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from src.gp_model import build_gp, expected_improvement, fit_gp, next_sample, upper_confidence_bound


def test_build_gp_returns_gp_instance():
    gp = build_gp()
    assert isinstance(gp, GaussianProcessRegressor)


def test_build_gp_has_matern_kernel():
    gp = build_gp()
    # kernel is ConstantKernel * Matern; the product exposes .k2
    assert isinstance(gp.kernel.k2, Matern)


def test_build_gp_matern_nu_is_2_5():
    gp = build_gp()
    assert gp.kernel.k2.nu == 2.5


def test_build_gp_normalize_y():
    gp = build_gp()
    assert gp.normalize_y is True


def test_fit_gp_returns_fitted_gp():
    gp = build_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (10, 4))
    y = np.sin(X[:, 0])
    fitted = fit_gp(gp, X, y)
    assert isinstance(fitted, GaussianProcessRegressor)


def test_fit_gp_produces_finite_predictions():
    gp = build_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (10, 4))
    y = np.sin(X[:, 0])
    fitted = fit_gp(gp, X, y)
    mu, sigma = fitted.predict(X, return_std=True)
    assert np.all(np.isfinite(mu))
    assert np.all(sigma >= 0)


def test_fit_gp_returns_new_object():
    gp = build_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (10, 4))
    y = np.sin(X[:, 0])
    fitted = fit_gp(gp, X, y)
    assert fitted is not gp


def test_build_gp_n_restarts_optimizer():
    gp = build_gp()
    assert gp.n_restarts_optimizer == 5


def _fitted_gp():
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 1, (15, 4))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] + 0.3 * X[:, 2] - 0.4 * X[:, 3]
    gp = build_gp()
    return fit_gp(gp, X, y)


# ---------------------------------------------------------------------------
# next_sample — returns (p_next, max_acq, max_sigma_sq)
# ---------------------------------------------------------------------------

def test_next_sample_p_within_bounds():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 4
    p_next, _, _ = next_sample(gp, bounds, n_grid=200)
    for i, (lo, hi) in enumerate(bounds):
        assert lo <= p_next[i] <= hi, f"dim {i}: {p_next[i]} not in [{lo}, {hi}]"


def test_next_sample_returns_nonnegative_variance():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 4
    _, _, max_sigma_sq = next_sample(gp, bounds, n_grid=200)
    assert max_sigma_sq >= 0.0


def test_next_sample_p_shape():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 4
    p_next, _, _ = next_sample(gp, bounds, n_grid=200)
    assert p_next.shape == (4,)


def test_next_sample_max_acq_is_scalar():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 4
    _, max_acq, _ = next_sample(gp, bounds, n_grid=200)
    assert isinstance(max_acq, float)


def test_next_sample_ucb_max_acq_positive():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 4
    _, max_acq, _ = next_sample(gp, bounds, n_grid=200, acquisition="ucb", kappa=2.0)
    assert np.isfinite(max_acq)


def test_next_sample_ei_requires_f_best():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 4
    with pytest.raises(ValueError, match="f_best"):
        next_sample(gp, bounds, n_grid=50, acquisition="ei", f_best=None)


def test_next_sample_ei_nonnegative():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 4
    _, max_acq, _ = next_sample(gp, bounds, n_grid=200, acquisition="ei", f_best=0.5)
    assert max_acq >= 0.0


def test_next_sample_unknown_acquisition_raises():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 4
    with pytest.raises(ValueError, match="Unknown"):
        next_sample(gp, bounds, n_grid=50, acquisition="bad")  # type: ignore


# ---------------------------------------------------------------------------
# expected_improvement and upper_confidence_bound
# ---------------------------------------------------------------------------

def test_ei_nonnegative():
    gp = _fitted_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (50, 4))
    ei = expected_improvement(gp, X, f_best=0.5)
    assert np.all(ei >= 0.0)


def test_ei_zero_when_f_best_very_large():
    gp = _fitted_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (50, 4))
    ei = expected_improvement(gp, X, f_best=1e6)
    assert np.all(ei < 1e-6)


def test_ucb_shape():
    gp = _fitted_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (50, 4))
    ucb = upper_confidence_bound(gp, X, kappa=2.0)
    assert ucb.shape == (50,)


def test_ucb_increases_with_kappa():
    gp = _fitted_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (50, 4))
    ucb_low = upper_confidence_bound(gp, X, kappa=0.0)
    ucb_high = upper_confidence_bound(gp, X, kappa=5.0)
    assert np.all(ucb_high >= ucb_low)
