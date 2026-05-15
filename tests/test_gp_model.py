import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from src.gp_model import build_gp, fit_gp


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
    X = rng.uniform(0, 1, (10, 5))
    y = np.sin(X[:, 0])
    fitted = fit_gp(gp, X, y)
    assert isinstance(fitted, GaussianProcessRegressor)


def test_fit_gp_produces_finite_predictions():
    gp = build_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (10, 5))
    y = np.sin(X[:, 0])
    fitted = fit_gp(gp, X, y)
    mu, sigma = fitted.predict(X, return_std=True)
    assert np.all(np.isfinite(mu))
    assert np.all(sigma >= 0)


def test_fit_gp_returns_new_object():
    gp = build_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (10, 5))
    y = np.sin(X[:, 0])
    fitted = fit_gp(gp, X, y)
    assert fitted is not gp


def test_build_gp_n_restarts_optimizer():
    gp = build_gp()
    assert gp.n_restarts_optimizer == 5
