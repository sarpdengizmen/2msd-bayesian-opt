import numpy as np
from numpy import ndarray
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern


def build_gp() -> GaussianProcessRegressor:
    kernel = ConstantKernel(1.0) * Matern(nu=2.5, length_scale_bounds=(1e-2, 1e4))
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=5,
        normalize_y=True,
    )


def fit_gp(gp: GaussianProcessRegressor, X: ndarray, y: ndarray) -> GaussianProcessRegressor:
    fitted = clone(gp)
    fitted.fit(X, y)
    return fitted
