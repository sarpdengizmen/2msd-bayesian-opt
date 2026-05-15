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


def next_sample(
    gp: GaussianProcessRegressor,
    bounds: list[tuple[float, float]],
    n_grid: int = 5000,
) -> tuple[ndarray, float]:
    rng = np.random.default_rng()
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    grid = rng.uniform(lo, hi, size=(n_grid, len(bounds)))
    _, std = gp.predict(grid, return_std=True)
    sigma_sq = std ** 2
    idx = int(np.argmax(sigma_sq))
    return grid[idx], float(sigma_sq[idx])
