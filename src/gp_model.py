from typing import Literal, Optional

import numpy as np
from numpy import ndarray
from scipy.stats import norm as _norm
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

AcquisitionType = Literal["ucb", "ei"]


def build_gp() -> GaussianProcessRegressor:
    # Parameter space: alpha, f0, f1, T_c (4D chirp+hold; T_h and phi are fixed).
    # Wide bounds let the optimizer find appropriate length scales per dimension.
    kernel = ConstantKernel(1.0) * Matern(nu=2.5, length_scale=np.ones(4), length_scale_bounds=(1e-3, 1e3))
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=5,
        normalize_y=True,
    )


def fit_gp(
    gp: GaussianProcessRegressor,
    X: ndarray,
    y: ndarray,
    bounds: Optional[list[tuple[float, float]]] = None,
) -> GaussianProcessRegressor:
    fitted = clone(gp)
    if bounds is not None:
        lo = np.array([b[0] for b in bounds], dtype=float)
        scale = np.array([b[1] - b[0] for b in bounds], dtype=float)
        fitted._norm_lo = lo
        fitted._norm_scale = scale
        X_fit = (X - lo) / scale
    else:
        X_fit = X
    fitted.fit(X_fit, y)
    return fitted


def _to_unit(gp: GaussianProcessRegressor, X: ndarray) -> ndarray:
    if hasattr(gp, "_norm_lo"):
        return (X - gp._norm_lo) / gp._norm_scale
    return X


def expected_improvement(
    gp: GaussianProcessRegressor,
    X: ndarray,
    f_best: float,
    xi: float = 0.01,
) -> ndarray:
    """EI = E[max(f(x) - f_best - xi, 0)] under the GP posterior."""
    mu, std = gp.predict(_to_unit(gp, X), return_std=True)
    sigma = np.maximum(std, 1e-9)
    z = (mu - f_best - xi) / sigma
    ei = sigma * (z * _norm.cdf(z) + _norm.pdf(z))
    return np.maximum(ei, 0.0)


def upper_confidence_bound(
    gp: GaussianProcessRegressor,
    X: ndarray,
    kappa: float = 2.0,
) -> ndarray:
    """UCB = mu(x) + kappa * sigma(x). Drives toward high-mean regions while
    the sigma term keeps exploring uncertain sub-regions, giving broad coverage
    of multiple high-outreach configurations."""
    mu, std = gp.predict(_to_unit(gp, X), return_std=True)
    return mu + kappa * std


def next_sample(
    gp: GaussianProcessRegressor,
    bounds: list[tuple[float, float]],
    n_grid: int = 5000,
    acquisition: AcquisitionType = "ucb",
    f_best: Optional[float] = None,
    xi: float = 0.01,
    kappa: float = 2.0,
) -> tuple[ndarray, float, float]:
    """Return (p_next, max_acq, max_sigma_sq).

    max_acq   — maximum acquisition value on the grid (UCB or EI).
    max_sigma_sq — maximum posterior variance on the grid; used by the caller
                   for convergence checking regardless of acquisition type.
    """
    rng = np.random.default_rng()
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    grid = rng.uniform(lo, hi, size=(n_grid, len(bounds)))

    mu, std = gp.predict(_to_unit(gp, grid), return_std=True)
    max_sigma_sq = float(np.max(std ** 2))

    if acquisition == "ucb":
        acq = mu + kappa * std
    elif acquisition == "ei":
        if f_best is None:
            raise ValueError("f_best is required for EI acquisition")
        sigma = np.maximum(std, 1e-9)
        z = (mu - f_best - xi) / sigma
        acq = sigma * (z * _norm.cdf(z) + _norm.pdf(z))
        acq = np.maximum(acq, 0.0)
    else:
        raise ValueError(f"Unknown acquisition: {acquisition!r}. Choose 'ucb' or 'ei'.")

    idx = int(np.argmax(acq))
    return grid[idx], float(acq[idx]), max_sigma_sq
