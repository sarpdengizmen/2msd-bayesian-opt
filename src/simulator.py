from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.integrate import solve_ivp

from src.system import SystemParams, base_ode


@dataclass
class SimResult:
    t: np.ndarray
    x_b: np.ndarray
    x_r: np.ndarray
    outreach: np.ndarray
    feasible: bool
    max_outreach: float


def simulate(p, params: SystemParams,
             v_max: float = np.inf,
             a_max: float = np.inf) -> SimResult:
    """
    Simulate the reduced 1-DOF 2MSD system.

    p = [k_r, A, f, T, phi]
    Returns SimResult. feasible=False and max_outreach=-inf if any
    hard constraint is violated (no ODE is run for infeasible inputs).
    """
    k_r, A, f, T, phi = float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])
    omega = 2 * pi * f
    x_r_nom = params.d_max / 2
    t_eval = np.linspace(0, T, 1000)
    x_r_arr = x_r_nom + A * np.sin(omega * t_eval + phi)

    def _infeasible():
        return SimResult(
            t=t_eval, x_b=np.zeros_like(t_eval), x_r=x_r_arr,
            outreach=x_r_arr.copy(), feasible=False, max_outreach=-np.inf
        )

    if A > x_r_nom:  # arm stays in [0, d_max]
        return _infeasible()
    if A * omega > v_max:
        return _infeasible()
    if A * omega ** 2 > a_max:
        return _infeasible()

    def traj_fn(t):
        return x_r_nom + A * np.sin(omega * t + phi), A * omega * np.cos(omega * t + phi)

    sol = solve_ivp(
        base_ode, [0.0, T], [0.0, 0.0],
        method='RK45', max_step=1e-3, dense_output=True,
        args=(params, k_r, traj_fn)
    )

    x_b = sol.sol(t_eval)[0]
    outreach = x_b + x_r_arr

    if not np.all(np.isfinite(outreach)):
        return _infeasible()

    return SimResult(
        t=t_eval, x_b=x_b, x_r=x_r_arr, outreach=outreach,
        feasible=True, max_outreach=float(np.max(outreach))
    )
