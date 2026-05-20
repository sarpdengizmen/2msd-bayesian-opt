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
    max_outreach: float   # physical: peak of (x_b + x_r) during hold phase
    bo_score: float       # shaped BO objective: hold_max - penalty for chirp peaking above hold


T_H_HOLD = 1.0   # fixed hold duration (s); captures x_b peak at ω_b ≈ 8.94 rad/s
PHI_INIT = 0.0   # fixed initial phase; f0/f1/T_c control the important dynamics


def simulate(p, params: SystemParams) -> SimResult:
    """
    p = [alpha, f0, f1, T_c]

    Chirp phase [0, T_c]: frequency sweeps f0 → f1, arm oscillates around d_max/2.
    Hold phase [T_c, T_c+T_H_HOLD]: arm held at chirp's final value (position-continuous).

    bo_score = 5*(hold_max - d_max) - max(0, chirp_max - hold_max)
      - Positive and growing when hold-phase outreach exceeds d_max (5x scaling).
      - Penalty subtracted when chirp peaks above hold (steers BO away from this regime).
    All finite simulations are feasible; only non-finite results are rejected.
    """
    alpha = float(p[0])
    f0, f1 = float(p[1]), float(p[2])
    T_c = float(p[3])
    T_h = T_H_HOLD
    phi = PHI_INIT

    T_total = T_c + T_h
    x_r_nom = params.d_max / 2

    # Amplitude bound: worst-case (highest) frequency sets v/a constraints
    f_max = max(f0, f1, 1e-6)
    omega_max = 2 * pi * f_max
    A_max = min(params.d_max / 2, params.v_max / omega_max, params.a_max / omega_max ** 2)
    A = alpha * A_max

    # Hold value: chirp position at t=T_c — ensures x_r is position-continuous
    theta_c = 2 * pi * (f0 * T_c + (f1 - f0) * T_c / 2) + phi
    x_hold = x_r_nom + A * np.sin(theta_c)

    t_eval = np.linspace(0, T_total, 1000)

    chirp_phase = 2 * pi * (f0 * t_eval + (f1 - f0) * t_eval ** 2 / (2 * T_c)) + phi
    x_r_chirp = x_r_nom + A * np.sin(chirp_phase)
    x_r_arr = np.where(t_eval <= T_c, x_r_chirp, x_hold)

    def _infeasible():
        return SimResult(
            t=t_eval, x_b=np.zeros_like(t_eval), x_r=x_r_arr,
            outreach=x_r_arr.copy(), feasible=False,
            max_outreach=-np.inf, bo_score=-np.inf,
        )

    def traj_fn(t: float):
        if t <= T_c:
            theta = 2 * pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * T_c)) + phi
            f_inst = f0 + (f1 - f0) * t / T_c
            return x_r_nom + A * np.sin(theta), A * 2 * pi * f_inst * np.cos(theta)
        return x_hold, 0.0

    sol = solve_ivp(
        base_ode, [0.0, T_total], [0.0, 0.0],
        method='RK45', max_step=1e-3, dense_output=True,
        args=(params, traj_fn),
    )

    x_b = sol.sol(t_eval)[0]
    outreach = x_b + x_r_arr

    if not np.all(np.isfinite(outreach)):
        return _infeasible()

    hold_mask = t_eval > T_c
    hold_max = float(np.max(outreach[hold_mask]))
    chirp_max = float(np.max(outreach[~hold_mask]))

    bo_score = 5*(hold_max-params.d_max) - max(0.0, chirp_max - hold_max) 

    return SimResult(
        t=t_eval, x_b=x_b, x_r=x_r_arr, outreach=outreach,
        feasible=True, max_outreach=hold_max, bo_score=bo_score,
    )
