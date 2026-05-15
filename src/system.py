from dataclasses import dataclass
from math import sqrt


@dataclass
class SystemParams:
    m_b: float = 50.0
    m_r: float = 10.0
    k_b: float = 2000.0
    zeta: float = 0.05
    d_max: float = 0.5

    @property
    def d_b(self) -> float:
        return 2 * self.zeta * sqrt(self.m_b * self.k_b)

    def d_r(self, k_r: float) -> float:
        return 2 * self.zeta * sqrt(self.m_r * k_r)

    @property
    def omega_b(self) -> float:
        return sqrt(self.k_b / self.m_b)


def base_ode(t: float, y: list, params: SystemParams,
             k_r: float, traj_fn) -> list:
    """
    ODE right-hand side for solve_ivp.

    y = [x_b, v_b]
    traj_fn(t) -> (x_r, dx_r)  commanded relative trajectory
    returns [v_b, a_b]
    """
    x_b, v_b = y
    x_r, dx_r = traj_fn(t)
    d_r = params.d_r(k_r)
    a_b = (
        -(params.k_b + k_r) * x_b
        - (params.d_b + d_r) * v_b
        + k_r * x_r
        + d_r * dx_r
    ) / params.m_b
    return [v_b, a_b]
