from dataclasses import dataclass
from math import sqrt


@dataclass
class SystemParams:
    m_b: float = 50.0
    m_r: float = 10.0
    k_b: float = 4000.0
    k_r: float = 1000.0
    zeta: float = 0.05
    d_max: float = 0.5
    v_max: float = 2.0
    a_max: float = 20.0

    @property
    def d_b(self) -> float:
        return 2 * self.zeta * sqrt(self.m_b * self.k_b)

    @property
    def d_r(self) -> float:
        return 2 * self.zeta * sqrt(self.m_r * self.k_r)

    @property
    def omega_b(self) -> float:
        return sqrt(self.k_b / self.m_b)


def base_ode(t: float, y: list, params: SystemParams, traj_fn) -> list:
    x_b, v_b = y
    x_r, dx_r = traj_fn(t)
    a_b = (
        -(params.k_b + params.k_r) * x_b
        - (params.d_b + params.d_r) * v_b
        + params.k_r * x_r
        + params.d_r * dx_r
    ) / params.m_b
    return [v_b, a_b]
