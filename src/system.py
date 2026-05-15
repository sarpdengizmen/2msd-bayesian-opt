from dataclasses import dataclass
from math import sqrt


@dataclass
class SystemParams:
    m_b: float = 10.0
    m_r: float = 10.0
    k_b: float = 500.0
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
