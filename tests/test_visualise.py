from unittest.mock import patch
import numpy as np
import pytest
from src.visualise import plot_response, animate_system
from src.simulator import SimResult
from src.system import SystemParams


@pytest.fixture
def sample_result():
    t = np.linspace(0, 5, 1000)
    d_max = 0.5
    x_b = 0.1 * np.sin(2 * np.pi * 1.5 * t)          # base oscillates around 0
    x_r = d_max / 2 + 0.2 * np.sin(2 * np.pi * 1.5 * t)  # arm around d_max/2
    outreach = x_b + x_r
    return SimResult(
        t=t, x_b=x_b, x_r=x_r, outreach=outreach,
        feasible=True, max_outreach=float(np.max(outreach)),
        bo_score=float(np.max(outreach)),
    )


def test_plot_response_runs_without_error(sample_result):
    params = SystemParams()
    p = [0.5, 1.0, 1.5, 3.0]  # [alpha, f0, f1, T_c] — chirp format
    with patch('matplotlib.pyplot.show'):
        plot_response(sample_result, params, p)


def test_animate_system_runs_without_error(sample_result):
    params = SystemParams()
    p = [0.5, 1.0, 1.5, 3.0]  # [alpha, f0, f1, T_c] — chirp format
    with patch('matplotlib.pyplot.show'):
        anim = animate_system(sample_result, params, p, interval=100)
    assert anim is not None
