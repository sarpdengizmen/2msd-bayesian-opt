# 2MSD Simulation & Visualisation — Milestone 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a runnable 2MSD reduced 1-DOF simulation with static response plots and a live animation, verifiable by `python main.py`.

**Architecture:** Three focused modules compose in order — `system.py` defines physics (params + ODE RHS), `simulator.py` wraps `solve_ivp` and returns typed results, `visualise.py` takes only numpy arrays and renders. `main.py` wires them with a hardcoded test parameter set.

**Tech Stack:** Python 3.10 (pyenv), numpy, scipy (`solve_ivp`), matplotlib (`FuncAnimation`), pytest

---

### Task 1: Environment, git, and project skeleton

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Initialise git and create venv**

```bash
cd /home/sarp/Documents/Machine_Learning/Python-Project
git init
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib pytest
```

Expected: `Successfully installed numpy-... scipy-... matplotlib-... pytest-...`

- [ ] **Step 2: Create .gitignore**

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
dist/
build/
```

- [ ] **Step 3: Create requirements.txt**

```
numpy
scipy
matplotlib
pytest
```

- [ ] **Step 4: Create package init files and pytest config**

`src/__init__.py` — empty file (makes `src` a package).

`tests/__init__.py` — empty file.

`tests/conftest.py`:
```python
import matplotlib
matplotlib.use('Agg')
```

The `Agg` backend prevents matplotlib from opening windows during tests.

- [ ] **Step 5: Verify setup**

```bash
python -c "import numpy, scipy, matplotlib; print('all imports OK')"
pytest --collect-only
```

Expected first line: `all imports OK`
Expected pytest line: `no tests ran`

- [ ] **Step 6: Commit**

```bash
git add .gitignore requirements.txt src/__init__.py tests/__init__.py tests/conftest.py
git commit -m "chore: initialise project skeleton with venv and test config"
```

---

### Task 2: SystemParams dataclass

**Files:**
- Create: `src/system.py`
- Create: `tests/test_system.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_system.py`:
```python
from math import sqrt, isclose
from src.system import SystemParams


def test_default_d_b():
    p = SystemParams()
    expected = 2 * 0.05 * sqrt(10.0 * 500.0)
    assert isclose(p.d_b, expected)


def test_d_r_scales_with_k_r():
    p = SystemParams()
    assert isclose(p.d_r(500.0), 2 * 0.05 * sqrt(10.0 * 500.0))
    assert isclose(p.d_r(2000.0), 2 * 0.05 * sqrt(10.0 * 2000.0))


def test_d_r_zero_when_k_r_zero():
    p = SystemParams()
    assert isclose(p.d_r(0.0), 0.0)


def test_omega_b():
    p = SystemParams()
    assert isclose(p.omega_b, sqrt(500.0 / 10.0))


def test_custom_params():
    p = SystemParams(m_b=5.0, k_b=200.0, zeta=0.1)
    assert isclose(p.d_b, 2 * 0.1 * sqrt(5.0 * 200.0))
```

- [ ] **Step 2: Run tests — verify they fail**

```bash
pytest tests/test_system.py -v
```

Expected: `ERROR ... ModuleNotFoundError: No module named 'src.system'`

- [ ] **Step 3: Implement SystemParams in src/system.py**

```python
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
```

- [ ] **Step 4: Run tests — verify they pass**

```bash
pytest tests/test_system.py -v
```

Expected:
```
PASSED tests/test_system.py::test_default_d_b
PASSED tests/test_system.py::test_d_r_scales_with_k_r
PASSED tests/test_system.py::test_d_r_zero_when_k_r_zero
PASSED tests/test_system.py::test_omega_b
PASSED tests/test_system.py::test_custom_params
5 passed
```

- [ ] **Step 5: Commit**

```bash
git add src/system.py tests/test_system.py
git commit -m "feat: add SystemParams dataclass with derived damping properties"
```

---

### Task 3: base_ode function

**Files:**
- Modify: `src/system.py` (append `base_ode` function)
- Modify: `tests/test_system.py` (append tests)

- [ ] **Step 1: Append the failing tests to tests/test_system.py**

```python
from src.system import SystemParams, base_ode


def test_base_ode_returns_two_elements():
    p = SystemParams()
    result = base_ode(0.0, [0.0, 0.0], p, 500.0, lambda t: (0.0, 0.0))
    assert len(result) == 2


def test_base_ode_equilibrium_zero_acceleration():
    # x_b=0, v_b=0, no external input -> acceleration must be 0
    p = SystemParams()
    v_b, a_b = base_ode(0.0, [0.0, 0.0], p, 500.0, lambda t: (0.0, 0.0))
    assert v_b == 0.0
    assert a_b == 0.0


def test_base_ode_restoring_force_sign():
    # x_b=1 (displaced right), no input -> acceleration must be negative (restoring)
    p = SystemParams()
    v_b, a_b = base_ode(0.0, [1.0, 0.0], p, 500.0, lambda t: (0.0, 0.0))
    assert v_b == 0.0
    assert a_b < 0.0


def test_base_ode_driven_by_trajectory():
    # x_r=1, dx_r=0, x_b=0 -> k_r drives acceleration positive
    p = SystemParams()
    v_b, a_b = base_ode(0.0, [0.0, 0.0], p, 500.0, lambda t: (1.0, 0.0))
    # a_b = k_r * x_r / m_b = 500 * 1 / 10 = 50
    assert abs(a_b - 50.0) < 1e-10
```

- [ ] **Step 2: Run tests — verify the new ones fail**

```bash
pytest tests/test_system.py -v -k "base_ode"
```

Expected: `ERROR ... ImportError: cannot import name 'base_ode'`

- [ ] **Step 3: Append base_ode to src/system.py**

```python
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
```

- [ ] **Step 4: Run all system tests**

```bash
pytest tests/test_system.py -v
```

Expected: `9 passed`

- [ ] **Step 5: Commit**

```bash
git add src/system.py tests/test_system.py
git commit -m "feat: add base_ode RHS function for solve_ivp"
```

---

### Task 4: SimResult dataclass and simulate()

**Files:**
- Create: `src/simulator.py`
- Create: `tests/test_simulator.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_simulator.py`:
```python
import numpy as np
from src.simulator import SimResult, simulate
from src.system import SystemParams


def test_zero_amplitude_feasible_and_base_stays_still():
    params = SystemParams()
    p = [500.0, 0.0, 1.5, 2.0, 0.0]   # A=0 -> no forcing
    result = simulate(p, params)
    assert result.feasible
    assert np.max(np.abs(result.x_b)) < 1e-10


def test_amplitude_within_d_max_feasible():
    params = SystemParams(d_max=0.5)
    p = [500.0, 0.3, 1.5, 2.0, 0.0]   # A=0.3 < d_max=0.5
    result = simulate(p, params)
    assert result.feasible
    assert result.max_outreach > -np.inf


def test_amplitude_exceeds_d_max_infeasible():
    params = SystemParams(d_max=0.5)
    p = [500.0, 0.6, 1.5, 2.0, 0.0]   # A=0.6 > d_max=0.5
    result = simulate(p, params)
    assert not result.feasible
    assert result.max_outreach == -np.inf


def test_result_arrays_have_1000_points():
    params = SystemParams()
    p = [500.0, 0.3, 1.5, 2.0, 0.0]
    result = simulate(p, params)
    assert len(result.t) == 1000
    assert len(result.x_b) == 1000
    assert len(result.x_r) == 1000
    assert len(result.outreach) == 1000


def test_outreach_equals_x_b_plus_x_r():
    params = SystemParams()
    p = [500.0, 0.3, 1.5, 2.0, 0.0]
    result = simulate(p, params)
    np.testing.assert_allclose(result.outreach, result.x_b + result.x_r)


def test_v_max_violation_returns_infeasible():
    params = SystemParams()
    # A=0.3, f=5Hz -> v_peak = 0.3 * 2*pi*5 ≈ 9.4 m/s, well above v_max=1.0
    p = [500.0, 0.3, 5.0, 2.0, 0.0]
    result = simulate(p, params, v_max=1.0)
    assert not result.feasible


def test_max_outreach_matches_array_peak():
    params = SystemParams()
    p = [500.0, 0.3, 1.5, 5.0, 0.0]
    result = simulate(p, params)
    assert abs(result.max_outreach - float(np.max(result.outreach))) < 1e-12
```

- [ ] **Step 2: Run tests — verify they fail**

```bash
pytest tests/test_simulator.py -v
```

Expected: `ERROR ... ModuleNotFoundError: No module named 'src.simulator'`

- [ ] **Step 3: Implement src/simulator.py**

```python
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
    t_eval = np.linspace(0, T, 1000)
    x_r_arr = A * np.sin(omega * t_eval + phi)

    def _infeasible():
        return SimResult(
            t=t_eval, x_b=np.zeros_like(t_eval), x_r=x_r_arr,
            outreach=x_r_arr.copy(), feasible=False, max_outreach=-np.inf
        )

    # Analytical pre-checks: skip ODE for known violations
    if A > params.d_max:
        return _infeasible()
    if A * omega > v_max:
        return _infeasible()
    if A * omega ** 2 > a_max:
        return _infeasible()

    def traj_fn(t):
        return A * np.sin(omega * t + phi), A * omega * np.cos(omega * t + phi)

    sol = solve_ivp(
        base_ode, [0.0, T], [0.0, 0.0],
        method='RK45', max_step=1e-3, dense_output=True,
        args=(params, k_r, traj_fn)
    )

    x_b = sol.sol(t_eval)[0]
    outreach = x_b + x_r_arr

    return SimResult(
        t=t_eval, x_b=x_b, x_r=x_r_arr, outreach=outreach,
        feasible=True, max_outreach=float(np.max(outreach))
    )
```

- [ ] **Step 4: Run tests — verify they pass**

```bash
pytest tests/test_simulator.py -v
```

Expected: `7 passed`

- [ ] **Step 5: Run full test suite**

```bash
pytest -v
```

Expected: `16 passed` (9 from test_system + 7 from test_simulator)

- [ ] **Step 6: Commit**

```bash
git add src/simulator.py tests/test_simulator.py
git commit -m "feat: add SimResult dataclass and simulate() with constraint pre-checks"
```

---

### Task 5: plot_response()

**Files:**
- Create: `src/visualise.py`
- Create: `tests/test_visualise.py`

- [ ] **Step 1: Write the failing test**

`tests/test_visualise.py`:
```python
from unittest.mock import patch
import numpy as np
import pytest
from src.visualise import plot_response
from src.simulator import SimResult
from src.system import SystemParams


@pytest.fixture
def sample_result():
    t = np.linspace(0, 5, 1000)
    x_b = 0.1 * np.sin(2 * np.pi * 1.5 * t)
    x_r = 0.3 * np.sin(2 * np.pi * 1.5 * t)
    outreach = x_b + x_r
    return SimResult(
        t=t, x_b=x_b, x_r=x_r, outreach=outreach,
        feasible=True, max_outreach=float(np.max(outreach))
    )


def test_plot_response_runs_without_error(sample_result):
    params = SystemParams()
    p = [500.0, 0.3, 1.5, 5.0, 0.0]
    with patch('matplotlib.pyplot.show'):
        plot_response(sample_result, params, p)
```

- [ ] **Step 2: Run test — verify it fails**

```bash
pytest tests/test_visualise.py::test_plot_response_runs_without_error -v
```

Expected: `ERROR ... ModuleNotFoundError: No module named 'src.visualise'`

- [ ] **Step 3: Implement plot_response in src/visualise.py**

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from src.simulator import SimResult
from src.system import SystemParams


def plot_response(result: SimResult, params: SystemParams, p: list) -> None:
    k_r, A, f, T, phi = p
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    title = (f'k_r={k_r:.0f} N/m  A={A:.2f} m  f={f:.2f} Hz  '
             f'T={T:.1f} s  φ={phi:.2f} rad  |  feasible={result.feasible}')
    axes[0].set_title(title)

    axes[0].plot(result.t, result.x_b)
    axes[0].set_ylabel('x_b (m)')
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(result.t, result.x_r, color='green')
    axes[1].axhline(params.d_max, color='r', linestyle='--', linewidth=0.9, label='d_max')
    axes[1].axhline(-params.d_max, color='r', linestyle='--', linewidth=0.9)
    axes[1].set_ylabel('x_r (m)')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.4)

    peak_idx = int(np.argmax(result.outreach))
    axes[2].plot(result.t, result.outreach, color='firebrick')
    axes[2].axhline(params.d_max, color='r', linestyle='--', linewidth=0.9, label='d_max')
    axes[2].plot(result.t[peak_idx], result.outreach[peak_idx], 'ko',
                 label=f'peak = {result.max_outreach:.3f} m')
    axes[2].set_ylabel('outreach x_b+x_r (m)')
    axes[2].set_xlabel('time (s)')
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.show()
```

- [ ] **Step 4: Run test — verify it passes**

```bash
pytest tests/test_visualise.py::test_plot_response_runs_without_error -v
```

Expected: `PASSED`

- [ ] **Step 5: Commit**

```bash
git add src/visualise.py tests/test_visualise.py
git commit -m "feat: add plot_response() — 3-subplot static response figure"
```

---

### Task 6: animate_system()

**Files:**
- Modify: `src/visualise.py` (append `animate_system` and helper `_spring`)
- Modify: `tests/test_visualise.py` (append test)

- [ ] **Step 1: Append the failing test to tests/test_visualise.py**

```python
from src.visualise import animate_system


def test_animate_system_runs_without_error(sample_result):
    params = SystemParams()
    p = [500.0, 0.3, 1.5, 5.0, 0.0]
    with patch('matplotlib.pyplot.show'):
        animate_system(sample_result, params, p, interval=100)
```

- [ ] **Step 2: Run test — verify it fails**

```bash
pytest tests/test_visualise.py::test_animate_system_runs_without_error -v
```

Expected: `ERROR ... ImportError: cannot import name 'animate_system'`

- [ ] **Step 3: Append animate_system to src/visualise.py**

```python
def _spring(x0: float, x1: float, y: float = 0.0, n: int = 8):
    """Zigzag spring points for a horizontal spring from x0 to x1."""
    if x1 <= x0 + 1e-6:
        return np.array([x0, x1]), np.array([y, y])
    pts = np.linspace(x0, x1, 2 * n + 2)
    ys = np.full(len(pts), y, dtype=float)
    ys[1:-1] = [y + 0.03 * ((-1) ** i) for i in range(2 * n)]
    return pts, ys


def animate_system(result: SimResult, params: SystemParams,
                   p: list, interval: int = 20) -> None:
    k_r, A, f, T, phi = p
    bw = 0.04   # block half-width (m)
    bh = 0.06   # block half-height (m)

    all_pos = np.concatenate([result.x_b, result.outreach])
    x_min = min(float(all_pos.min()) - bw - 0.15, -0.1)
    x_max = float(all_pos.max()) + bw + 0.15

    fig, (ax_sch, ax_tr) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f'2MSD Animation  |  k_r={k_r:.0f} N/m  A={A:.2f} m  f={f:.2f} Hz  T={T:.1f} s'
    )

    # ── Schematic panel ───────────────────────────────────────────────────────
    ax_sch.set_xlim(x_min, x_max)
    ax_sch.set_ylim(-0.15, 0.2)
    ax_sch.set_yticks([])
    ax_sch.set_xlabel('position (m)')
    ax_sch.set_title('Schematic')
    ax_sch.axhline(0, color='gray', linewidth=0.5)
    ax_sch.axvline(0, color='k', linewidth=2)
    ax_sch.fill_betweenx([-0.15, 0.2], x_min, 0.0, color='gray', alpha=0.15)

    spring1_line, = ax_sch.plot([], [], 'b-', lw=1.5,
                                 label=f'k_b={params.k_b:.0f} N/m')
    spring2_line, = ax_sch.plot([], [], 'g-', lw=1.5,
                                 label=f'k_r={k_r:.0f} N/m')

    base_patch = plt.Rectangle((-bw, -bh), 2 * bw, 2 * bh,
                                color='steelblue', zorder=3, label='m_b')
    ee_patch = plt.Rectangle((-bw, -bh), 2 * bw, 2 * bh,
                              color='tomato', zorder=3, label='m_r')
    ax_sch.add_patch(base_patch)
    ax_sch.add_patch(ee_patch)

    gap_text = ax_sch.text(0.0, 0.13, '', ha='center', fontsize=8, color='purple')
    ax_sch.legend(loc='upper left', fontsize=7)

    # ── Trace panel ───────────────────────────────────────────────────────────
    y_pad = 0.05
    ax_tr.set_xlim(0, result.t[-1])
    ax_tr.set_ylim(
        min(result.x_b.min(), result.x_r.min(), result.outreach.min()) - y_pad,
        max(result.x_b.max(), result.x_r.max(), result.outreach.max()) + y_pad,
    )
    ax_tr.set_xlabel('time (s)')
    ax_tr.set_ylabel('displacement (m)')
    ax_tr.set_title('Position traces')
    ax_tr.plot(result.t, result.x_b, 'b-', alpha=0.4, lw=0.8, label='x_b')
    ax_tr.plot(result.t, result.x_r, 'g-', alpha=0.4, lw=0.8, label='x_r')
    ax_tr.plot(result.t, result.outreach, 'r-', alpha=0.4, lw=0.8, label='outreach')
    ax_tr.axhline(params.d_max, color='r', linestyle='--', lw=0.8, alpha=0.6)
    ax_tr.legend(fontsize=8)
    ax_tr.grid(True, alpha=0.3)
    cursor_line = ax_tr.axvline(0, color='k', lw=1, alpha=0.7)

    # ── Animation update ──────────────────────────────────────────────────────
    def update(frame: int):
        xb = float(result.x_b[frame])
        xee = float(result.outreach[frame])
        xr = float(result.x_r[frame])

        base_patch.set_x(xb - bw)
        ee_patch.set_x(xee - bw)

        xs1, ys1 = _spring(0.0, xb - bw)
        spring1_line.set_data(xs1, ys1)

        xs2, ys2 = _spring(xb + bw, xee - bw)
        spring2_line.set_data(xs2, ys2)

        gap_text.set_position(((xb + xee) / 2, 0.13))
        gap_text.set_text(f'x_r = {xr:.3f} m  /  d_max = {params.d_max:.2f} m')

        cursor_line.set_xdata([result.t[frame], result.t[frame]])
        return []

    animation.FuncAnimation(
        fig, update, frames=len(result.t),
        interval=interval, blit=False
    )
    plt.tight_layout()
    plt.show()
```

- [ ] **Step 4: Run all visualise tests**

```bash
pytest tests/test_visualise.py -v
```

Expected: `2 passed`

- [ ] **Step 5: Run full test suite**

```bash
pytest -v
```

Expected: `18 passed`

- [ ] **Step 6: Commit**

```bash
git add src/visualise.py tests/test_visualise.py
git commit -m "feat: add animate_system() — side-by-side schematic and live trace animation"
```

---

### Task 7: main.py — end-to-end smoke test

**Files:**
- Create: `main.py`

- [ ] **Step 1: Create main.py**

```python
from src.system import SystemParams
from src.simulator import simulate
from src.visualise import plot_response, animate_system


def main():
    params = SystemParams()
    p_test = [500.0, 0.3, 1.5, 5.0, 0.0]   # [k_r, A, f, T, phi]

    result = simulate(p_test, params)

    print(f"feasible     : {result.feasible}")
    print(f"max_outreach : {result.max_outreach:.4f} m")
    print(f"d_max        : {params.d_max:.4f} m")
    if result.feasible and result.max_outreach > params.d_max:
        print(">>> d_max EXCEEDED — outreach goal achieved!")
    elif result.feasible:
        print(">>> within d_max — tune parameters to achieve extended outreach")

    plot_response(result, params, p_test)
    animate_system(result, params, p_test)


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Run main.py**

```bash
python main.py
```

Expected console output (values will vary with parameters):
```
feasible     : True
max_outreach : 0.XXXX m
d_max        : 0.5000 m
>>> within d_max — tune parameters to achieve extended outreach
```

Then two matplotlib windows open: static 3-subplot figure, then animation.

- [ ] **Step 3: Run full test suite one final time**

```bash
pytest -v
```

Expected: `18 passed` — no regressions.

- [ ] **Step 4: Final commit**

```bash
git add main.py
git commit -m "feat: add main.py smoke-test driver completing Milestone 1"
```

---

## Self-Review Checklist

- [x] **Spec coverage:** SystemParams ✓, base_ode ✓, SimResult ✓, simulate() with pre-checks ✓, plot_response ✓, animate_system with schematic + traces ✓, main.py driver ✓
- [x] **No placeholders:** all steps contain actual code
- [x] **Type consistency:** `SimResult` defined in Task 4 used identically in Tasks 5–7; `SystemParams` defined in Task 2 used identically across all subsequent tasks; `base_ode` signature in Task 3 matches `args=` in Task 4
- [x] **d_max constraint:** analytically enforced via `A > params.d_max` pre-check in Task 4 — no post-ODE constraint check needed for sinusoidal (max |x_r| = A by construction)
