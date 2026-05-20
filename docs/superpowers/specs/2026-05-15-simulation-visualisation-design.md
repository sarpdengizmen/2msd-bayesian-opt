# Design: System Simulation & Visualisation (Milestone 1)

**Date:** 2026-05-15  
**Status:** Approved  
**Scope:** Environment setup + `system.py`, `simulator.py`, `visualise.py`, `main.py`

---

## Goal

Implement the first working milestone of the 2MSD extended-outreach project: a runnable simulation that shows the base being excited by a commanded end-effector trajectory, with a static plot and a live animation.

---

## Simulation Model Choice

**Reduced 1-DOF model** (matches brief's ODE).  
`x_r(t)` is a commanded input (perfect impedance assumption), not a state variable.  
State vector: `y = [x_b, ẋ_b]`

EOM:
```
m_b·ẍ_b = -(k_b + k_r)·x_b  -  (d_b + d_r)·ẋ_b
          + k_r·x_r(t)  +  d_r·ẋ_r(t)
```

Damping is auto-coupled to stiffness:
```
d_b = 2·ζ·√(m_b·k_b)    # fixed
d_r = 2·ζ·√(m_r·k_r)    # updates whenever k_r changes
```

---

## File Structure

```
src/
  system.py      # SystemParams dataclass + base_ode function
  simulator.py   # solve_ivp wrapper + SimResult dataclass
  visualise.py   # plot_response() + animate_system()
tests/
  test_system.py
  test_simulator.py
main.py          # smoke-test driver
```

Data flows strictly downward. `visualise.py` receives only numpy arrays — no physics imports. `main.py` is the only file that imports all modules.

---

## Module Designs

### `system.py`

```python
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


def base_ode(t, y, params: SystemParams, k_r: float, traj_fn) -> list:
    """RHS for solve_ivp. traj_fn(t) -> (x_r, ẋ_r)."""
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

`traj_fn` is injected so `system.py` stays trajectory-agnostic (sinusoidal and chirp both work).

---

### `simulator.py`

```python
@dataclass
class SimResult:
    t: np.ndarray
    x_b: np.ndarray
    x_r: np.ndarray
    outreach: np.ndarray     # x_b + x_r
    feasible: bool
    max_outreach: float


def simulate(p: list, params: SystemParams,
             v_max: float = np.inf,
             a_max: float = np.inf) -> SimResult:
    """
    p = [k_r, A, f, T, phi]
    Returns SimResult. feasible=False if any hard constraint is violated.
    """
```

**Internal steps:**
1. Unpack `p` → `k_r, A, f, T, phi`
2. Build `traj_fn` (sinusoidal: `x_r=A·sin(2πft+φ)`, `ẋ_r=A·2πf·cos(...)`)
3. Analytical pre-check: `A·2πf ≤ v_max` and `A·(2πf)² ≤ a_max` — return `feasible=False` immediately if violated (no ODE call)
4. `solve_ivp(base_ode, [0,T], [0,0], method='RK45', max_step=1e-3, dense_output=True)`
5. Evaluate on `t_eval = linspace(0, T, 1000)`
6. Constraint check: `max(|x_r|) ≤ d_max`
7. Return `SimResult` with `feasible` and all arrays

**Infeasible policy:** return a populated `SimResult` with `feasible=False` and `max_outreach=-inf`. Callers (BO) filter on `feasible` before adding to GP training data.

---

### `visualise.py`

#### `plot_response(result, params, p)`
Three stacked subplots:
- `x_b(t)` — base displacement
- `x_r(t)` with `d_max` horizontal dashed line
- `outreach(t) = x_b + x_r` with `d_max` line and peak marker

Title shows `p` values and feasibility status.

#### `animate_system(result, params, p, interval=20)`
Side-by-side figure using `FuncAnimation`:

**Left panel — schematic (1D horizontal):**
- Fixed wall on the left
- Base mass `m_b` block slides according to `x_b(t)`
- End-effector mass `m_r` block slides according to `x_b(t) + x_r(t)`
- Two springs (zigzag lines) connecting: wall→m_b and m_b→m_r, stretching/compressing live
- Note: `d_max` is a *relative* constraint (`x_r ≤ d_max`), so it is shown as a dynamic gap indicator between the two blocks, not a fixed wall line

**Right panel — live traces:**
- `x_b`, `x_r`, `outreach` all plotted
- Vertical cursor line advances with the current animation frame

`interval=20 ms` → ~50 fps; smooth for 5–10 s trajectories.

---

### `main.py` (smoke-test driver)

```python
params = SystemParams()
p_test = [500.0, 0.3, 1.5, 5.0, 0.0]   # k_r=500, A=0.3, f=1.5Hz, T=5s, phi=0
result = simulate(p_test, params)
print(f"feasible={result.feasible}, max_outreach={result.max_outreach:.3f} m")
plot_response(result, params, p_test)
animate_system(result, params, p_test)
```

---

## Environment Setup

Base on **Python 3.10** (active pyenv version). Create a project-local venv:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy scikit-learn matplotlib torch
```

The course venv at `~/ml_course/Deep-Learning-PoliMi-2026/.venv` already has these wheels cached locally (`torch 2.11+cu130`, `scipy 1.15.3`, `numpy 2.2.6`).

---

## Testing

`test_system.py`:
- `SystemParams` defaults produce expected `d_b`, `d_r(500)`, `omega_b`
- `base_ode` returns a 2-element list; acceleration has correct sign for a displaced mass

`test_simulator.py`:
- Zero-amplitude trajectory → `x_b` stays near zero, `feasible=True`
- Amplitude exceeding `d_max` → `feasible=False`
- Analytical pre-check fires before ODE is called (mock `solve_ivp`)

---

## Open Parameters (to finalise before BO)

| Parameter | Value used here | Notes |
|-----------|----------------|-------|
| `k_b` | 500 N/m | fixed for now |
| `zeta` | 0.05 | adimensional |
| `d_max` | 0.5 m | relative extension limit |
| `v_max`, `a_max` | `inf` | TBD — set when robot specs known |
