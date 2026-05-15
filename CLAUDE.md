# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## Project Goal

Exploit the compliant-base dynamics of a 2-mass-spring-damper (2MSD) system so that the combined world-coordinate position `x_b + x_r` reaches a target `d* > d_max`, where `d_max` is the robot's maximum relative extension. The ML framework maps `d*` → optimal stiffness `k_r` and trajectory parameters `p`, then executes open-loop.

**Learning objective**: build each piece step-by-step and understand it — no monolithic implementations.

---

## System Model

### Coordinates

| Symbol | Meaning |
|--------|---------|
| `x_b` | Absolute displacement of compliant base (world frame) |
| `x_r` | Relative displacement of end-effector w.r.t. base (impedance-controlled) |
| `x_b + x_r` | Absolute end-effector position (the outreach to maximise) |

### Lagrangian Derivation of EOM

Generalised coordinates: **q = [x_b, x_r]**

**Kinetic energy:**
```
T = ½ m_b ẋ_b² + ½ m_r (ẋ_b + ẋ_r)²
```
The end-effector's absolute velocity is `ẋ_b + ẋ_r` — this is the source of inertial coupling.

**Potential energy:**
```
U = ½ k_b x_b² + ½ k_r x_r²
```

**Rayleigh dissipation:**
```
D = ½ d_b ẋ_b² + ½ d_r ẋ_r²
```

**Lagrange equations** (with generalised forces `Q_i`):
```
d/dt(∂T/∂q̇ᵢ) − ∂T/∂qᵢ + ∂U/∂qᵢ + ∂D/∂q̇ᵢ = Qᵢ
```

**EOM for x_b:**
```
(m_b + m_r) ẍ_b  +  m_r ẍ_r  +  d_b ẋ_b  +  k_b x_b  =  Q_b
```

**EOM for x_r:**
```
m_r ẍ_b  +  m_r ẍ_r  +  d_r ẋ_r  +  k_r x_r  =  Q_r
```

**Matrix form:**
```
⎡m_b+m_r  m_r⎤ ⎡ẍ_b⎤   ⎡d_b  0 ⎤ ⎡ẋ_b⎤   ⎡k_b  0 ⎤ ⎡x_b⎤   ⎡Q_b⎤
⎣m_r      m_r⎦ ⎣ẍ_r⎦ + ⎣0    d_r⎦ ⎣ẋ_r⎦ + ⎣0    k_r⎦ ⎣x_r⎦ = ⎣Q_r⎦
```

**Coupling analysis:**
- **Mass matrix M**: off-diagonal ≠ 0 → **inertial coupling** (base and end-effector accelerations are linked)
- **Damping matrix C**: diagonal → no damping coupling
- **Stiffness matrix K**: diagonal → no stiffness coupling

**Relation to brief's single-DOF ODE**: the brief assumes perfect impedance tracking (`x_r ≡ x2(t)` commanded), reducing the 2-DOF system to a single driven ODE for `x_b` alone. This is valid when the impedance controller bandwidth is high. The full 2-DOF form above must be used when simulating the coupled dynamics or when `k_r` is low.

**Damping parametrisation** (dimensionless, from brief):
```
d_b = 2 ζ √(m_b k_b)
d_r = 2 ζ √(m_r k_r)
```
`k_r` is the tunable stiffness parameter; damping scales with it automatically.

---

## Fixed Design Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| m_b, m_r | 10 kg | fixed |
| k_b | design choice (e.g. 500 N/m) | fixed, known |
| k_r | [100, 5000] N/m | **BO parameter** |
| ζ | design choice (e.g. 0.05) | adimensional |
| d_max | design choice (e.g. 0.5 m) | hard constraint on x_r |

---

## 5-Step Pipeline

```
Simulator → Bayesian Optimisation → GP Surrogate Inverse → (NN Inverse) → Open-Loop Execution
```

1. **Simulator** — `simulate_2msd(p)` → `(d_achieved, feasible)` using `scipy.integrate.solve_ivp` (RK45)
2. **BO loop** — GP surrogate (Matern kernel) + EI acquisition + `differential_evolution` maximiser
3. **GP inverse** — given `d*`, minimise `|GP(p) − d*|²` over feasible region (millisecond inference)
4. **NN inverse** (optional) — `d* → p` feedforward net trained on BO dataset; useful when ≥100 points
5. **Open-loop execution** — validate trajectory against hard constraints, then command `x_r(t)`

**Hard constraints** (must be enforced in simulator and validated before execution):
- `|x_r(t)| ≤ d_max` at all times
- `x_b + x_r ≤ d*` (no overshoot after peak)
- `|ẋ_r(t)| ≤ v_max`
- `|ẍ_r(t)| ≤ a_max`

---

## Code Architecture

The project is composed of focused utility modules that are imported by a `main.py` orchestrator. Each module is developed and tested in isolation before integration.

```
src/
  system.py          # EOM, state-space form, parameter dataclasses
  simulator.py       # solve_ivp wrapper, constraint checks, cost function
  trajectory.py      # sinusoidal / chirp parameterisation, feasibility pre-check
  gp_model.py        # GP wrapper (Matern, EI acquisition, fit/predict)
  bo_loop.py         # warmup + BO iteration loop
  inverse.py         # GP inverse solver, NN inverse model
  visualise.py       # time-domain plots, GP posterior, BO convergence

main.py              # assembles pipeline: BO sweep → inverse → validate → plot
```

Build utility modules in the order listed — each depends only on those above it.

---

## Python Environment

Create the venv with the **pyenv Python 3.10** binary (not the system `python3`, which is 3.12):

```bash
~/.pyenv/versions/3.10.19/bin/python3.10 -m venv .venv
.venv/bin/pip install numpy scipy matplotlib pytest
```

---

## Development Commands

**IMPORTANT:** Prefix pytest with `PYTHONPATH=""` — ROS Jazzy registers its pytest plugins
system-wide and they crash pytest when loaded into a Python 3.10 venv.

```bash
# Run all tests
PYTHONPATH="" .venv/bin/pytest -v

# Run a single test file
PYTHONPATH="" .venv/bin/pytest tests/test_simulator.py -v

# Run the smoke-test driver
.venv/bin/python main.py
```

---

## Key Implementation Notes

- **Infeasible runs**: return `-np.inf` from the cost function and filter before `gp.fit()` — adding invalid points corrupts the surrogate
- **EI over PI**: EI accounts for improvement magnitude; PI is binary and prone to local minima
- **Acquisition optimiser**: use `differential_evolution` (global), not gradient descent — EI is multimodal
- **Kernel**: Matern (ν=2.5) over RBF — physical dynamics are not infinitely smooth in parameter space
- **BO dimensionality**: 5–6 parameters is well within the comfortable ≤20 range
- **Trajectory type**: sinusoidal `p = [k_r, A, f, T, φ]` first; chirp adds f1 for 6D

---

## Trajectory Parameterisation

**Sinusoidal** (start here):
```
x_r(t) = A · sin(2πft + φ),  t ∈ [0, T]
p = [k_r, A, f, T, φ]
bounds = [(100,5000), (0,d_max), (0.1,10), (0.5,10), (0,2π)]
```

**Chirp** (after sinusoidal works):
```
x_r(t) = A · sin(2π(f0 + (f1−f0)t/(2T))t + φ)
p = [k_r, A, f0, f1, T, φ]
```

Analytical pre-check before simulation (avoids wasted ODE calls):
```
A · 2πf ≤ v_max   and   A · (2πf)² ≤ a_max
```
