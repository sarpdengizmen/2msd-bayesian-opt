# Design Spec: Extended Outreach via 2MSD Dynamics Exploitation

**Date:** 2026-05-04  
**Status:** Approved

---

## Problem Statement

A two-mass-spring-damper (2MSD) system consists of a compliant base (mass 1) connected to ground via a spring, and a robot end effector (mass 2) mounted on the base via an impedance-controlled joint. The end effector can extend at most `d_max` relative to its base. The goal is to reach a desired world-coordinate target `d*` where `d* > d_max`, by exciting the compliant base dynamics through a designed trajectory. The ML framework takes `d*` as input and outputs the optimal stiffness setting and trajectory parameters for open-loop execution.

---

## System Model

**Coordinates:**
- World origin = ground attachment point of compliant base spring `k1`
- `x1(t)` = absolute position of compliant base in world coordinates
- `x2(t)` = position of end effector **relative** to the compliant base (commanded by impedance controller)
- Absolute end effector position = `x1(t) + x2(t)`

**ODE (base dynamics driven by commanded relative trajectory):**

```
m1 * x1'' = -k1*x1 - c1*x1' + k2*x2(t) + c2*x2'(t)
```

Where:
- `m1 = m2 = 10 kg` (fixed)
- `k1` = base stiffness (fixed, known parameter — treated as a known constant but kept modular for future uncertainty modeling)
- `k2 ∈ [100, 5000]` N/m (robot stiffness, tunable, set statically before execution)
- `c1 = 2*ζ*sqrt(m1*k1)`, `c2 = 2*ζ*sqrt(m2*k2)` (adimensional damping ratio `ζ`, fixed)

**ODE solver:** `scipy.integrate.solve_ivp` with RK45.

**Objective:** Peak of `x1(t) + x2(t)` equals `d*`, never exceeds it.

**Hard constraints:**
- `x2(t) ≤ d_max` at all times (relative extension limit)
- `x1(t) + x2(t) ≤ d*` at all times (no overshoot)
- `|x2'(t)| ≤ v_max` (robot max velocity — design parameter, TBD)
- `|x2''(t)| ≤ a_max` (robot max acceleration — design parameter, TBD)

---

## Trajectory Parameterization

The commanded relative trajectory `x2(t)` is a parameterized sinusoidal or chirp signal:

**Sinusoidal:**
```
x2(t) = A * sin(2πft + φ),   t ∈ [0, T]
```

**Chirp:**
```
x2(t) = A * sin(2π * (f0 + (f1-f0)*t/(2T)) * t + φ),   t ∈ [0, T]
```

**Parameter vector `p`:**

| Parameter | Description | Bounds |
|-----------|-------------|--------|
| `k2` | Robot stiffness | [100, 5000] N/m |
| `A` | Amplitude | [0, d_max] |
| `f` (or `f0`) | Frequency (or start frequency for chirp) | [0.1, 10] Hz |
| `f1` | End frequency (chirp only) | [0.1, 10] Hz |
| `T` | Trajectory duration | [0.5, 10] s |
| `φ` | Initial phase | [0, 2π] rad |

Total dimensionality: 5 (sinusoidal) or 6 (chirp).

**Derived feasibility checks (applied analytically before simulation):**
- `A * 2πf ≤ v_max`
- `A * (2πf)² ≤ a_max`

For chirp, apply at `max(f0, f1)`.

---

## Approach: Bayesian Optimization + GP Surrogate Inverse

### Overview

A single BO sweep efficiently characterizes the forward map `p → d_achieved` across the full parameter space. The resulting GP surrogate then serves as a cheap stand-in for the simulator to solve the inverse problem at query time.

### Step 1 — Simulator

```
simulate(k2, θ) → (d_achieved, feasible)
```

- Runs ODE, returns peak of `x1 + x2`
- Checks all hard constraints, returns `feasible = True/False`
- Infeasible runs are excluded from BO training data (or handled via constrained BO)

### Step 2 — Bayesian Optimization

- **Surrogate:** Gaussian Process (GP) — a probabilistic model that predicts `d_achieved` for any `p` and provides a confidence interval. Updated after each simulation evaluation.
- **Acquisition function:** Expected Improvement (EI) — balances exploring uncertain regions with exploiting predicted good regions.
- **Budget:** ~200–500 simulation evaluations.
- **Library:** `botorch` (PyTorch-based) or `scikit-optimize`.
- **Output:** Dataset `D = {(p_i, d_achieved_i, feasible_i)}` and trained GP.

### Step 3 — Query-Time Inverse (Primary)

Given desired `d*`, solve:

```
minimize |GP(p) - d*|   subject to p ∈ feasible region
```

This optimization runs over the GP surrogate (not the real simulator) — takes milliseconds. The GP uncertainty estimate flags regions where the solution is poorly supported by data.

Secondary objectives (e.g., minimum stiffness, minimum duration) can be added to the optimization at no extra simulation cost.

### Step 4 — Direct Inverse Neural Network (Optional Accelerator)

Train a small feedforward NN on `D`:

```
d* → p
```

Serves two purposes:
1. Instantaneous inference when querying many target distances at once
2. Warm-start for the Step 3 optimization (faster convergence)

Non-uniqueness note: multiple `p` values can achieve the same `d*`. The Step 3 optimization finds one solution given the feasibility constraints; the NN may average over solutions and should be validated against the GP for accuracy.

### Step 5 — Open-Loop Execution

Set robot stiffness to `k2`, command trajectory `x2(t)` with parameters `θ`. No feedback during execution.

---

## Future Extensions

| Extension | What changes |
|-----------|-------------|
| Time-varying stiffness | Frame as sequential decision problem → upgrade to RL (CMA-ES or policy gradient) |
| Unknown `k1` | Add `k1` as BO dimension or infer via Bayesian parameter identification before optimization |
| Online / feedback control | Add residual controller closing on error; feedforward from this framework + feedback correction |
| Closed-loop adaptation | Replace open-loop execution with MPC using the GP as the dynamics model |

---

## Open Design Parameters (To Be Defined)

- `k1` — compliant base stiffness value
- `d_max` — maximum allowable relative extension of end effector
- `ζ` — adimensional damping ratio
- `v_max` — robot maximum velocity
- `a_max` — robot maximum acceleration
- Trajectory type: sinusoidal vs. chirp (or both, selected by BO)
- BO budget (number of simulation evaluations)
