# Bayesian Optimization Implementation Guide
## Two-Mass-Spring-Damper Extended Outreach Project

---

## Overview

The goal is to find a trajectory parameter vector **p** that makes the robot end-effector (m2) excite the compliant base (m1) so that the combined displacement **x1 + x2 exceeds d\*** — a target beyond the robot's static reach d_max. Because the map from p to outreach is defined by a nonlinear ODE with no closed-form optimum, we treat this as a **black-box optimization** problem and solve it with Bayesian Optimization (BO).

---

## System & Parameter Space

### ODE (from brief.pdf)

```
m1 * x1'' = -k1*x1 - c1*x1' + k2*(x2 - x1) + c2*(x2' - x1')
```

- **m1, m2**: base and end-effector mass (10 kg each, set in your design)
- **k1, c1**: base spring/damper (your design choices)
- **k2**: adjustable stiffness coupling — **optimization parameter**, range [100, 5000] N/m

### Trajectory Parameterization

| Parameter | Sinusoidal | Chirp | Bounds |
|-----------|-----------|-------|--------|
| A (amplitude) | ✓ | ✓ | [0, d_max] |
| f (frequency) | ✓ | — | [0.1, 10] Hz |
| f0, f1 (chirp range) | — | ✓ | [0.1, 10] Hz |
| T (duration) | ✓ | ✓ | [0.5, 10] s |
| φ (phase) | ✓ | ✓ | [0, 2π] |

**Parameter vector p** (sinusoidal): `p = [k2, A, f, T, φ]` — 5 dimensions  
**Parameter vector p** (chirp): `p = [k2, A, f0, f1, T, φ]` — 6 dimensions

> **Slide note (dimensionality caveat):** BO is sample-efficient for low-to-moderate dimensional spaces (roughly ≤ 20 parameters). Our 5–6 dimensional p is well within this comfortable range, so BO is an appropriate choice here.

---

## The 5-Step Pipeline (from brief.pdf)

```
Simulator → BO → GP Inverse → (Optional NN Inverse) → Open-Loop Execution
```

Steps 1–2 are the core BO loop. Steps 3–5 are post-hoc inference.

---

## Step 1 — Simulator (Cost Function)

```python
from scipy.integrate import solve_ivp
import numpy as np

def simulate_2msd(p, m1=10, m2=10, k1=500, c1=20, c2=5, d_max=0.5):
    k2, A, f, T, phi = p

    def x2(t):
        return A * np.sin(2 * np.pi * f * t + phi)

    def dx2(t):
        return A * 2 * np.pi * f * np.cos(2 * np.pi * f * t + phi)

    def ode(t, y):
        x1, v1 = y
        x2t, dx2t = x2(t), dx2(t)
        a1 = (-k1*x1 - c1*v1 + k2*(x2t - x1) + c2*(dx2t - v1)) / m1
        return [v1, a1]

    sol = solve_ivp(ode, [0, T], [0, 0], method='RK45',
                    dense_output=True, max_step=1e-3)

    t_eval = np.linspace(0, T, 1000)
    x1_vals = sol.sol(t_eval)[0]
    x2_vals = np.array([x2(t) for t in t_eval])

    # Hard constraints
    if np.any(x2_vals > d_max):          # x2 must not exceed d_max
        return -np.inf                    # infeasible — exclude from BO data
    
    max_outreach = np.max(x1_vals + x2_vals)
    return max_outreach                   # maximize this
```

> **Critical**: Infeasible runs (constraint violations) must **not** enter the GP training set. Return `-np.inf` or a large penalty and filter before calling `gp.fit()`.

---

## Step 2 — Bayesian Optimization Loop

### 2a. The Gaussian Process Surrogate

> **Slide key concept:** A GP is a distribution over functions. It provides both a **mean prediction μ(x)** and an **uncertainty estimate σ²(x)** at every point in parameter space — not just a point estimate.

The GP posterior after observing data D = {(p_i, y_i)} is:

```
μ(p*) = k(p*, P) [K(P,P) + σ_n²I]⁻¹ y
σ²(p*) = k(p*, p*) - k(p*, P) [K(P,P) + σ_n²I]⁻¹ k(P, p*)
```

**Why this matters for our project:** The GP tells us not just "what outreach do I expect at this p?" but also "how confident am I?" — this confidence drives exploration.

### 2b. Kernel Choice

> **Slide highlight:** The kernel encodes assumptions about function smoothness.

**Squared Exponential (RBF):**
```
k(xa, xb) = σ² · exp(−‖xa − xb‖² / 2l²)
```
- Produces infinitely differentiable functions — good if you expect smooth outreach landscape
- `l` (length-scale) controls how quickly correlation decays with distance in parameter space

**Matern kernel** (slides recommend for physical systems):
```
k(xa, xb) = Matern(ν, l)  # ν = 3/2 or 5/2 typical
```
- Allows rougher functions — often better for real physical simulators
- **Recommended for the 2MSD system** since dynamics may not be perfectly smooth in parameter space

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

kernel = Matern(length_scale=1.0, nu=2.5)
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                               normalize_y=True)
```

### 2c. Acquisition Function — Expected Improvement (EI)

> **Critical slide concept:** EI is the recommended acquisition function. It balances exploitation (query where μ is high) and exploration (query where σ is high).

**EI formula from slides:**
```
a_EI(x) = (f' − μ(x)) · Φ((f' − μ(x)) / σ(x))  +  σ(x) · φ((f' − μ(x)) / σ(x))
```

Where:
- `f'` = best observed value so far
- `Φ` = CDF of standard normal (exploitation term)
- `φ` = PDF of standard normal (exploration term)
- First term: reward for improvement over current best
- Second term: reward for uncertainty (explore)

> **Slide warning — why not PI?** Probability of Improvement only rewards whether improvement happens (binary), ignoring *how much* improvement. EI accounts for improvement magnitude, making it less prone to local minima. **Always use EI over PI for this project.**

```python
from scipy.stats import norm

def expected_improvement(p_candidates, gp, y_best, xi=0.01):
    mu, sigma = gp.predict(p_candidates, return_std=True)
    sigma = sigma.reshape(-1, 1).squeeze()
    mu = mu.squeeze()
    
    z = (mu - y_best - xi) / (sigma + 1e-9)
    ei = (mu - y_best - xi) * norm.cdf(z) + sigma * norm.pdf(z)
    ei[sigma < 1e-10] = 0.0
    return ei
```

The `xi` parameter controls exploitation-exploration tradeoff — start at 0.01, tune if needed.

### 2d. Full BO Loop (Algorithm 1 from slides)

> **Slide Algorithm 1 schema:**
> 1. Warmup: draw N_init random samples, evaluate simulator
> 2. Fit GP on initial data
> 3. Maximize acquisition function → next candidate p_next
> 4. Simulate p_next → get outreach y_next
> 5. Add (p_next, y_next) to dataset, update GP
> 6. Repeat steps 3–5 for N_iter iterations

```python
import numpy as np
from scipy.optimize import differential_evolution

# Parameter bounds: [k2, A, f, T, phi]
BOUNDS = [(100, 5000), (0, 0.5), (0.1, 10), (0.5, 10), (0, 2*np.pi)]

def run_bo(n_init=10, n_iter=50, d_max=0.5):
    # --- Warmup Phase ---
    p_samples = []
    y_samples = []
    
    rng = np.random.default_rng(42)
    init_points = rng.uniform(
        low=[b[0] for b in BOUNDS],
        high=[b[1] for b in BOUNDS],
        size=(n_init, len(BOUNDS))
    )
    
    for p in init_points:
        y = simulate_2msd(p, d_max=d_max)
        if np.isfinite(y):                # filter infeasible
            p_samples.append(p)
            y_samples.append(y)
    
    P = np.array(p_samples)
    Y = np.array(y_samples)
    
    kernel = Matern(length_scale=np.ones(len(BOUNDS)), nu=2.5)
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                   normalize_y=True)
    
    best_p, best_y = P[np.argmax(Y)], np.max(Y)
    
    # --- BO Iterations ---
    for i in range(n_iter):
        gp.fit(P, Y)
        
        # Maximize EI via global optimizer (avoids local maxima of acquisition)
        def neg_ei(p):
            return -expected_improvement(p.reshape(1, -1), gp, best_y)
        
        result = differential_evolution(neg_ei, BOUNDS, seed=i,
                                        maxiter=200, tol=1e-6)
        p_next = result.x
        
        y_next = simulate_2msd(p_next, d_max=d_max)
        
        if np.isfinite(y_next):
            P = np.vstack([P, p_next])
            Y = np.append(Y, y_next)
            if y_next > best_y:
                best_y, best_p = y_next, p_next
        
        print(f"Iter {i+1:3d} | best outreach = {best_y:.4f} m | p = {best_p}")
    
    return best_p, best_y, gp, P, Y
```

> **Slide insight:** Using `differential_evolution` (a global optimizer) to maximize EI prevents the acquisition function itself from getting stuck in local optima — important since EI can be multimodal.

---

## Step 3 — GP Surrogate Inverse (Query-Time)

After the BO sweep, you have a trained GP: `f: p → outreach`. To find p for a **new target d\***, invert the GP without running new simulations:

```python
from scipy.optimize import minimize

def find_params_for_target(d_star, gp, bounds, n_restarts=20):
    best_p, best_err = None, np.inf
    
    rng = np.random.default_rng(0)
    for _ in range(n_restarts):
        p0 = rng.uniform([b[0] for b in bounds], [b[1] for b in bounds])
        
        def objective(p):
            mu = gp.predict(p.reshape(1, -1))[0]
            return (mu - d_star) ** 2
        
        res = minimize(objective, p0, bounds=bounds, method='L-BFGS-B')
        if res.fun < best_err:
            best_err, best_p = res.fun, res.x
    
    return best_p
```

> **Key advantage:** GP inference is microseconds. This lets you sweep many d\* targets or build a lookup table without re-running the ODE solver.

---

## Step 4 — Optional Neural Network Inverse

Train a feedforward NN on the BO dataset D = {(p_i, y_i)} to map d\* → p directly. Useful for:
- Batch inference across many targets
- Warm-starting the GP inverse optimizer

```python
import torch
import torch.nn as nn

class InverseNet(nn.Module):
    def __init__(self, n_params=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, n_params)
        )
    
    def forward(self, d_star):
        return self.net(d_star)
```

Train with MSE loss: `p_pred` vs `p_true` from the BO dataset, input = outreach values `Y`, output = parameters `P`.

> **Note:** The NN is optional and works best when the BO dataset is large (≥ 100 points). With fewer points, stick to the GP inverse.

---

## Step 5 — Open-Loop Execution

Apply the found trajectory `x2(t) = A·sin(2πft + φ)` in open-loop. Since there is no feedback, the trajectory must satisfy all hard constraints by construction — verify before deployment:

```python
def validate_trajectory(p, d_max, v_max, a_max):
    k2, A, f, T, phi = p
    t = np.linspace(0, T, 10000)
    x2 = A * np.sin(2*np.pi*f*t + phi)
    dx2 = A * 2*np.pi*f * np.cos(2*np.pi*f*t + phi)
    ddx2 = -A * (2*np.pi*f)**2 * np.sin(2*np.pi*f*t + phi)
    
    assert np.max(np.abs(x2)) <= d_max,  "Position constraint violated"
    assert np.max(np.abs(dx2)) <= v_max, "Velocity constraint violated"
    assert np.max(np.abs(ddx2)) <= a_max,"Acceleration constraint violated"
    print("Trajectory is feasible.")
```

---

## Critical Points Summary

| Slide Concept | Why It Matters for This Project |
|---------------|--------------------------------|
| GP = mean + variance | Both are needed: mean guides exploitation, variance drives exploration |
| Matern > RBF for physical systems | 2MSD dynamics may not be infinitely smooth in parameter space |
| EI >> PI | PI ignores improvement magnitude → local minima; EI avoids this |
| Algorithm 1 warmup phase | Random init prevents GP from starting with pathological priors |
| BO dimensionality ≤ 20 | Our 5–6 param space is safe; BO will converge efficiently |
| Maximize EI globally | Use `differential_evolution`, not gradient descent, for acquisition optimization |
| Infeasible runs excluded | Adding invalid points corrupts GP fit — always filter before `gp.fit()` |

---

## Recommended Implementation Order

1. Implement and test `simulate_2msd()` — verify ODE output matches physics
2. Run 10 random samples to check cost function range and constraint frequency
3. Implement EI and verify it peaks near uncertain + promising regions on a 1D toy problem
4. Run full BO loop with n_init=10, n_iter=50 — plot convergence (best_y vs iteration)
5. Train GP inverse and validate against held-out simulator runs
6. (Optional) Train NN inverse on the final dataset
7. Validate the best trajectory against all hard constraints before execution

---

## Suggested Libraries

| Task | Library |
|------|---------|
| ODE simulation | `scipy.integrate.solve_ivp` |
| Gaussian Process | `sklearn.gaussian_process` or `botorch` |
| Acquisition optimization | `scipy.optimize.differential_evolution` |
| GP inverse | `scipy.optimize.minimize` (L-BFGS-B) |
| NN inverse | `torch.nn` |
| Visualization | `matplotlib` (plot GP posterior + BO convergence) |
