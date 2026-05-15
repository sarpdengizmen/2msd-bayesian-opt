# BO Exploration Design — 2MSD Surrogate

**Date:** 2026-05-15
**Scope:** `src/gp_model.py`, `src/bo_loop.py`, `tests/test_gp_model.py`, `tests/test_bo_loop.py`

---

## Goal

Build a global GP surrogate that maps the trajectory parameter vector
`p = [k_r, A, f, T, φ]` to peak outreach `max_t[x_b(t) + x_r(t)]`.
The surrogate is used downstream for the GP inverse step: given a target
outreach `d*`, find the `p` that achieves it.

The strategy is **pure exploration** (Phase 1 only): maximize posterior
variance at each iteration to build a globally accurate surrogate, rather
than converging to a single optimum. Phase 2 exploitation is not implemented.

---

## Architecture

Two new modules added to `src/`, following the existing functional style:

```
src/
  gp_model.py    ← GP construction, fitting, next-sample search
  bo_loop.py     ← LHS warmup, exploration loop, BOResult assembly

tests/
  test_gp_model.py
  test_bo_loop.py
```

`requirements.txt` gains `scikit-learn`.

---

## Data Structures

Both dataclasses live in `bo_loop.py`.

### `IterationMetrics`

Passed to the user callback each iteration:

| Field | Type | Meaning |
|-------|------|---------|
| `iteration` | `int` | Current loop count (0-indexed) |
| `n_evaluations` | `int` | Total simulator calls so far (including infeasible) |
| `n_feasible` | `int` | Running count of feasible evaluations |
| `max_variance` | `float` | Max σ²(p) across parameter space this iteration |
| `last_outreach` | `float` | Raw outreach from this iteration's simulator call (`-inf` if infeasible) |

### `BOResult`

Returned when the loop finishes:

| Field | Type | Meaning |
|-------|------|---------|
| `gp` | `GaussianProcessRegressor` | Fitted surrogate, ready for inverse queries |
| `p_samples` | `ndarray (n_feasible, 5)` | All feasible parameter vectors evaluated |
| `outreach_samples` | `ndarray (n_feasible,)` | Corresponding outreach values |
| `max_variance_history` | `list[float]` | Max σ² recorded at each iteration |
| `n_evaluations` | `int` | Total simulator calls including infeasible |
| `n_feasible` | `int` | Number of feasible evaluations (rows in `p_samples`) |
| `converged` | `bool` | `True` if stopped by variance threshold, `False` if hit `max_evals` |

Only feasible `(p, outreach)` pairs enter `p_samples` and `outreach_samples`.
Infeasible evaluations are discarded silently but counted in `n_evaluations`.

---

## `gp_model.py`

Three public functions, no classes.

### `build_gp() -> GaussianProcessRegressor`

Constructs a sklearn GP with:
- Kernel: `ConstantKernel(1.0) * Matern(nu=2.5, length_scale_bounds=(1e-2, 1e4))`
- `n_restarts_optimizer=5` — restarts L-BFGS-B hyperparameter search to avoid local optima
- `normalize_y=True` — handles varying outreach scale across the parameter space

The Matern ν=2.5 kernel is preferred over RBF because physical ODE outputs
are not infinitely smooth — resonance effects and constraint boundaries
create kinks that RBF cannot represent faithfully.

The `length_scale_bounds` are **not adaptive**. They are fixed search bounds
passed to sklearn's internal hyperparameter optimizer (L-BFGS-B), which runs
once per `fit()` call to maximize log-marginal-likelihood. This is unrelated
to the BO loop.

### `fit_gp(gp: GaussianProcessRegressor, X: ndarray, y: ndarray) -> GaussianProcessRegressor`

Fits the GP on feasible data. Caller guarantees `X` shape `(n, 5)`,
`y` shape `(n,)`, all entries feasible. Returns the fitted GP.

### `next_sample(gp: GaussianProcessRegressor, bounds: list[tuple[float, float]], n_grid: int = 5000) -> tuple[ndarray, float]`

Finds `argmax σ(p)` and returns `(p_next, max_sigma_sq)`.

Approach: draw `n_grid` points uniformly at random within `bounds`,
evaluate `σ(p)` for all via a single vectorised sklearn call,
return the point with the highest σ and that σ² value.

- `p_next` is used by the loop to decide where to evaluate next
- `max_sigma_sq` is used by the loop for the convergence check

Both quantities come from the same grid evaluation — no redundant computation.

---

## `bo_loop.py`

### `run_exploration` — public entry point

```python
def run_exploration(
    params: SystemParams,
    bounds: list[tuple[float, float]],
    n_warmup: int = 20,
    variance_threshold: float = 1e-4,
    max_evals: int = 200,
    n_grid: int = 5000,
    v_max: float = np.inf,
    a_max: float = np.inf,
    callback: Callable[[IterationMetrics], None] | None = None,
) -> BOResult
```

### Flow

**1. Input validation**

- Raise `ValueError` if `len(bounds) != 5`
- Raise `ValueError` if any bound has `low >= high`

**2. Warmup — LHS**

- Draw `n_warmup` points via `scipy.stats.qmc.LatinHypercube(d=5).random(n=n_warmup)`
- Scale from `[0, 1]^5` to `bounds`
- Evaluate each through `simulate(p, params, v_max=v_max, a_max=a_max)`
- Collect only feasible results into the dataset

**3. Feasibility check**

- If `n_feasible < 3` after warmup: raise `RuntimeError` with message
  explaining the fix (increase `n_warmup` or narrow bounds).
  Three feasible points is the minimum for a Matern GP to have
  meaningful posterior structure.

**4. Initial GP fit**

- Call `build_gp()` then `fit_gp(gp, p_samples, outreach_samples)`

**5. Exploration loop**

Each iteration:

1. Call `next_sample(gp, bounds, n_grid)` → `(p_next, max_sigma_sq)`
2. Append `max_sigma_sq` to `max_variance_history`
3. If `max_sigma_sq < variance_threshold` → `converged = True`, break
4. Evaluate `simulate(p_next, params, v_max=v_max, a_max=a_max)`
5. Increment `n_evaluations`
6. If `n_evaluations >= max_evals` → `converged = False`, break
7. If feasible: append `(p_next, outreach)` to dataset, refit GP
8. Fire `callback(IterationMetrics(...))` if provided

The `max_evals` check (step 6) happens after incrementing, so `n_evaluations`
in `BOResult` always reflects the true total. The variance check (step 3)
happens before evaluating, so the terminating variance sample is not wasted
on a simulator call.

**6. Return `BOResult`**

Assemble from accumulated dataset and history.

---

## Infeasibility Handling

Infeasible simulator returns are **discarded entirely** from the GP dataset.
The GP never sees infeasible points. The `simulate()` analytical pre-check
filters obvious violations (amplitude, velocity, acceleration bounds) before
the ODE runs, so most infeasible cases cost only microseconds.

Infeasible evaluations still increment `n_evaluations` to prevent the loop
from running indefinitely if the feasible region is small.

---

## Error Handling

| Error | Type | Condition | Fix |
|-------|------|-----------|-----|
| Invalid bounds shape | `ValueError` | `len(bounds) != 5` | Pass 5 bound tuples |
| Invalid bound values | `ValueError` | Any `low >= high` | Ensure `low < high` for each |
| Too few feasible warmup samples | `RuntimeError` | `n_feasible < 3` after warmup | Increase `n_warmup` or narrow bounds |

No handling needed for sklearn GP refit — sklearn adds numerical jitter
internally and returns a usable GP even on borderline datasets.

---

## Integration with `main.py`

Replace the hardcoded `p` smoke test with a `run_exploration` call:

```python
from src.bo_loop import run_exploration, IterationMetrics

bounds = [(100, 5000), (0, params.d_max), (0.1, 10), (0.5, 10), (0, 2 * pi)]

def log(m: IterationMetrics) -> None:
    print(f"[{m.iteration:3d}] evals={m.n_evaluations}  "
          f"feasible={m.n_feasible}  max_var={m.max_variance:.4e}  "
          f"outreach={m.last_outreach:.4f}")

result = run_exploration(params, bounds, callback=log)
print(f"\nConverged: {result.converged}  "
      f"Evaluations: {result.n_evaluations}  "
      f"Feasible: {result.n_feasible}")
```

---

## Testing

### `tests/test_gp_model.py`

- `build_gp()` returns a GP with Matern ν=2.5 kernel
- `fit_gp()` on a small synthetic dataset produces finite mean predictions
- `next_sample()` returns a point within bounds and a non-negative `max_sigma_sq`

### `tests/test_bo_loop.py`

Uses a **fast mock simulator** (analytical function, no ODE) so tests
run in milliseconds.

- Warmup populates dataset with only feasible points
- Loop terminates when variance drops below threshold
- Loop terminates when `max_evals` is reached
- `BOResult` fields are shape-consistent (`p_samples.shape[0] == n_feasible == len(outreach_samples)`)
- Callback fires each iteration with all required fields
- `ValueError` raised on bad bounds
- `RuntimeError` raised when warmup yields fewer than 3 feasible samples
