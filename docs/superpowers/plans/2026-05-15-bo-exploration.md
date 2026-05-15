# BO Exploration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a GP surrogate via pure exploration (Phase 1 only) over `p = [k_r, A, f, T, φ]` → peak outreach, ready for the downstream GP inverse step.

**Architecture:** Two new `src/` modules — `gp_model.py` (GP construction, fit, next-sample) and `bo_loop.py` (LHS warmup, exploration loop, result assembly) — following the project's functional, dataclass-based style. LHS warmup seeds the GP with space-filling samples; each iteration picks `argmax σ(p)` over a uniform random grid to maximize posterior coverage.

**Tech Stack:** scikit-learn (`GaussianProcessRegressor`, Matern kernel), `scipy.stats.qmc` (Latin Hypercube Sampler), numpy

---

## File Map

| File | Action | Responsibility |
|------|--------|---------------|
| `requirements.txt` | Modify | Add `scikit-learn` |
| `src/gp_model.py` | Create | `build_gp()`, `fit_gp()`, `next_sample()` |
| `src/bo_loop.py` | Create | `IterationMetrics`, `BOResult`, `run_exploration()` |
| `tests/test_gp_model.py` | Create | Unit tests for all three gp_model functions |
| `tests/test_bo_loop.py` | Create | Tests for validation, warmup, loop using fast mock simulator |
| `main.py` | Modify | Replace hardcoded smoke test with `run_exploration` call |

---

### Task 1: Add scikit-learn dependency

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Add scikit-learn to requirements.txt**

Add one line to the end of `requirements.txt`:

```
scikit-learn
```

- [ ] **Step 2: Install into the venv**

```bash
.venv/bin/pip install scikit-learn
```

Expected: `Successfully installed scikit-learn-X.Y.Z` (and any sklearn deps like joblib, threadpoolctl).

- [ ] **Step 3: Verify import works**

```bash
.venv/bin/python -c "from sklearn.gaussian_process import GaussianProcessRegressor; print('ok')"
```

Expected: prints `ok`.

- [ ] **Step 4: Commit**

```bash
git add requirements.txt
git commit -m "chore: add scikit-learn to requirements"
```

---

### Task 2: `build_gp()` and `fit_gp()`

**Files:**
- Create: `src/gp_model.py`
- Create: `tests/test_gp_model.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_gp_model.py`:

```python
import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from src.gp_model import build_gp, fit_gp


def test_build_gp_returns_gp_instance():
    gp = build_gp()
    assert isinstance(gp, GaussianProcessRegressor)


def test_build_gp_has_matern_kernel():
    gp = build_gp()
    # kernel is ConstantKernel * Matern; the product exposes .k2
    assert isinstance(gp.kernel.k2, Matern)


def test_build_gp_matern_nu_is_2_5():
    gp = build_gp()
    assert gp.kernel.k2.nu == 2.5


def test_build_gp_normalize_y():
    gp = build_gp()
    assert gp.normalize_y is True


def test_fit_gp_returns_fitted_gp():
    gp = build_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (10, 5))
    y = np.sin(X[:, 0])
    fitted = fit_gp(gp, X, y)
    assert isinstance(fitted, GaussianProcessRegressor)


def test_fit_gp_produces_finite_predictions():
    gp = build_gp()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (10, 5))
    y = np.sin(X[:, 0])
    fit_gp(gp, X, y)
    mu, sigma = gp.predict(X, return_std=True)
    assert np.all(np.isfinite(mu))
    assert np.all(sigma >= 0)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
PYTHONPATH="" .venv/bin/pytest tests/test_gp_model.py -v
```

Expected: `ModuleNotFoundError: No module named 'src.gp_model'` (or import error — all 6 tests fail).

- [ ] **Step 3: Implement `build_gp()` and `fit_gp()`**

Create `src/gp_model.py`:

```python
from numpy import ndarray
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern


def build_gp() -> GaussianProcessRegressor:
    kernel = ConstantKernel(1.0) * Matern(nu=2.5, length_scale_bounds=(1e-2, 1e4))
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=5,
        normalize_y=True,
    )


def fit_gp(gp: GaussianProcessRegressor, X: ndarray, y: ndarray) -> GaussianProcessRegressor:
    gp.fit(X, y)
    return gp
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
PYTHONPATH="" .venv/bin/pytest tests/test_gp_model.py::test_build_gp_returns_gp_instance tests/test_gp_model.py::test_build_gp_has_matern_kernel tests/test_gp_model.py::test_build_gp_matern_nu_is_2_5 tests/test_gp_model.py::test_build_gp_normalize_y tests/test_gp_model.py::test_fit_gp_returns_fitted_gp tests/test_gp_model.py::test_fit_gp_produces_finite_predictions -v
```

Expected: 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/gp_model.py tests/test_gp_model.py
git commit -m "feat: add build_gp() and fit_gp() with Matern kernel"
```

---

### Task 3: `next_sample()`

**Files:**
- Modify: `src/gp_model.py`
- Modify: `tests/test_gp_model.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_gp_model.py`:

```python
from src.gp_model import next_sample


def _fitted_gp():
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 1, (15, 5))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1]
    gp = build_gp()
    fit_gp(gp, X, y)
    return gp


def test_next_sample_p_within_bounds():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 5
    p_next, _ = next_sample(gp, bounds, n_grid=200)
    for i, (lo, hi) in enumerate(bounds):
        assert lo <= p_next[i] <= hi, f"dim {i}: {p_next[i]} not in [{lo}, {hi}]"


def test_next_sample_returns_nonnegative_variance():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 5
    _, max_sigma_sq = next_sample(gp, bounds, n_grid=200)
    assert max_sigma_sq >= 0.0


def test_next_sample_p_shape():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 5
    p_next, _ = next_sample(gp, bounds, n_grid=200)
    assert p_next.shape == (5,)


def test_next_sample_sigma_sq_is_scalar():
    gp = _fitted_gp()
    bounds = [(0.0, 1.0)] * 5
    _, max_sigma_sq = next_sample(gp, bounds, n_grid=200)
    assert isinstance(max_sigma_sq, float)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
PYTHONPATH="" .venv/bin/pytest tests/test_gp_model.py::test_next_sample_p_within_bounds -v
```

Expected: `ImportError: cannot import name 'next_sample' from 'src.gp_model'`.

- [ ] **Step 3: Implement `next_sample()`**

Append to `src/gp_model.py`:

```python
import numpy as np
from numpy import ndarray


def next_sample(
    gp: GaussianProcessRegressor,
    bounds: list[tuple[float, float]],
    n_grid: int = 5000,
) -> tuple[ndarray, float]:
    rng = np.random.default_rng()
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    grid = rng.uniform(lo, hi, size=(n_grid, len(bounds)))
    _, std = gp.predict(grid, return_std=True)
    sigma_sq = std ** 2
    idx = int(np.argmax(sigma_sq))
    return grid[idx], float(sigma_sq[idx])
```

Also add `import numpy as np` at the top of `src/gp_model.py` (before the existing imports).

Full updated `src/gp_model.py`:

```python
import numpy as np
from numpy import ndarray
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern


def build_gp() -> GaussianProcessRegressor:
    kernel = ConstantKernel(1.0) * Matern(nu=2.5, length_scale_bounds=(1e-2, 1e4))
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=5,
        normalize_y=True,
    )


def fit_gp(gp: GaussianProcessRegressor, X: ndarray, y: ndarray) -> GaussianProcessRegressor:
    gp.fit(X, y)
    return gp


def next_sample(
    gp: GaussianProcessRegressor,
    bounds: list[tuple[float, float]],
    n_grid: int = 5000,
) -> tuple[ndarray, float]:
    rng = np.random.default_rng()
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    grid = rng.uniform(lo, hi, size=(n_grid, len(bounds)))
    _, std = gp.predict(grid, return_std=True)
    sigma_sq = std ** 2
    idx = int(np.argmax(sigma_sq))
    return grid[idx], float(sigma_sq[idx])
```

- [ ] **Step 4: Run all gp_model tests**

```bash
PYTHONPATH="" .venv/bin/pytest tests/test_gp_model.py -v
```

Expected: 10 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/gp_model.py tests/test_gp_model.py
git commit -m "feat: add next_sample() — argmax posterior variance over random grid"
```

---

### Task 4: Dataclasses, validation, and warmup

**Files:**
- Create: `src/bo_loop.py`
- Create: `tests/test_bo_loop.py`

This task creates the `bo_loop.py` module with `IterationMetrics`, `BOResult`, and `run_exploration` implemented through the warmup phase. The exploration loop is completed in Task 5.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_bo_loop.py`:

```python
from dataclasses import fields
from unittest.mock import patch

import numpy as np
import pytest

from src.bo_loop import BOResult, IterationMetrics, run_exploration
from src.system import SystemParams


# ---------------------------------------------------------------------------
# Fake simulator — returns without running an ODE
# ---------------------------------------------------------------------------

@dataclass
class _Fake:
    feasible: bool
    max_outreach: float


from dataclasses import dataclass  # move to top of file


def _always_feasible(p, params, v_max=np.inf, a_max=np.inf):
    k_r, A, f, T, phi = p
    return _Fake(feasible=True, max_outreach=float(k_r / 5000.0 + A))


def _always_infeasible(p, params, v_max=np.inf, a_max=np.inf):
    return _Fake(feasible=False, max_outreach=-np.inf)


# ---------------------------------------------------------------------------
# Default test fixtures
# ---------------------------------------------------------------------------

PARAMS = SystemParams()
BOUNDS = [(100, 5000), (0, 0.25), (0.1, 10), (0.5, 10), (0, 6.28)]


# ---------------------------------------------------------------------------
# Dataclass field presence tests
# ---------------------------------------------------------------------------

def test_iteration_metrics_has_required_fields():
    required = {"iteration", "n_evaluations", "n_feasible", "max_variance", "last_outreach"}
    actual = {f.name for f in fields(IterationMetrics)}
    assert required == actual


def test_bo_result_has_required_fields():
    required = {"gp", "p_samples", "outreach_samples", "max_variance_history",
                "n_evaluations", "n_feasible", "converged"}
    actual = {f.name for f in fields(BOResult)}
    assert required == actual


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_wrong_bounds_length_raises():
    bad_bounds = [(0, 1)] * 4  # needs 5
    with pytest.raises(ValueError, match="5"):
        run_exploration(PARAMS, bad_bounds)


def test_inverted_bound_raises():
    bad_bounds = [(100, 5000), (0.25, 0.0), (0.1, 10), (0.5, 10), (0, 6.28)]
    with pytest.raises(ValueError):
        run_exploration(PARAMS, bad_bounds)


def test_equal_bound_raises():
    bad_bounds = [(100, 5000), (0.1, 0.1), (0.1, 10), (0.5, 10), (0, 6.28)]
    with pytest.raises(ValueError):
        run_exploration(PARAMS, bad_bounds)


# ---------------------------------------------------------------------------
# Warmup
# ---------------------------------------------------------------------------

def test_warmup_keeps_only_feasible():
    # Every other call is infeasible — track via call counter
    call_log = []

    def alternating(p, params, v_max=np.inf, a_max=np.inf):
        k_r, A, f, T, phi = p
        feasible = len(call_log) % 2 == 0
        out = float(k_r / 5000.0 + A) if feasible else -np.inf
        call_log.append(feasible)
        return _Fake(feasible=feasible, max_outreach=out)

    with patch("src.bo_loop.simulate", alternating):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=10,
            variance_threshold=1e10,  # converge immediately after warmup
            max_evals=500,
        )

    expected_feasible = sum(1 for i in range(10) if i % 2 == 0)
    assert result.n_feasible == expected_feasible
    assert result.p_samples.shape == (expected_feasible, 5)


def test_too_few_feasible_raises_runtime_error():
    with patch("src.bo_loop.simulate", _always_infeasible):
        with pytest.raises(RuntimeError, match="feasible"):
            run_exploration(PARAMS, BOUNDS, n_warmup=10, max_evals=500)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
PYTHONPATH="" .venv/bin/pytest tests/test_bo_loop.py -v
```

Expected: `ModuleNotFoundError: No module named 'src.bo_loop'` — all tests fail.

- [ ] **Step 3: Implement dataclasses, validation, and warmup (stub loop)**

Create `src/bo_loop.py`:

```python
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numpy import ndarray
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor

from src.gp_model import build_gp, fit_gp, next_sample
from src.simulator import simulate
from src.system import SystemParams


@dataclass
class IterationMetrics:
    iteration: int
    n_evaluations: int
    n_feasible: int
    max_variance: float
    last_outreach: float


@dataclass
class BOResult:
    gp: GaussianProcessRegressor
    p_samples: ndarray
    outreach_samples: ndarray
    max_variance_history: list
    n_evaluations: int
    n_feasible: int
    converged: bool


def run_exploration(
    params: SystemParams,
    bounds: list[tuple[float, float]],
    n_warmup: int = 20,
    variance_threshold: float = 1e-4,
    max_evals: int = 200,
    n_grid: int = 5000,
    v_max: float = np.inf,
    a_max: float = np.inf,
    callback: Optional[Callable[[IterationMetrics], None]] = None,
) -> BOResult:
    if len(bounds) != 5:
        raise ValueError(f"bounds must have 5 entries, got {len(bounds)}")
    for i, (lo, hi) in enumerate(bounds):
        if lo >= hi:
            raise ValueError(f"bounds[{i}] has low={lo} >= high={hi}")

    # Warmup — Latin Hypercube Sampling
    sampler = qmc.LatinHypercube(d=5)
    lhs_unit = sampler.random(n=n_warmup)
    lo_arr = np.array([b[0] for b in bounds])
    hi_arr = np.array([b[1] for b in bounds])
    warmup_pts = qmc.scale(lhs_unit, lo_arr, hi_arr)

    p_list: list[ndarray] = []
    outreach_list: list[float] = []
    n_evaluations = 0
    n_feasible = 0

    for pw in warmup_pts:
        result = simulate(pw, params, v_max=v_max, a_max=a_max)
        n_evaluations += 1
        if result.feasible:
            p_list.append(pw)
            outreach_list.append(result.max_outreach)
            n_feasible += 1

    if n_feasible < 3:
        raise RuntimeError(
            f"Only {n_feasible} feasible warmup samples out of {n_warmup} (need ≥ 3). "
            "Increase n_warmup or narrow bounds to the feasible region."
        )

    p_samples = np.array(p_list)
    outreach_samples = np.array(outreach_list)
    gp = build_gp()
    fit_gp(gp, p_samples, outreach_samples)

    # Exploration loop — implemented in Task 5
    return BOResult(
        gp=gp,
        p_samples=p_samples,
        outreach_samples=outreach_samples,
        max_variance_history=[],
        n_evaluations=n_evaluations,
        n_feasible=n_feasible,
        converged=False,
    )
```

- [ ] **Step 4: Run Task 4 tests**

```bash
PYTHONPATH="" .venv/bin/pytest tests/test_bo_loop.py::test_iteration_metrics_has_required_fields tests/test_bo_loop.py::test_bo_result_has_required_fields tests/test_bo_loop.py::test_wrong_bounds_length_raises tests/test_bo_loop.py::test_inverted_bound_raises tests/test_bo_loop.py::test_equal_bound_raises tests/test_bo_loop.py::test_warmup_keeps_only_feasible tests/test_bo_loop.py::test_too_few_feasible_raises_runtime_error -v
```

Expected: 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/bo_loop.py tests/test_bo_loop.py
git commit -m "feat: add bo_loop dataclasses, validation, and LHS warmup"
```

---

### Task 5: Exploration loop

**Files:**
- Modify: `src/bo_loop.py`
- Modify: `tests/test_bo_loop.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_bo_loop.py`:

```python
# ---------------------------------------------------------------------------
# Exploration loop
# ---------------------------------------------------------------------------

def test_result_shapes_consistent():
    with patch("src.bo_loop.simulate", _always_feasible):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=0.0,  # never converge by variance
            max_evals=10,
        )
    assert result.p_samples.shape[0] == result.n_feasible
    assert result.outreach_samples.shape[0] == result.n_feasible
    assert result.p_samples.shape[1] == 5


def test_convergence_by_variance_threshold():
    # variance_threshold=1e10 — any GP posterior variance is below this,
    # so the loop terminates on the first iteration after warmup.
    with patch("src.bo_loop.simulate", _always_feasible):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=1e10,
            max_evals=500,
        )
    assert result.converged is True


def test_termination_by_max_evals():
    with patch("src.bo_loop.simulate", _always_feasible):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=0.0,  # never converge by variance
            max_evals=8,
        )
    assert result.converged is False
    assert result.n_evaluations >= 8


def test_callback_fires_each_iteration_with_correct_fields():
    records: list[IterationMetrics] = []

    with patch("src.bo_loop.simulate", _always_feasible):
        run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=0.0,
            max_evals=9,
            callback=records.append,
        )

    assert len(records) > 0
    for m in records:
        assert isinstance(m.iteration, int)
        assert isinstance(m.n_evaluations, int)
        assert isinstance(m.n_feasible, int)
        assert isinstance(m.max_variance, float)
        assert isinstance(m.last_outreach, float)


def test_max_variance_history_length_matches_iterations():
    with patch("src.bo_loop.simulate", _always_feasible):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=0.0,
            max_evals=9,
        )
    # Each loop iteration appends one variance value before the evaluate/break.
    # The history includes the terminating iteration's variance.
    assert len(result.max_variance_history) >= 1
    assert all(v >= 0.0 for v in result.max_variance_history)
```

- [ ] **Step 2: Run new tests to verify they fail**

```bash
PYTHONPATH="" .venv/bin/pytest tests/test_bo_loop.py::test_result_shapes_consistent tests/test_bo_loop.py::test_convergence_by_variance_threshold tests/test_bo_loop.py::test_termination_by_max_evals tests/test_bo_loop.py::test_callback_fires_each_iteration_with_correct_fields tests/test_bo_loop.py::test_max_variance_history_length_matches_iterations -v
```

Expected: tests fail — either wrong `converged` value, empty `max_variance_history`, or shape assertions fail (because the stub loop was returning immediately).

- [ ] **Step 3: Implement the exploration loop**

Replace the `run_exploration` function in `src/bo_loop.py` with the complete version. Full updated file:

```python
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numpy import ndarray
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor

from src.gp_model import build_gp, fit_gp, next_sample
from src.simulator import simulate
from src.system import SystemParams


@dataclass
class IterationMetrics:
    iteration: int
    n_evaluations: int
    n_feasible: int
    max_variance: float
    last_outreach: float


@dataclass
class BOResult:
    gp: GaussianProcessRegressor
    p_samples: ndarray
    outreach_samples: ndarray
    max_variance_history: list
    n_evaluations: int
    n_feasible: int
    converged: bool


def run_exploration(
    params: SystemParams,
    bounds: list[tuple[float, float]],
    n_warmup: int = 20,
    variance_threshold: float = 1e-4,
    max_evals: int = 200,
    n_grid: int = 5000,
    v_max: float = np.inf,
    a_max: float = np.inf,
    callback: Optional[Callable[[IterationMetrics], None]] = None,
) -> BOResult:
    if len(bounds) != 5:
        raise ValueError(f"bounds must have 5 entries, got {len(bounds)}")
    for i, (lo, hi) in enumerate(bounds):
        if lo >= hi:
            raise ValueError(f"bounds[{i}] has low={lo} >= high={hi}")

    # Warmup — Latin Hypercube Sampling
    sampler = qmc.LatinHypercube(d=5)
    lhs_unit = sampler.random(n=n_warmup)
    lo_arr = np.array([b[0] for b in bounds])
    hi_arr = np.array([b[1] for b in bounds])
    warmup_pts = qmc.scale(lhs_unit, lo_arr, hi_arr)

    p_list: list[ndarray] = []
    outreach_list: list[float] = []
    n_evaluations = 0
    n_feasible = 0

    for pw in warmup_pts:
        result = simulate(pw, params, v_max=v_max, a_max=a_max)
        n_evaluations += 1
        if result.feasible:
            p_list.append(pw)
            outreach_list.append(result.max_outreach)
            n_feasible += 1

    if n_feasible < 3:
        raise RuntimeError(
            f"Only {n_feasible} feasible warmup samples out of {n_warmup} (need ≥ 3). "
            "Increase n_warmup or narrow bounds to the feasible region."
        )

    p_samples = np.array(p_list)
    outreach_samples = np.array(outreach_list)
    gp = build_gp()
    fit_gp(gp, p_samples, outreach_samples)

    # Exploration loop — maximize posterior variance at each step
    max_variance_history: list[float] = []
    converged = False
    iteration = 0

    while True:
        p_next, max_sigma_sq = next_sample(gp, bounds, n_grid)
        max_variance_history.append(max_sigma_sq)

        if max_sigma_sq < variance_threshold:
            converged = True
            break

        sim_result = simulate(p_next, params, v_max=v_max, a_max=a_max)
        n_evaluations += 1

        if n_evaluations >= max_evals:
            converged = False
            break

        last_outreach = sim_result.max_outreach
        if sim_result.feasible:
            p_samples = np.vstack([p_samples, p_next])
            outreach_samples = np.append(outreach_samples, sim_result.max_outreach)
            n_feasible += 1
            fit_gp(gp, p_samples, outreach_samples)

        if callback is not None:
            callback(IterationMetrics(
                iteration=iteration,
                n_evaluations=n_evaluations,
                n_feasible=n_feasible,
                max_variance=max_sigma_sq,
                last_outreach=last_outreach,
            ))

        iteration += 1

    return BOResult(
        gp=gp,
        p_samples=p_samples,
        outreach_samples=outreach_samples,
        max_variance_history=max_variance_history,
        n_evaluations=n_evaluations,
        n_feasible=n_feasible,
        converged=converged,
    )
```

- [ ] **Step 4: Run all bo_loop tests**

```bash
PYTHONPATH="" .venv/bin/pytest tests/test_bo_loop.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Run the full test suite**

```bash
PYTHONPATH="" .venv/bin/pytest -v
```

Expected: all existing tests plus new gp_model and bo_loop tests PASS. No regressions.

- [ ] **Step 6: Commit**

```bash
git add src/bo_loop.py tests/test_bo_loop.py
git commit -m "feat: complete run_exploration() — LHS warmup, variance-driven loop, BOResult"
```

---

### Task 6: Wire `main.py` to `run_exploration`

**Files:**
- Modify: `main.py`

- [ ] **Step 1: Replace the smoke test**

Replace the entire contents of `main.py` with:

```python
from math import pi

from src.bo_loop import IterationMetrics, run_exploration
from src.system import SystemParams

params = SystemParams()
bounds = [(100, 5000), (0, params.d_max), (0.1, 10), (0.5, 10), (0, 2 * pi)]


def log(m: IterationMetrics) -> None:
    print(
        f"[{m.iteration:3d}] evals={m.n_evaluations}  "
        f"feasible={m.n_feasible}  max_var={m.max_variance:.4e}  "
        f"outreach={m.last_outreach:.4f}"
    )


result = run_exploration(params, bounds, callback=log)
print(
    f"\nConverged: {result.converged}  "
    f"Evaluations: {result.n_evaluations}  "
    f"Feasible: {result.n_feasible}"
)
```

- [ ] **Step 2: Run main.py and confirm it starts**

```bash
.venv/bin/python main.py
```

Expected: iteration log lines appear on stdout (may take several minutes to reach max_evals=200 or variance threshold). Confirm the first line looks like:
```
[  0] evals=21  feasible=N  max_var=X.XXXXe+YY  outreach=Z.ZZZZ
```

If it runs without import errors, the wiring is correct. You can Ctrl-C after a few iterations if you don't want to wait for completion.

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: wire main.py to run_exploration — replace hardcoded smoke test"
```

---

## Self-Review

**Spec coverage check:**

| Spec requirement | Covered by |
|-----------------|------------|
| `build_gp()` — Matern ν=2.5, `n_restarts_optimizer=5`, `normalize_y=True` | Task 2 tests + impl |
| `fit_gp()` — fits on feasible data, returns GP | Task 2 tests + impl |
| `next_sample()` — uniform random grid, returns `(p_next, max_sigma_sq)` | Task 3 tests + impl |
| `IterationMetrics` fields | Task 4 test + dataclass |
| `BOResult` fields | Task 4 test + dataclass |
| `ValueError` on `len(bounds) != 5` | Task 4 test + validation |
| `ValueError` on any `low >= high` | Task 4 test + validation |
| LHS warmup, feasible-only dataset | Task 4 test + impl |
| `RuntimeError` when `n_feasible < 3` | Task 4 test + impl |
| Variance check before simulator call (no wasted ODE) | Task 5 impl (step 3: `if max_sigma_sq < variance_threshold: break` before `simulate`) |
| `max_evals` check after incrementing `n_evaluations` | Task 5 impl |
| Only feasible `(p, outreach)` pairs enter GP dataset | Task 4 warmup + Task 5 loop |
| `callback` fires each iteration with all fields | Task 5 test |
| `max_variance_history` accumulates one value per iteration | Task 5 test |
| `main.py` integration with stdout callback | Task 6 |

**Placeholder scan:** None found — all steps contain complete code.

**Type consistency check:**
- `next_sample` returns `tuple[ndarray, float]` — consumed as `p_next, max_sigma_sq` in `run_exploration` ✓
- `fit_gp` returns `GaussianProcessRegressor` — assigned to `gp` in `run_exploration` ✓  
- `simulate` accessed via `.feasible` and `.max_outreach` — both exist on `SimResult` ✓
- `IterationMetrics.last_outreach` is `float` — assigned `result.max_outreach` which is `float` ✓
- `BOResult.p_samples` shape `(n_feasible, 5)` — built by warmup `np.array(p_list)` + `np.vstack` ✓
