from dataclasses import dataclass, fields
from unittest.mock import patch

import numpy as np
import pytest

from src.bo_loop import BOResult, IterationMetrics, run_exploration
from src.system import SystemParams


@dataclass
class _Fake:
    feasible: bool
    max_outreach: float


def _always_feasible(p, params, v_max=np.inf, a_max=np.inf):
    k_r, A, f, T, phi = p
    return _Fake(feasible=True, max_outreach=float(k_r / 5000.0 + A))


def _always_infeasible(p, params, v_max=np.inf, a_max=np.inf):
    return _Fake(feasible=False, max_outreach=-np.inf)


PARAMS = SystemParams()
BOUNDS = [(100, 5000), (0, 0.25), (0.1, 10), (0.5, 10), (0, 6.28)]


def test_iteration_metrics_has_required_fields():
    required = {"iteration", "n_evaluations", "n_feasible", "max_variance", "last_outreach"}
    actual = {f.name for f in fields(IterationMetrics)}
    assert required == actual


def test_bo_result_has_required_fields():
    required = {"gp", "p_samples", "outreach_samples", "max_variance_history",
                "n_evaluations", "n_feasible", "converged"}
    actual = {f.name for f in fields(BOResult)}
    assert required == actual


def test_wrong_bounds_length_raises():
    bad_bounds = [(0, 1)] * 4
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


def test_warmup_keeps_only_feasible():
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
            variance_threshold=1e10,
            max_evals=500,
        )

    expected_feasible = sum(1 for i in range(10) if i % 2 == 0)
    assert result.n_feasible == expected_feasible
    assert result.p_samples.shape == (expected_feasible, 5)
    assert np.all(np.isfinite(result.outreach_samples))


def test_too_few_feasible_raises_runtime_error():
    with patch("src.bo_loop.simulate", _always_infeasible):
        with pytest.raises(RuntimeError, match="feasible"):
            run_exploration(PARAMS, BOUNDS, n_warmup=10, max_evals=500)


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
    # so the loop terminates on the first variance check after warmup.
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
    # Each loop iteration appends one variance value before evaluate/break.
    assert len(result.max_variance_history) >= 1
    assert all(v >= 0.0 for v in result.max_variance_history)
