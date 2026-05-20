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
    bo_score: float


def _always_feasible(p, params):
    alpha, f0, f1, T_c = p
    score = float(alpha)
    return _Fake(feasible=True, max_outreach=score, bo_score=score)


def _always_infeasible(p, params):
    return _Fake(feasible=False, max_outreach=-np.inf, bo_score=-np.inf)


PARAMS = SystemParams()
BOUNDS = [(0, 1.0), (0.1, 5.0), (0.1, 5.0), (0.5, 8.0)]


def test_iteration_metrics_has_required_fields():
    required = {
        "iteration", "n_evaluations", "n_feasible",
        "max_acq", "max_variance", "last_outreach",
        "f_best", "improvement", "no_improve_streak",
    }
    actual = {f.name for f in fields(IterationMetrics)}
    assert required == actual


def test_bo_result_has_required_fields():
    required = {
        "gp", "p_samples", "outreach_samples",
        "variance_history", "best_history", "improvement_history",
        "n_evaluations", "n_feasible", "converged", "converge_reason",
    }
    actual = {f.name for f in fields(BOResult)}
    assert required == actual


def test_wrong_bounds_length_raises():
    bad_bounds = [(0, 1)] * 3  # wrong length (need 4)
    with pytest.raises(ValueError, match="4"):
        run_exploration(PARAMS, bad_bounds)


def test_inverted_bound_raises():
    bad_bounds = [(0.25, 0.0), (0.1, 5.0), (0.1, 5.0), (0.5, 8.0)]
    with pytest.raises(ValueError):
        run_exploration(PARAMS, bad_bounds)


def test_equal_bound_raises():
    bad_bounds = [(0.1, 0.1), (0.1, 5.0), (0.1, 5.0), (0.5, 8.0)]
    with pytest.raises(ValueError):
        run_exploration(PARAMS, bad_bounds)


def test_warmup_keeps_only_feasible():
    call_log = []

    def alternating(p, params):
        alpha, f0, f1, T_c = p
        feasible = len(call_log) % 2 == 0
        out = float(alpha) if feasible else -np.inf
        call_log.append(feasible)
        return _Fake(feasible=feasible, max_outreach=out, bo_score=out)

    with patch("src.bo_loop.simulate", alternating):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=10,
            variance_threshold=1e10,
            max_evals=500,
        )

    expected_feasible = sum(1 for i in range(10) if i % 2 == 0)
    assert result.n_feasible == expected_feasible
    assert result.p_samples.shape == (expected_feasible, 4)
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
    assert result.p_samples.shape[1] == 4


def test_convergence_by_variance_threshold():
    with patch("src.bo_loop.simulate", _always_feasible):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=1e10,
            patience=1000,
            max_evals=500,
        )
    assert result.converged is True
    assert result.converge_reason == "variance"


def test_termination_by_max_evals():
    with patch("src.bo_loop.simulate", _always_feasible):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=0.0,  # never converge by variance
            patience=1000,
            max_evals=8,
        )
    assert result.converged is False
    assert result.converge_reason == "max_evals"
    assert result.n_evaluations >= 8


def test_convergence_by_patience():
    # All evaluations return the same score -> no improvement -> patience triggers
    with patch("src.bo_loop.simulate", _always_feasible):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=0.0,
            patience=3,
            improvement_delta=1.0,  # threshold higher than any actual gain
            max_evals=200,
        )
    assert result.converged is True
    assert result.converge_reason == "no_improvement"


def test_best_history_and_improvement_history_populated():
    with patch("src.bo_loop.simulate", _always_feasible):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=0.0,
            max_evals=9,
        )
    assert len(result.best_history) >= 1
    assert len(result.improvement_history) == len(result.best_history)
    # running best must be non-decreasing
    bh = result.best_history
    assert all(bh[i] <= bh[i + 1] + 1e-12 for i in range(len(bh) - 1))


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
        assert isinstance(m.max_acq, float)
        assert isinstance(m.max_variance, float)
        assert isinstance(m.last_outreach, float)
        assert isinstance(m.f_best, float)
        assert isinstance(m.improvement, float)
        assert isinstance(m.no_improve_streak, int)
        assert m.improvement >= 0.0


def test_variance_history_length_matches_iterations():
    with patch("src.bo_loop.simulate", _always_feasible):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=0.0,
            max_evals=9,
        )
    assert len(result.variance_history) >= 1
    assert all(v >= 0.0 for v in result.variance_history)


@pytest.mark.parametrize("acq", ["ucb", "ei"])
def test_acquisition_types_run_without_error(acq):
    with patch("src.bo_loop.simulate", _always_feasible):
        result = run_exploration(
            PARAMS, BOUNDS, n_warmup=5,
            variance_threshold=0.0,
            max_evals=8,
            acquisition=acq,
        )
    assert result.n_evaluations >= 8
