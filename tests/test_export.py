import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.bo_loop import BOResult
from src.export import (
    FilteredDataset,
    INPUT_COLUMNS,
    OUTPUT_COLUMN,
    collect_hold_max_dataset,
    export_dataset,
    export_gp_surrogate,
)
from src.simulator import SimResult
from src.system import SystemParams


# ── Fixtures ─────────────────────────────────────────────────────────────────

PARAMS = SystemParams()
BOUNDS = [(0.2, 1.0), (0.1, 2.0), (1.0, 2.0), (0.3, 5.0)]


def _make_bo_result(p_samples, outreach_samples):
    return BOResult(
        gp=None,
        p_samples=np.array(p_samples),
        outreach_samples=np.array(outreach_samples),
        variance_history=[],
        best_history=[],
        improvement_history=[],
        n_evaluations=len(p_samples),
        n_feasible=len(p_samples),
        converged=True,
        converge_reason="no_improvement",
    )


def _make_sim(hold_max: float, chirp_max: float, feasible: bool = True) -> SimResult:
    T_c = 1.0
    T_total = 2.0
    t = np.linspace(0, T_total, 100)
    # craft outreach so hold peak = hold_max and chirp peak = chirp_max
    outreach = np.zeros_like(t)
    hold_idx = np.argmax(t > T_c)
    chirp_idx = hold_idx // 2
    outreach[hold_idx] = hold_max
    outreach[chirp_idx] = chirp_max
    return SimResult(
        t=t,
        x_b=np.zeros_like(t),
        x_r=np.zeros_like(t),
        outreach=outreach,
        feasible=feasible,
        max_outreach=hold_max,
        bo_score=hold_max * 0.9,
    )


# ── collect_hold_max_dataset ──────────────────────────────────────────────────

def test_hold_is_max_samples_kept():
    p = np.array([[0.5, 0.5, 1.5, 1.0]])
    bo = _make_bo_result(p, [0.3])

    with patch("src.export.simulate", return_value=_make_sim(hold_max=0.6, chirp_max=0.4)):
        ds = collect_hold_max_dataset(bo, PARAMS)

    assert ds.n_hold_is_max == 1
    assert ds.X.shape == (1, 4)
    assert np.isclose(ds.y[0], 0.6)


def test_chirp_higher_than_hold_excluded():
    p = np.array([[0.5, 0.5, 1.5, 1.0]])
    bo = _make_bo_result(p, [0.3])

    with patch("src.export.simulate", return_value=_make_sim(hold_max=0.4, chirp_max=0.7)):
        ds = collect_hold_max_dataset(bo, PARAMS)

    assert ds.n_hold_is_max == 0
    assert ds.X.shape == (0, 4)


def test_outreach_below_d_max_excluded():
    p = np.array([[0.5, 0.5, 1.5, 1.0]])
    bo = _make_bo_result(p, [0.3])

    # hold_max=0.4 < d_max=0.5 — never exceeded the limit, not an exploit
    with patch("src.export.simulate", return_value=_make_sim(hold_max=0.4, chirp_max=0.3)):
        ds = collect_hold_max_dataset(bo, PARAMS)

    assert ds.n_hold_is_max == 0


def test_outreach_exactly_at_d_max_excluded():
    p = np.array([[0.5, 0.5, 1.5, 1.0]])
    bo = _make_bo_result(p, [0.3])

    with patch("src.export.simulate", return_value=_make_sim(hold_max=0.5, chirp_max=0.3)):
        ds = collect_hold_max_dataset(bo, PARAMS)

    assert ds.n_hold_is_max == 0


def test_infeasible_sim_excluded():
    p = np.array([[0.5, 0.5, 1.5, 1.0]])
    bo = _make_bo_result(p, [0.3])

    with patch("src.export.simulate", return_value=_make_sim(hold_max=0.6, chirp_max=0.4, feasible=False)):
        ds = collect_hold_max_dataset(bo, PARAMS)

    assert ds.n_hold_is_max == 0


def test_n_bo_feasible_matches_p_samples():
    # T_c=1.0 for both so hold_mask is always non-empty in the mock SimResult
    p = np.array([[0.5, 0.5, 1.5, 1.0], [0.8, 0.3, 1.2, 1.0]])
    bo = _make_bo_result(p, [0.3, 0.5])

    sim_hold = _make_sim(hold_max=0.6, chirp_max=0.4)
    with patch("src.export.simulate", return_value=sim_hold):
        ds = collect_hold_max_dataset(bo, PARAMS)

    assert ds.n_bo_feasible == 2


def test_amplitude_positive():
    p = np.array([[0.5, 0.5, 1.5, 1.0]])
    bo = _make_bo_result(p, [0.3])

    with patch("src.export.simulate", return_value=_make_sim(hold_max=0.6, chirp_max=0.4)):
        ds = collect_hold_max_dataset(bo, PARAMS)

    assert ds.amplitude[0] > 0.0


# ── export_dataset ────────────────────────────────────────────────────────────

@pytest.fixture
def sample_dataset():
    return FilteredDataset(
        X=np.array([[0.5, 0.5, 1.5, 1.0], [0.8, 0.3, 1.2, 2.0]]),
        y=np.array([0.55, 0.72]),
        amplitude=np.array([0.1, 0.08]),
        bo_score=np.array([0.25, 0.6]),
        n_bo_feasible=5,
        n_hold_is_max=2,
    )


def test_csv_has_correct_headers(tmp_path, sample_dataset):
    export_dataset(sample_dataset, tmp_path)
    with open(tmp_path / "dataset.csv") as f:
        reader = csv.reader(f)
        headers = next(reader)
    assert headers[:4] == INPUT_COLUMNS
    assert OUTPUT_COLUMN in headers


def test_csv_row_count_matches_dataset(tmp_path, sample_dataset):
    export_dataset(sample_dataset, tmp_path)
    with open(tmp_path / "dataset.csv") as f:
        rows = list(csv.reader(f))
    # 1 header + N data rows
    assert len(rows) == sample_dataset.n_hold_is_max + 1


def test_npz_contains_X_and_y(tmp_path, sample_dataset):
    export_dataset(sample_dataset, tmp_path)
    data = np.load(tmp_path / "dataset.npz", allow_pickle=True)
    assert "X" in data
    assert "y" in data
    assert data["X"].shape == (sample_dataset.n_hold_is_max, 4)
    assert data["y"].shape == (sample_dataset.n_hold_is_max,)


def test_npz_X_matches_csv(tmp_path, sample_dataset):
    export_dataset(sample_dataset, tmp_path)
    npz = np.load(tmp_path / "dataset.npz")
    with open(tmp_path / "dataset.csv") as f:
        rows = list(csv.reader(f))[1:]  # skip header
    csv_X = np.array([[float(v) for v in r[:4]] for r in rows])
    np.testing.assert_allclose(npz["X"], csv_X, rtol=1e-6)


def test_empty_dataset_writes_csv_header_only(tmp_path):
    empty = FilteredDataset(
        X=np.empty((0, 4)), y=np.empty(0),
        amplitude=np.empty(0), bo_score=np.empty(0),
        n_bo_feasible=10, n_hold_is_max=0,
    )
    export_dataset(empty, tmp_path)
    with open(tmp_path / "dataset.csv") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 1  # header only


# ── export_gp_surrogate ───────────────────────────────────────────────────────

def _make_fitted_gp():
    from src.gp_model import build_gp, fit_gp
    X = np.array([[0.5, 0.5, 1.5, 1.0], [0.8, 0.3, 1.2, 2.0],
                  [0.3, 1.0, 1.8, 0.5], [0.6, 0.7, 1.3, 3.0]])
    y = np.array([0.4, 0.6, 0.3, 0.5])
    return fit_gp(build_gp(), X, y, BOUNDS)


def test_gp_json_is_valid(tmp_path):
    gp = _make_fitted_gp()
    export_gp_surrogate(gp, BOUNDS, tmp_path)
    with open(tmp_path / "gp_surrogate.json") as f:
        data = json.load(f)
    assert isinstance(data, dict)


def test_gp_json_has_required_keys(tmp_path):
    gp = _make_fitted_gp()
    export_gp_surrogate(gp, BOUNDS, tmp_path)
    with open(tmp_path / "gp_surrogate.json") as f:
        data = json.load(f)
    for key in ("kernel", "normalization", "bounds", "training_data", "dual_coefficients"):
        assert key in data, f"missing key: {key}"


def test_gp_json_training_data_count(tmp_path):
    gp = _make_fitted_gp()
    export_gp_surrogate(gp, BOUNDS, tmp_path)
    with open(tmp_path / "gp_surrogate.json") as f:
        data = json.load(f)
    assert data["training_data"]["n_points"] == 4
    assert len(data["training_data"]["X_original_space"]) == 4
    assert len(data["training_data"]["y"]) == 4


def test_gp_json_length_scales_dimensionality(tmp_path):
    gp = _make_fitted_gp()
    export_gp_surrogate(gp, BOUNDS, tmp_path)
    with open(tmp_path / "gp_surrogate.json") as f:
        data = json.load(f)
    # one length scale per input dimension
    assert len(data["kernel"]["length_scales_original_space"]) == 4
