"""Export BO results to human- and machine-readable formats for NN training.

CSV / NPZ  — filtered feasible samples where the hold phase is the global
             outreach maximum.  These are the clean (p → max_outreach) pairs
             a NN should learn.

JSON       — GP surrogate hyperparameters plus the full training set in the
             original parameter space so the surrogate can be reconstructed or
             audited without a Python environment.
"""

import csv
import json
from dataclasses import dataclass
from math import pi
from pathlib import Path

import numpy as np
from numpy import ndarray
from sklearn.gaussian_process import GaussianProcessRegressor

from src.bo_loop import BOResult
from src.simulator import simulate
from src.system import SystemParams

# Column order used in CSV and in the NPZ 'X' array.
INPUT_COLUMNS = ["alpha", "f0_hz", "f1_hz", "T_c_s"]
OUTPUT_COLUMN = "max_outreach_m"


@dataclass
class FilteredDataset:
    X: ndarray             # (N, 4)  NN inputs  [alpha, f0, f1, T_c]
    y: ndarray             # (N,)    NN target   max hold-phase outreach (m)
    amplitude: ndarray     # (N,)    derived A — useful feature / sanity check
    bo_score: ndarray      # (N,)    shaped BO objective (for reference only)
    n_bo_feasible: int     # total feasible samples the BO collected
    n_hold_is_max: int     # samples that passed the hold-is-max filter (= N)


def _compute_amplitude(p: ndarray, params: SystemParams) -> float:
    """Replicate the amplitude formula from simulator.py."""
    alpha, f0, f1 = float(p[0]), float(p[1]), float(p[2])
    f_max = max(f0, f1, 1e-6)
    omega_max = 2 * pi * f_max
    A_max = min(
        params.d_max / 2,
        params.v_max / omega_max,
        params.a_max / omega_max ** 2,
    )
    return alpha * A_max


def collect_hold_max_dataset(
    bo_result: BOResult,
    params: SystemParams,
) -> FilteredDataset:
    """Re-simulate every feasible BO sample; keep only hold-is-global-max rows."""
    rows_X: list[ndarray] = []
    rows_A: list[float] = []
    rows_outreach: list[float] = []
    rows_bo_score: list[float] = []

    n_bo_feasible = len(bo_result.p_samples)

    for p in bo_result.p_samples:
        sim = simulate(p, params)
        if not sim.feasible:
            continue

        T_c = float(p[3])
        hold_mask = sim.t > T_c
        chirp_mask = ~hold_mask
        hold_max = float(np.max(sim.outreach[hold_mask]))
        chirp_max = float(np.max(sim.outreach[chirp_mask]))

        if hold_max < chirp_max:
            continue  # peak during chirp — BO penalised this, exclude from NN data
        if hold_max <= params.d_max:
            continue  # outreach never exceeded d_max — not an exploit, exclude

        rows_X.append(p.copy())
        rows_A.append(_compute_amplitude(p, params))
        rows_outreach.append(hold_max)
        rows_bo_score.append(sim.bo_score)

    n = len(rows_X)
    return FilteredDataset(
        X=np.array(rows_X) if n else np.empty((0, 4)),
        y=np.array(rows_outreach) if n else np.empty(0),
        amplitude=np.array(rows_A) if n else np.empty(0),
        bo_score=np.array(rows_bo_score) if n else np.empty(0),
        n_bo_feasible=n_bo_feasible,
        n_hold_is_max=n,
    )


def export_dataset(dataset: FilteredDataset, output_dir: Path) -> None:
    """Write dataset.csv and dataset.npz."""
    output_dir.mkdir(parents=True, exist_ok=True)
    n = dataset.n_hold_is_max

    # ── CSV (human + machine readable) ───────────────────────────────────────
    csv_path = output_dir / "dataset.csv"
    headers = INPUT_COLUMNS + ["amplitude_m", OUTPUT_COLUMN, "bo_score"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i in range(n):
            row = [
                *dataset.X[i],
                dataset.amplitude[i],
                dataset.y[i],
                dataset.bo_score[i],
            ]
            writer.writerow([f"{v:.8g}" for v in row])

    # ── NPZ (fast numpy loading for NN training) ──────────────────────────────
    npz_path = output_dir / "dataset.npz"
    np.savez(
        npz_path,
        X=dataset.X,
        y=dataset.y,
        amplitude=dataset.amplitude,
        bo_score=dataset.bo_score,
        input_columns=np.array(INPUT_COLUMNS),
        output_column=np.array(OUTPUT_COLUMN),
    )

    print(f"  Dataset  {n}/{dataset.n_bo_feasible} samples (hold-is-max / BO feasible)")
    print(f"  CSV  →  {csv_path}")
    print(f"  NPZ  →  {npz_path}")
    if n:
        print(f"  y range  [{dataset.y.min():.4f}, {dataset.y.max():.4f}] m")


def export_gp_surrogate(
    gp: GaussianProcessRegressor,
    bounds: list[tuple[float, float]],
    output_dir: Path,
) -> None:
    """Write gp_surrogate.json — kernel params + full training set in original space."""
    output_dir.mkdir(parents=True, exist_ok=True)

    k = gp.kernel_
    # Kernel is  ConstantKernel(σ_f²) * Matern(ν, l)
    constant_value = float(k.k1.constant_value)
    length_scales_normalised = k.k2.length_scale.tolist()
    nu = float(k.k2.nu)

    has_norm = hasattr(gp, "_norm_lo")
    lo = gp._norm_lo.tolist() if has_norm else None
    scale = gp._norm_scale.tolist() if has_norm else None

    # Un-normalise X_train back to original parameter space
    X_norm = gp.X_train_                      # shape (N, 4) in [0,1]^4
    if has_norm:
        X_orig = (X_norm * np.array(scale) + np.array(lo)).tolist()
        length_scales_original = (k.k2.length_scale * np.array(scale)).tolist()
    else:
        X_orig = X_norm.tolist()
        length_scales_original = length_scales_normalised

    payload = {
        "description": (
            "GP surrogate (ConstantKernel * Matern-2.5) fitted on BO samples. "
            "Input: p = [alpha, f0_hz, f1_hz, T_c_s] in original scale. "
            "Target: bo_score = 5*(hold_max - d_max) - max(0, chirp_max - hold_max)."
        ),
        "input_columns": INPUT_COLUMNS,
        "target_column": "bo_score",
        "note_on_target": (
            "bo_score is the shaped BO objective, not raw outreach. "
            "For NN training use dataset.csv/npz which contains max_outreach_m."
        ),
        "bounds": [
            {"name": name, "lo": b[0], "hi": b[1]}
            for name, b in zip(INPUT_COLUMNS, bounds)
        ],
        "normalization": {
            "note": "Inputs linearly mapped to [0,1] per dimension before GP fitting.",
            "lo": lo,
            "scale": scale,
        },
        "kernel": {
            "type": "ConstantKernel * Matern",
            "constant_value": constant_value,
            "matern_nu": nu,
            "length_scales_normalised_space": length_scales_normalised,
            "length_scales_original_space": length_scales_original,
        },
        "training_data": {
            "n_points": int(X_norm.shape[0]),
            "y_mean": float(np.mean(gp.y_train_)),
            "y_std": float(np.std(gp.y_train_)),
            "y_min": float(np.min(gp.y_train_)),
            "y_max": float(np.max(gp.y_train_)),
            "X_original_space": X_orig,
            "y": gp.y_train_.tolist(),
        },
        "dual_coefficients": gp.alpha_.tolist(),
    }

    json_path = output_dir / "gp_surrogate.json"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"  GP surrogate →  {json_path}")
    print(f"    kernel: C={constant_value:.4f}  ls={[f'{l:.4f}' for l in length_scales_original]}")
