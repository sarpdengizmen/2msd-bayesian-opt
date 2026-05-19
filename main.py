from math import pi
from pathlib import Path

import numpy as np

from src.bo_loop import BOResult, IterationMetrics, load_bo_result, run_exploration, save_bo_result
from src.simulator import simulate
from src.system import SystemParams
from src.visualise import animate_system, plot_multi_outreach

N_SHOWCASE = 6  # number of diverse trajectories to visualise
BO_CACHE = Path("bo_result.pkl")

params = SystemParams(k_r=1000.0)
bounds = [
    (0.0, 1.0),   # alpha — fraction of max feasible amplitude
    (0.1, 5.0),   # f0   — chirp start frequency (Hz)
    (0.1, 5.0),   # f1   — chirp end frequency (Hz)
    (0.5, 8.0),   # T_c  — chirp duration (s)
]
# p = [alpha, f0, f1, T_c]  — T_h=1.0 s and phi=0 are fixed in simulator


def log(m: IterationMetrics) -> None:
    outreach_str = f"{m.last_outreach:.4f}" if np.isfinite(m.last_outreach) else "infeasible"
    print(f"[{m.iteration:3d}] evals={m.n_evaluations}  "
          f"feasible={m.n_feasible}  max_var={m.max_variance:.4e}  "
          f"max_acq={m.max_acq:.4e}  outreach={outreach_str}")


def get_bo_result() -> BOResult:
    if BO_CACHE.exists():
        print(f"Loading saved BO result from {BO_CACHE}…")
        return load_bo_result(BO_CACHE)

    print("Running Bayesian Optimisation exploration…")
    result = run_exploration(params, bounds, callback=log)
    save_bo_result(result, BO_CACHE)
    print(f"Saved BO result to {BO_CACHE}")
    return result


bo = get_bo_result()

print(f"\nConverged: {bo.converged}  "
      f"Evaluations: {bo.n_evaluations}  "
      f"Feasible: {bo.n_feasible}")

# Select N_SHOWCASE points evenly spaced across the outreach distribution
order = np.argsort(bo.outreach_samples)
indices = np.round(np.linspace(0, len(order) - 1, N_SHOWCASE)).astype(int)
selected_indices = order[indices]

print(f"\nRe-simulating {N_SHOWCASE} showcase trajectories…")
runs = []
for i in selected_indices:
    p = bo.p_samples[i]
    result = simulate(p, params)
    runs.append((result, p, params))
    print(f"  outreach={result.max_outreach:.4f} m  feasible={result.feasible}  "
          f"p=[alpha={p[0]:.3f}, f0={p[1]:.2f}, f1={p[2]:.2f}, T_c={p[3]:.1f}]")

plot_multi_outreach(runs, title="2MSD: explored trajectories spanning outreach range")

# Animate 3 runs: lowest, middle, highest outreach
sorted_runs = sorted(runs, key=lambda r: r[0].max_outreach)
animate_indices = [0, len(sorted_runs) // 2, len(sorted_runs) - 1]
print(f"\nAnimating {len(animate_indices)} trajectories (low / mid / high outreach)…")
for idx in animate_indices:
    result, p, prm = sorted_runs[idx]
    print(f"  Animating outreach={result.max_outreach:.4f} m  "
          f"p=[alpha={p[0]:.3f}, f0={p[1]:.2f}, f1={p[2]:.2f}, T_c={p[3]:.1f}]")
    animate_system(result, prm, p)
