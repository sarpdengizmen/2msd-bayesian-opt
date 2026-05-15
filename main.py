from math import pi

from src.bo_loop import IterationMetrics, run_exploration
from src.system import SystemParams


def log(m: IterationMetrics) -> None:
    print(f"[{m.iteration:3d}] evals={m.n_evaluations}  "
          f"feasible={m.n_feasible}  max_var={m.max_variance:.4e}  "
          f"outreach={m.last_outreach:.4f}")


params = SystemParams()
bounds = [(100, 5000), (0, params.d_max), (0.1, 10), (0.5, 10), (0, 2 * pi)]

result = run_exploration(params, bounds, callback=log)

print(f"\nConverged: {result.converged}  "
      f"Evaluations: {result.n_evaluations}  "
      f"Feasible: {result.n_feasible}")
