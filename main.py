from src.simulator import simulate
from src.system import SystemParams
from src.visualise import animate_system, plot_response

params = SystemParams()
p = [500.0, 0.2, 1.5, 5.0, 0.0]

result = simulate(p, params)
print(f"feasible={result.feasible}  max_outreach={result.max_outreach:.4f} m  (d_max={params.d_max} m)")

plot_response(result, params, p)
animate_system(result, params, p)
