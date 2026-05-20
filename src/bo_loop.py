import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from numpy import ndarray
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor

from src.gp_model import AcquisitionType, build_gp, fit_gp, next_sample
from src.simulator import simulate
from src.system import SystemParams


@dataclass
class IterationMetrics:
    iteration: int
    n_evaluations: int
    n_feasible: int
    max_acq: float       # max acquisition value (UCB or EI) on the candidate grid
    max_variance: float  # max posterior sigma^2; tracks exploration completeness
    last_outreach: float
    f_best: float        # best feasible outreach seen so far
    improvement: float   # f_best gain this iteration (0.0 when no improvement)
    no_improve_streak: int  # consecutive iterations without meaningful improvement


@dataclass
class BOResult:
    gp: GaussianProcessRegressor
    p_samples: ndarray
    outreach_samples: ndarray
    variance_history: list   # max sigma^2 per iteration
    best_history: list       # running best outreach per iteration
    improvement_history: list  # per-iteration improvement in f_best
    n_evaluations: int
    n_feasible: int
    converged: bool
    converge_reason: str     # "variance", "no_improvement", or "max_evals"


def save_bo_result(result: "BOResult", path: str | Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(result, f)


def load_bo_result(path: str | Path) -> "BOResult":
    with open(path, "rb") as f:
        return pickle.load(f)


def run_exploration(
    params: SystemParams,
    bounds: list[tuple[float, float]],
    n_warmup: int = 20,
    n_min_feasible: int = 5,
    variance_threshold: float = 1e-4,
    patience: int = 50,
    improvement_delta: float = 1e-4,
    max_evals: int = 200,
    n_grid: int = 5000,
    acquisition: AcquisitionType = "ucb",
    kappa: float = 2.0,
    xi: float = 0.01,
    callback: Optional[Callable[[IterationMetrics], None]] = None,
) -> BOResult:
    if len(bounds) != 4:
        raise ValueError(f"bounds must have 4 entries, got {len(bounds)}")
    for i, (lo, hi) in enumerate(bounds):
        if lo >= hi:
            raise ValueError(f"bounds[{i}] has low={lo} >= high={hi}")

    # Warmup — Latin Hypercube Sampling
    sampler = qmc.LatinHypercube(d=4)
    lhs_unit = sampler.random(n=n_warmup)
    lo_arr = np.array([b[0] for b in bounds])
    hi_arr = np.array([b[1] for b in bounds])
    warmup_pts = qmc.scale(lhs_unit, lo_arr, hi_arr)

    p_list: list[ndarray] = []
    outreach_list: list[float] = []
    n_evaluations = 0
    n_feasible = 0

    for pw in warmup_pts:
        sim_result = simulate(pw, params)
        n_evaluations += 1
        if sim_result.feasible:
            p_list.append(pw.copy())
            outreach_list.append(sim_result.bo_score)
            n_feasible += 1

    # Phase 2: adaptive random sampling until n_min_feasible collected
    rng = np.random.default_rng()
    while n_feasible < n_min_feasible:
        if n_evaluations >= max_evals:
            raise RuntimeError(
                f"Only {n_feasible} feasible samples after {n_evaluations} evaluations "
                f"(need >= {n_min_feasible}). Widen the feasible region or increase max_evals."
            )
        pw = lo_arr + rng.random(len(bounds)) * (hi_arr - lo_arr)
        sim_result = simulate(pw, params)
        n_evaluations += 1
        if sim_result.feasible:
            p_list.append(pw.copy())
            outreach_list.append(sim_result.bo_score)
            n_feasible += 1

    p_samples = np.array(p_list)
    outreach_samples = np.array(outreach_list)
    gp = fit_gp(build_gp(), p_samples, outreach_samples, bounds)
    f_best = float(np.max(outreach_samples))

    variance_history: list[float] = []
    best_history: list[float] = []
    improvement_history: list[float] = []
    converged = False
    converge_reason = "max_evals"
    iteration = 0
    last_outreach: float = -np.inf
    no_improve_streak = 0

    while True:
        p_next, max_acq, max_sigma_sq = next_sample(
            gp, bounds, n_grid,
            acquisition=acquisition,
            f_best=f_best,
            xi=xi,
            kappa=kappa,
        )
        variance_history.append(max_sigma_sq)

        if max_sigma_sq < variance_threshold:
            best_history.append(f_best)
            improvement_history.append(0.0)
            converged = True
            converge_reason = "variance"
            break

        sim_result = simulate(p_next, params)
        n_evaluations += 1

        last_outreach = sim_result.max_outreach
        improvement = 0.0
        if sim_result.feasible:
            p_samples = np.vstack([p_samples, p_next])
            outreach_samples = np.append(outreach_samples, sim_result.bo_score)
            n_feasible += 1
            if sim_result.bo_score > f_best + improvement_delta:
                improvement = sim_result.bo_score - f_best
                f_best = sim_result.bo_score
                no_improve_streak = 0
            else:
                no_improve_streak += 1
            gp = fit_gp(gp, p_samples, outreach_samples, bounds)
        else:
            no_improve_streak += 1

        best_history.append(f_best)
        improvement_history.append(improvement)

        if callback is not None:
            callback(IterationMetrics(
                iteration=iteration,
                n_evaluations=n_evaluations,
                n_feasible=n_feasible,
                max_acq=max_acq,
                max_variance=max_sigma_sq,
                last_outreach=last_outreach,
                f_best=f_best,
                improvement=improvement,
                no_improve_streak=no_improve_streak,
            ))

        if no_improve_streak >= patience:
            converged = True
            converge_reason = "no_improvement"
            break

        if n_evaluations >= max_evals:
            converged = False
            converge_reason = "max_evals"
            break

        iteration += 1

    return BOResult(
        gp=gp,
        p_samples=p_samples,
        outreach_samples=outreach_samples,
        variance_history=variance_history,
        best_history=best_history,
        improvement_history=improvement_history,
        n_evaluations=n_evaluations,
        n_feasible=n_feasible,
        converged=converged,
        converge_reason=converge_reason,
    )
