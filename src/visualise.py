import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.cm as cm

from src.bo_loop import BOResult
from src.simulator import SimResult
from src.system import SystemParams


def _amplitude(params: SystemParams, alpha: float, f0: float, f1: float) -> float:
    f_max = max(f0, f1, 1e-6)
    omega_max = 2 * np.pi * f_max
    A_max = min(params.d_max / 2, params.v_max / omega_max, params.a_max / omega_max ** 2)
    return alpha * A_max


def _mark_peaks(ax, result: SimResult, T_c: float) -> None:
    """Add hold-phase peak (▲) and, if higher, chirp-phase peak (■) markers."""
    hold_mask = result.t > T_c
    chirp_mask = ~hold_mask

    hold_idx = int(np.where(hold_mask)[0][np.argmax(result.outreach[hold_mask])])
    ax.plot(result.t[hold_idx], result.outreach[hold_idx], 'k^', ms=7, zorder=5,
            label=f'hold peak = {result.max_outreach:.3f} m  (max_outreach)')

    chirp_peak_val = float(np.max(result.outreach[chirp_mask]))
    if chirp_peak_val > result.max_outreach + 1e-9:
        chirp_idx = int(np.where(chirp_mask)[0][np.argmax(result.outreach[chirp_mask])])
        ax.plot(result.t[chirp_idx], chirp_peak_val, 'rs', ms=7, zorder=5,
                label=f'chirp peak = {chirp_peak_val:.3f} m  (penalised)')


def plot_response(result: SimResult, params: SystemParams, p: list) -> None:
    alpha, f0, f1, T_c = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    A = _amplitude(params, alpha, f0, f1)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    title = (f'α={alpha:.2f}  f0={f0:.2f}→f1={f1:.2f} Hz  T_c={T_c:.1f} s  A={A:.3f} m'
             f'  |  hold peak={result.max_outreach:.3f} m   BO score={result.bo_score:.3f} m')
    axes[0].set_title(title, fontsize=9)

    for ax in axes:
        ax.axvspan(T_c, result.t[-1], color='lightyellow', alpha=0.6, label='hold phase')

    axes[0].plot(result.t, result.x_b)
    axes[0].set_ylabel('x_b (m)')
    axes[0].grid(True, alpha=0.4)
    axes[0].legend(fontsize=7)

    axes[1].plot(result.t, result.x_r, color='green')
    axes[1].axhline(params.d_max, color='r', linestyle='--', lw=0.9,
                    label=f'd_max = {params.d_max:.2f} m  (arm limit)')
    axes[1].axhline(-params.d_max, color='r', linestyle='--', lw=0.9)
    axes[1].set_ylabel('x_r (m)')
    axes[1].legend(fontsize=7)
    axes[1].grid(True, alpha=0.4)

    axes[2].plot(result.t, result.outreach, color='firebrick', label='outreach x_b+x_r')
    axes[2].axhline(params.d_max, color='red', linestyle='--', lw=1.2,
                    label=f'd_max = {params.d_max:.2f} m  (max allowable)')
    _mark_peaks(axes[2], result, T_c)
    axes[2].set_ylabel('outreach x_b+x_r (m)')
    axes[2].set_xlabel('time (s)')
    axes[2].legend(fontsize=7)
    axes[2].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.show()


def _spring(x0: float, x1: float, y: float = 0.0, n: int = 8):
    if x1 <= x0 + 1e-6:
        return np.array([x0, x1]), np.array([y, y])
    pts = np.linspace(x0, x1, 2 * n + 2)
    ys = np.full(len(pts), y, dtype=float)
    ys[1:-1] = [y + 0.03 * ((-1) ** i) for i in range(2 * n)]
    return pts, ys


def animate_system(result: SimResult, params: SystemParams,
                   p: list, interval: int | None = None) -> animation.FuncAnimation:
    alpha, f0, f1, T_c = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    A = _amplitude(params, alpha, f0, f1)
    target_fps = 30
    interval = 1000 // target_fps
    total_display_frames = max(1, int(result.t[-1] * target_fps))
    step = max(1, len(result.t) // total_display_frames)
    frame_indices = list(range(0, len(result.t), step))
    bw = 0.04
    bh = 0.06

    all_pos = np.concatenate([result.x_b, result.outreach])
    x_min = min(float(all_pos.min()) - bw - 0.15, -0.1)
    x_max = float(all_pos.max()) + bw + 0.15

    fig, (ax_sch, ax_tr) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f'2MSD  |  α={alpha:.2f}  f0={f0:.2f}→{f1:.2f} Hz  T_c={T_c:.1f} s  A={A:.3f} m'
        f'  |  hold peak={result.max_outreach:.3f} m   BO score={result.bo_score:.3f} m',
        fontsize=10,
    )

    # ── Schematic panel ──────────────────────────────────────────────────────
    ax_sch.set_xlim(x_min, x_max)
    ax_sch.set_ylim(-0.15, 0.2)
    ax_sch.set_yticks([])
    ax_sch.set_xlabel('position (m)')
    ax_sch.set_title('Schematic')
    ax_sch.axhline(0, color='gray', linewidth=0.5)
    ax_sch.axvline(0, color='k', linewidth=2)
    ax_sch.fill_betweenx([-0.15, 0.2], x_min, 0.0, color='gray', alpha=0.15)
    ax_sch.axvline(params.d_max, color='red', linestyle='--', lw=1.2,
                   label=f'd_max = {params.d_max:.2f} m  (max allowable)')
    ax_sch.axvline(result.max_outreach, color='limegreen', linestyle=':', lw=1.5,
                   label=f'hold peak = {result.max_outreach:.3f} m')

    spring1_line, = ax_sch.plot([], [], 'b-', lw=1.5, label=f'k_b={params.k_b:.0f} N/m')
    spring2_line, = ax_sch.plot([], [], 'g-', lw=1.5, label=f'k_r={params.k_r:.0f} N/m')

    base_patch = plt.Rectangle((-bw, -bh), 2 * bw, 2 * bh,
                                color='steelblue', zorder=3, label='m_b')
    ee_patch = plt.Rectangle((-bw, -bh), 2 * bw, 2 * bh,
                              color='tomato', zorder=3, label='m_r')
    ax_sch.add_patch(base_patch)
    ax_sch.add_patch(ee_patch)

    gap_text = ax_sch.text(0.0, 0.13, '', ha='center', fontsize=8, color='purple')
    ax_sch.legend(loc='upper left', fontsize=7)

    # ── Trajectory panel ─────────────────────────────────────────────────────
    y_pad = 0.05
    ax_tr.set_xlim(0, result.t[-1])
    ax_tr.set_ylim(
        min(result.x_b.min(), result.x_r.min(), result.outreach.min()) - y_pad,
        max(result.x_b.max(), result.x_r.max(), result.outreach.max()) + y_pad,
    )
    ax_tr.set_xlabel('time (s)')
    ax_tr.set_ylabel('displacement (m)')
    ax_tr.set_title('Position traces')
    ax_tr.axvspan(T_c, result.t[-1], color='lightyellow', alpha=0.6, label='hold phase')
    ax_tr.plot(result.t, result.x_b, 'b-', alpha=0.4, lw=0.8, label='x_b  (base)')
    ax_tr.plot(result.t, result.x_r, 'g-', alpha=0.4, lw=0.8, label='x_r  (arm relative)')
    ax_tr.plot(result.t, result.outreach, 'r-', alpha=0.4, lw=0.8, label='outreach x_b+x_r')
    ax_tr.axhline(params.d_max, color='red', linestyle='--', lw=1.0,
                  label=f'd_max = {params.d_max:.2f} m  (max allowable)')
    ax_tr.axhline(result.max_outreach, color='limegreen', linestyle=':', lw=1.2,
                  label=f'hold peak = {result.max_outreach:.3f} m')
    ax_tr.legend(fontsize=7)
    ax_tr.grid(True, alpha=0.3)
    cursor_line = ax_tr.axvline(0, color='k', lw=1, alpha=0.7)

    def update(frame: int):
        xb = float(result.x_b[frame])
        xee = float(result.outreach[frame])
        xr = float(result.x_r[frame])

        base_patch.set_x(xb - bw)
        ee_patch.set_x(xee - bw)

        xs1, ys1 = _spring(0.0, xb - bw)
        spring1_line.set_data(xs1, ys1)

        xs2, ys2 = _spring(xb + bw, xee - bw)
        spring2_line.set_data(xs2, ys2)

        gap_text.set_position(((xb + xee) / 2, 0.13))
        gap_text.set_text(f'outreach = {xb + xr:.3f} m  |  d_max = {params.d_max:.2f} m')

        cursor_line.set_xdata([result.t[frame], result.t[frame]])
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=frame_indices,
        interval=interval, blit=False, repeat=True,
    )
    plt.tight_layout()
    plt.show()
    return anim


def plot_multi_outreach(
    runs: list[tuple[SimResult, np.ndarray, SystemParams]],
    title: str = "Explored trajectories by outreach",
) -> None:
    n = len(runs)
    if n == 0:
        return

    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    fig.suptitle(title, fontsize=13)

    cmap = cm.get_cmap("RdYlGn", n)
    sorted_runs = sorted(runs, key=lambda r: r[0].max_outreach)
    best_hold_peak = float(max(r[0].max_outreach for r in sorted_runs))

    for idx, (result, p, params) in enumerate(sorted_runs):
        ax = axes[idx // ncols][idx % ncols]
        color = cmap(idx / max(n - 1, 1))
        alpha_v, f0, f1, T_c = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        A = _amplitude(params, alpha_v, f0, f1)

        ax.axvspan(T_c, result.t[-1], color='lightyellow', alpha=0.6, label='hold phase')
        ax.plot(result.t, result.outreach, color=color, lw=1.6, label='outreach x_b+x_r')
        ax.axhline(params.d_max, color='red', linestyle='--', lw=1.0,
                   label=f'd_max = {params.d_max:.2f} m  (max allowable)')
        ax.axhline(best_hold_peak, color='limegreen', linestyle=':', lw=1.2,
                   label=f'best hold peak = {best_hold_peak:.3f} m')

        # Hold-phase peak marker (▲)
        hold_mask = result.t > T_c
        hold_idx = int(np.where(hold_mask)[0][np.argmax(result.outreach[hold_mask])])
        ax.plot(result.t[hold_idx], result.outreach[hold_idx], 'k^', ms=6, zorder=5,
                label=f'hold peak = {result.max_outreach:.3f} m')

        # Chirp-phase peak marker (■) only when it exceeds the hold peak
        chirp_mask = result.t <= T_c
        chirp_peak_val = float(np.max(result.outreach[chirp_mask]))
        if chirp_peak_val > result.max_outreach + 1e-9:
            chirp_idx = int(np.where(chirp_mask)[0][np.argmax(result.outreach[chirp_mask])])
            ax.plot(result.t[chirp_idx], chirp_peak_val, 'rs', ms=5, zorder=5,
                    label=f'chirp peak = {chirp_peak_val:.3f} m  (penalised)')

        bo_str = (f'  BO score={result.bo_score:.3f} m'
                  if abs(result.bo_score - result.max_outreach) > 1e-9 else '')
        ax.set_title(
            f'α={alpha_v:.2f}  f0={f0:.2f}→{f1:.2f} Hz  T_c={T_c:.1f} s  A={A:.3f} m{bo_str}',
            fontsize=8,
        )
        ax.set_xlabel('time (s)', fontsize=7)
        ax.set_ylabel('outreach (m)', fontsize=7)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    plt.show()


def plot_bo_convergence(result: BOResult) -> None:
    """Three-panel convergence diagnostic for a completed BO run.

    Panel 1 — Running best (incumbent curve): the key convergence signal.
               Flat tail = converged. Still rising = run more iterations.
    Panel 2 — Per-iteration improvement: shows when the last meaningful gain occurred.
    Panel 3 — Max posterior variance: exploration completeness (secondary).
    """
    iters = np.arange(len(result.best_history))

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    reason = getattr(result, "converge_reason", "unknown")
    fig.suptitle(
        f"BO convergence  |  {result.n_evaluations} evals  "
        f"{result.n_feasible} feasible  |  stopped: {reason}",
        fontsize=11,
    )

    # Panel 1: running best
    ax0 = axes[0]
    ax0.plot(iters, result.best_history, color="steelblue", lw=2, label="running best (f_best)")
    ax0.set_ylabel("best outreach (m)")
    ax0.grid(True, alpha=0.35)
    ax0.legend(fontsize=8)

    # Panel 2: per-iteration improvement (log-scale so small gains are visible)
    ax1 = axes[1]
    improvements = np.array(result.improvement_history)
    nonzero_mask = improvements > 0
    if nonzero_mask.any():
        ax1.bar(iters[nonzero_mask], improvements[nonzero_mask],
                color="darkorange", width=0.8, label="improvement this iter")
        ax1.set_yscale("log")
    ax1.set_ylabel("improvement (m, log)")
    ax1.grid(True, alpha=0.35)
    ax1.legend(fontsize=8)

    # Panel 3: max posterior variance
    ax2 = axes[2]
    var_iters = np.arange(len(result.variance_history))
    ax2.semilogy(var_iters, result.variance_history, color="mediumpurple", lw=1.5,
                 label="max posterior σ²")
    ax2.set_ylabel("max variance (log)")
    ax2.set_xlabel("BO iteration")
    ax2.grid(True, alpha=0.35)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.show()
