import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.cm as cm

from src.simulator import SimResult
from src.system import SystemParams


def plot_response(result: SimResult, params: SystemParams, p: list) -> None:
    alpha, f, T, phi = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    omega = 2 * np.pi * f
    A_max = min(params.d_max / 2, params.v_max / omega, params.a_max / omega ** 2)
    A = alpha * A_max
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    title = (f'k_r={params.k_r:.0f} N/m  A={A:.3f} m  f={f:.2f} Hz  '
             f'T={T:.1f} s  φ={phi:.2f} rad  |  feasible={result.feasible}')
    axes[0].set_title(title)

    axes[0].plot(result.t, result.x_b)
    axes[0].set_ylabel('x_b (m)')
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(result.t, result.x_r, color='green')
    axes[1].axhline(params.d_max, color='r', linestyle='--', linewidth=0.9, label='d_max')
    axes[1].axhline(-params.d_max, color='r', linestyle='--', linewidth=0.9)
    axes[1].set_ylabel('x_r (m)')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.4)

    peak_idx = int(np.argmax(result.outreach))
    axes[2].plot(result.t, result.outreach, color='firebrick')
    axes[2].axhline(params.d_max, color='r', linestyle='--', linewidth=0.9, label='d_max')
    axes[2].plot(result.t[peak_idx], result.outreach[peak_idx], 'ko',
                 label=f'peak = {result.max_outreach:.3f} m')
    axes[2].set_ylabel('outreach x_b+x_r (m)')
    axes[2].set_xlabel('time (s)')
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.show()


def _spring(x0: float, x1: float, y: float = 0.0, n: int = 8):
    """Zigzag spring points for a horizontal spring from x0 to x1."""
    if x1 <= x0 + 1e-6:
        return np.array([x0, x1]), np.array([y, y])
    pts = np.linspace(x0, x1, 2 * n + 2)
    ys = np.full(len(pts), y, dtype=float)
    ys[1:-1] = [y + 0.03 * ((-1) ** i) for i in range(2 * n)]
    return pts, ys


def animate_system(result: SimResult, params: SystemParams,
                   p: list, interval: int | None = None) -> animation.FuncAnimation:
    alpha, f, T, phi = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    omega = 2 * np.pi * f
    A_max = min(params.d_max / 2, params.v_max / omega, params.a_max / omega ** 2)
    A = alpha * A_max
    target_fps = 30
    interval = 1000 // target_fps  # 33 ms — achievable by matplotlib
    # subsample so total animation time matches simulation time at target_fps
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
        f'2MSD Animation  |  k_r={params.k_r:.0f} N/m  A={A:.3f} m  f={f:.2f} Hz  T={T:.1f} s'
    )

    ax_sch.set_xlim(x_min, x_max)
    ax_sch.set_ylim(-0.15, 0.2)
    ax_sch.set_yticks([])
    ax_sch.set_xlabel('position (m)')
    ax_sch.set_title('Schematic')
    ax_sch.axhline(0, color='gray', linewidth=0.5)
    ax_sch.axvline(0, color='k', linewidth=2)
    ax_sch.fill_betweenx([-0.15, 0.2], x_min, 0.0, color='gray', alpha=0.15)

    spring1_line, = ax_sch.plot([], [], 'b-', lw=1.5,
                                label=f'k_b={params.k_b:.0f} N/m')
    spring2_line, = ax_sch.plot([], [], 'g-', lw=1.5,
                                label=f'k_r={params.k_r:.0f} N/m')

    base_patch = plt.Rectangle((-bw, -bh), 2 * bw, 2 * bh,
                                color='steelblue', zorder=3, label='m_b')
    ee_patch = plt.Rectangle((-bw, -bh), 2 * bw, 2 * bh,
                              color='tomato', zorder=3, label='m_r')
    ax_sch.add_patch(base_patch)
    ax_sch.add_patch(ee_patch)

    gap_text = ax_sch.text(0.0, 0.13, '', ha='center', fontsize=8, color='purple')
    ax_sch.legend(loc='upper left', fontsize=7)

    y_pad = 0.05
    ax_tr.set_xlim(0, result.t[-1])
    ax_tr.set_ylim(
        min(result.x_b.min(), result.x_r.min(), result.outreach.min()) - y_pad,
        max(result.x_b.max(), result.x_r.max(), result.outreach.max()) + y_pad,
    )
    ax_tr.set_xlabel('time (s)')
    ax_tr.set_ylabel('displacement (m)')
    ax_tr.set_title('Position traces')
    ax_tr.plot(result.t, result.x_b, 'b-', alpha=0.4, lw=0.8, label='x_b')
    ax_tr.plot(result.t, result.x_r, 'g-', alpha=0.4, lw=0.8, label='x_r')
    ax_tr.plot(result.t, result.outreach, 'r-', alpha=0.4, lw=0.8, label='outreach')
    ax_tr.axhline(params.d_max, color='r', linestyle='--', lw=0.8, alpha=0.6)
    ax_tr.legend(fontsize=8)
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
        gap_text.set_text(f'x_r = {xr:.3f} m  /  d_max = {params.d_max:.2f} m')

        cursor_line.set_xdata([result.t[frame], result.t[frame]])
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=frame_indices,
        interval=interval, blit=False, repeat=True
    )
    plt.tight_layout()
    plt.show()
    return anim


def plot_multi_outreach(
    runs: list[tuple[SimResult, np.ndarray, SystemParams]],
    title: str = "Explored trajectories by outreach",
) -> None:
    """Plot a grid of outreach traces, one panel per (SimResult, p, params) run.

    Runs are displayed sorted by ascending max_outreach. Each panel shows
    x_b + x_r vs time with d_max reference and the peak annotated.
    """
    n = len(runs)
    if n == 0:
        return

    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    fig.suptitle(title, fontsize=13)

    cmap = cm.get_cmap("RdYlGn", n)
    sorted_runs = sorted(runs, key=lambda r: r[0].max_outreach)

    for idx, (result, p, params) in enumerate(sorted_runs):
        ax = axes[idx // ncols][idx % ncols]
        color = cmap(idx / max(n - 1, 1))

        ax.plot(result.t, result.outreach, color=color, lw=1.6)
        ax.axhline(params.d_max, color="red", linestyle="--", lw=0.9, alpha=0.7, label=f"d_max={params.d_max:.2f} m")

        peak_idx = int(np.argmax(result.outreach))
        ax.plot(result.t[peak_idx], result.outreach[peak_idx], "ko", ms=5,
                label=f"peak={result.max_outreach:.3f} m")

        alpha, f, T, _phi = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        omega = 2 * np.pi * f
        A_max = min(params.d_max / 2, params.v_max / omega, params.a_max / omega ** 2)
        A = alpha * A_max

        ax.set_title(
            f"A={A:.3f} m  f={f:.2f} Hz  T={T:.1f} s",
            fontsize=8,
        )
        ax.set_xlabel("time (s)", fontsize=7)
        ax.set_ylabel("outreach (m)", fontsize=7)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

    # Hide unused subplots
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    plt.show()
