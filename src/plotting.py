"""Shared figure style and drawing helpers (IEEE two-column format)."""

from __future__ import annotations

from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.envs import ACTION_DELTA  # noqa: E402

COLUMN_WIDTH, PAGE_WIDTH = 3.5, 7.16     # IEEE column / page width, inches

OPT_GREEN = "#2E7D32"
ERROR_RED = "#E8112D"
# Small / medium / large value of the parameter held fixed in a panel.
RANK_COLORS = ["#0072B2", "#E69F00", "#CC3311"]
# Fixed colour per K in the figures with K = 1, 5, 10, 15 (paper Figs. 3-6).
K_COLORS = {1: "#009E73", 5: RANK_COLORS[0], 10: RANK_COLORS[1], 15: RANK_COLORS[2]}
IQR_ALPHA = 0.18                          # shading of the interquartile range
DODGE_X = 0.02                            # horizontal offset, fraction of x-range

def ieee_style() -> None:
    """Times, 8 pt, inward ticks on all four sides."""
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.5, "lines.linewidth": 1.0,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "legend.frameon": True, "legend.edgecolor": "0.6", "legend.fancybox": False,
        "savefig.dpi": 600,
    })


def rank_color(values: Sequence[int], v: int) -> str:
    """Blue / orange / red for the smallest / middle / largest of ``values``."""
    order = sorted(values)
    if len(order) == 1:
        return RANK_COLORS[0]
    idx = round(order.index(v) * (len(RANK_COLORS) - 1) / (len(order) - 1))
    return RANK_COLORS[idx]


def dodge(values: Sequence[int], v: int, x_range: float) -> float:
    """Horizontal offset that keeps coinciding drops of different curves apart."""
    return (list(values).index(v) - (len(values) - 1) / 2) * DODGE_X * x_range




def axis_start(curves, level: float) -> int:
    """Left end of an unroll axis: one unroll before the first curve enters the plot,
    i.e. crosses ``level`` (linear interpolation). ``curves``: ``(x, y)`` arrays."""
    first = np.inf
    for x, y in curves:
        x, y = np.asarray(x, float), np.asarray(y, float)
        if not (y >= level).any():
            continue
        i = int(np.argmax(y >= level))               # first point at or above level
        first = min(first, x[i] if i == 0 else x[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))
    return 0 if first == np.inf else max(0, int(np.floor(first - 1)))


def unroll_curve(ax, x, C, color: str, ls: str, marker: str, alpha: float = 0.15) -> None:
    """Median over the rows of ``C`` (runs x unrolls) with the interquartile range shaded."""
    C = np.asarray(C, float)
    if len(C) > 1:
        ax.fill_between(x, np.percentile(C, 25, 0), np.percentile(C, 75, 0), color=color, alpha=alpha, lw=0)
    ax.plot(x, np.median(C, 0), color=color, ls=ls, marker=marker, ms=2.0, markevery=2, lw=1.0)


def save_curves(data, Ks, grids, path, dodge=None, pi_dodge=None) -> None:
    """Write the plotted values of an unroll figure: per grid, K and unroll U', BellNet median and
    interquartile range over the runs, policy iteration, and the plotted x positions of both
    (U' minus the display offsets ``dodge[(K, grid)]`` / ``pi_dodge[(K, grid)]``).
    ``data[(K, "bellnet" | "pi", grid)]``: runs x U'."""
    dodge, pi_dodge = dodge or {}, pi_dodge or {}
    import csv
    rows = []
    for g in grids:
        for K in Ks:
            B, Pi = np.asarray(data[K, "bellnet", g], float), np.asarray(data[K, "pi", g], float)
            dx, dp = dodge.get((K, g), 0.0), pi_dodge.get((K, g), 0.0)
            for i in range(B.shape[1]):
                rows.append([g, K, i + 1, round(i + 1 - dx, 3), round(i + 1 - dp, 3), len(B), np.median(B[:, i]),
                             np.percentile(B[:, i], 25), np.percentile(B[:, i], 75), np.median(Pi[:, i])])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["grid", "K", "U_eval", "x_plot_bellnet", "x_plot_pi", "n", "net_median", "net_p25", "net_p75",
                    "pi_median"])
        w.writerows(rows)


def optimal_line(ax, level: float = 100.0):
    """Dotted line marking optimal policies (100 % optimal actions)."""
    return ax.axhline(level, color=OPT_GREEN, ls=":", lw=1.0, zorder=1)


def actions_axis(ax, ylow: float) -> None:
    """Linear axis for the percentage of states whose greedy action is optimal."""
    ax.set_ylim(ylow, 101)
    ax.grid(True, which="major", color="0.85", lw=0.4, ls="-", zorder=0)
    ax.set_axisbelow(True)


def title(ax, text: str, x: float = 0.5) -> None:
    """Panel title (the MDP's name): one line, the same size and spacing in every figure.
    ``x``: centre, in axes coordinates."""
    ax.set_title(text, fontsize=8, pad=6, x=x)


def style_legend(fig, x: float = 0.5, y: float = 1.0) -> None:
    """Figure legend of the line styles (optimal, BellNet, policy iteration), centred at the top."""
    handles, labels = style_legend_handles()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(x, y), handlelength=2.2,
               columnspacing=1.2)


def style_legend_handles():
    """Legend entries for the line styles (colour encodes something else)."""
    from matplotlib.lines import Line2D
    grey = "0.35"
    return ([Line2D([], [], color=OPT_GREEN, ls=":", lw=1.0),
             Line2D([], [], color=grey, ls="-", marker="o", ms=2.6, lw=1.0),
             Line2D([], [], color=grey, ls="--", marker="^", ms=2.6, lw=0.9)],
            ["Optimal", "BellNet", "Policy iteration"])


def color_legend(ax, name: str, values: Sequence[int], fontsize: float = 6, colors: Optional[dict] = None,
                 loc: str = "center right"):
    """In-panel legend of colour squares, one per fixed value (``colors[v]`` if given, else by rank)."""
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=colors[v] if colors else rank_color(values, v), edgecolor="none") for v in values]
    return ax.legend(handles, [f"${name}={v}$" for v in values], loc=loc,
                     fontsize=fontsize, handlelength=0.9, handleheight=0.9,
                     handletextpad=0.4, borderpad=0.3, labelspacing=0.2,
                     framealpha=0.9)


def save(fig, out_dir, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_dir}/{name}.{ext}", bbox_inches="tight", pad_inches=0.02)


# ── Policy maps (Figs. 1-2) ────────────────────────────────────────────────────

def policy_map(ax, env, q: np.ndarray, opt_mask: Optional[np.ndarray] = None,
               vmin: Optional[float] = None, vmax: Optional[float] = None):
    """Draw ``V(s) = max_a q(s, a)`` as a heat map and the greedy action as arrows.

    Arrows are white if the action is optimal (according to ``opt_mask``) and
    red otherwise. Cliff cells are black, the goal is gold and the start is
    circled. Arrow sizes are in cell units, so they look the same on any grid.
    """
    nrows, ncols, nS, nA = env.nrows, env.ncols, env.nS, env.nA
    Q = np.asarray(q, float).reshape(nS, nA)
    V = Q.max(axis=1).reshape(nrows, ncols)
    greedy = Q.argmax(axis=1)
    cliff = {divmod(s, ncols) for s in env.cliff_set}
    goal, start = divmod(env.goal_state, ncols), divmod(env.start_state, ncols)

    V_masked = V.copy()
    for rc in cliff:
        V_masked[rc] = np.nan
    im = ax.imshow(np.ma.masked_invalid(V_masked), cmap="viridis", vmin=vmin,
                   vmax=vmax, interpolation="nearest", aspect="equal")

    length, head_l, head_w, tail_w = 0.62, 0.26, 0.38, 0.13
    edge_lw = 0.5 if ncols <= 14 else 0.32
    # goal star, start ring and label are sized for cells of >= 25 pt; shrink them on smaller maps
    pos, (fw, fh) = ax.get_position(), ax.figure.get_size_inches()
    cell_pt = 72 * min(pos.width * fw / ncols, pos.height * fh / nrows)
    k = min(1.0, cell_pt / 25)
    for s in range(nS):
        r, c = divmod(s, ncols)
        if (r, c) in cliff or (r, c) == goal:
            continue
        a = int(greedy[s])
        ok = True if opt_mask is None else bool(opt_mask[s, a])
        fc, ec = ("white", "#101010") if ok else (ERROR_RED, "#FFFFFF")
        dx, dy = ACTION_DELTA[a]
        ax.arrow(c - dx * length / 2, r - dy * length / 2, dx * length, dy * length,
                 width=tail_w, head_width=head_w, head_length=head_l,
                 length_includes_head=True, fc=fc, ec=ec, linewidth=edge_lw,
                 joinstyle="miter", zorder=4)

    for r, c in cliff:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#111111"))
    ax.add_patch(plt.Rectangle((goal[1] - 0.5, goal[0] - 0.5), 1, 1, facecolor="gold",
                               edgecolor="black", linewidth=1.0 * k, zorder=3))
    ax.plot(goal[1], goal[0], marker="*", markersize=9 * k, color="black", zorder=4)
    ring = [pe.withStroke(linewidth=3.0 * k, foreground="#101010")]
    ax.add_patch(plt.Circle((start[1], start[0]), 0.45, facecolor="none",
                            edgecolor="limegreen", linewidth=1.5 * k, zorder=5,
                            path_effects=ring))
    if k > 0.8:                                    # too small to read on small maps (the ring marks it)
        ax.text(start[1] - 0.44, start[0] - 0.46, "S", ha="left", va="top", fontsize=6.0 * k,
                color="limegreen", fontweight="bold", zorder=5,
                path_effects=[pe.withStroke(linewidth=1.6 * k, foreground="#101010")])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im
