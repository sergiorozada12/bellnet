"""Training sweep of the grid-world K / U study and its panels (see the package docstring)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src import plotting as P
from src.evaluation import policy_iteration_agreement_median
from src.experiments import Q_STAR, RESULTS, RUNS, save_config
from src.sweep import collect, load_or_compute_q_star, run_sweep, sweep_config
from src.training import TrainConfig

N_RUNS = 100                 # training seeds per (K, U)
PI_SEEDS = 301               # tie-break seeds of the policy-iteration baseline
# K and U are set per cell (fixed, not sampled). Log of the full Bellman residual of the
# network's own policy (only the policy detached), constant temperature tau = 0.3, 3000 steps.
CONFIG = TrainConfig(loss="residual", log_loss=True, detach_policy=True, tau=0.3)
METRICS_CSV = RESULTS / "fig1_metrics.csv"
PI_CSV = RESULTS / "fig1_policy_iteration.csv"   # policy-iteration baseline of every plotted point
SWEEP_DIR = RUNS / "fig1"

# Values held fixed in each column: "U" in the top row (x = K), "K" in the
# bottom row (x = U). The x axis runs over odd values up to X_MAX.
FIXED: Dict[str, Dict[str, List[int]]] = {
    "original": {"U": [4, 5, 6], "K": [2, 4, 6]},
    "mirrored": {"U": [4, 5, 6], "K": [2, 4, 6]},
    "vertical": {"U": [4, 5, 6], "K": [2, 4, 6]},
    "large":    {"U": [6, 8, 10], "K": [6, 8, 10]},
    "wind":     {"U": [4, 6, 8], "K": [4, 6, 8]},
}
X_MAX = {"large": 25}        # the 8x24 grid needs deeper/longer filters
X_MAX_DEFAULT = 15
# Plotted x range, (env, x axis) -> max (default X_PLOT_DEFAULT): every curve has
# reached its plateau before it.
X_PLOT = {("large", "U"): 15}
X_PLOT_DEFAULT = 11          # x values are odd: the last point sits on the axis end
YMIN = 60                    # plotted y range: YMIN..100 %


def _x_values(env: str) -> List[int]:
    return list(range(1, X_MAX.get(env, X_MAX_DEFAULT) + 1, 2))


def cells() -> List[Tuple[int, int]]:
    """Every (K, U) that appears in the figure."""
    out = []
    for env, fixed in FIXED.items():
        out += [(K, U) for U in fixed["U"] for K in _x_values(env)]
        out += [(K, U) for K in fixed["K"] for U in _x_values(env)]
    return list(dict.fromkeys(out))


def config() -> dict:
    """Full description of the experiment (written to results/fig1_config.json)."""
    return {**sweep_config(CONFIG, cells(), range(N_RUNS)),
            "fixed_values": FIXED,
            "policy_iteration_baseline": {"tie_break_seeds": PI_SEEDS}}


def run(workers: Optional[int] = None) -> None:
    """Train the sweep (N_RUNS seeds per cell) and write ``fig1_metrics.csv``."""
    n_fail = run_sweep(cells(), range(N_RUNS), CONFIG, SWEEP_DIR, Q_STAR, workers)
    if n_fail:
        raise RuntimeError(f"{n_fail} runs failed; rerun to retry them")
    df = collect(SWEEP_DIR)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(METRICS_CSV, index=False)
    policy_iteration_table().to_csv(PI_CSV, index=False)
    print(f"-> {METRICS_CSV} ({len(df)} rows), {PI_CSV}, {save_config('fig1', config())}")


def points() -> List[Tuple[str, str, int, int, int]]:
    """Every plotted point: (env, x axis, fixed value, K, U)."""
    out = []
    for env, fixed in FIXED.items():
        for x_name, f_name in (("K", "U"), ("U", "K")):
            for f in fixed[f_name]:
                for x in _x_values(env):
                    out.append((env, x_name, f, *((x, f) if x_name == "K" else (f, x))))
    return out


def policy_iteration_table() -> pd.DataFrame:
    """Median % optimal actions of policy iteration over PI_SEEDS tie-breaks at every plotted (env, K, U)."""
    q_star = load_or_compute_q_star(Q_STAR, CONFIG.gamma)
    keys = sorted({(env, K, U) for env, _, _, K, U in points()})
    return pd.DataFrame([dict(env=env, K=K, U=U, pi_median=policy_iteration_agreement_median(
        env, q_star[env], CONFIG.gamma, K, U, PI_SEEDS)) for env, K, U in keys])


def summarize(metrics: pd.DataFrame, pi: pd.DataFrame) -> pd.DataFrame:
    """Median / IQR of BellNet's % optimal actions and median of policy iteration for every point."""
    pi = {(r.env, r.K, r.U): r.pi_median for r in pi.itertuples()}
    rows = []
    for env, x_name, f, K, U in points():
        v = metrics[(metrics.env == env) & (metrics.K == K) & (metrics.U == U)]["agreement"].values
        if len(v) == 0:
            raise ValueError(f"no results for {env} K={K} U={U}")
        rows.append(dict(env=env, x=x_name, fixed=f, K=K, U=U, n=len(v), net_median=np.median(v),
                         net_p25=np.percentile(v, 25), net_p75=np.percentile(v, 75), pi_median=pi[env, K, U]))
    return pd.DataFrame(rows)


def load() -> pd.DataFrame:
    """Plotted points of every environment (see ``summarize``)."""
    if not PI_CSV.exists():
        policy_iteration_table().to_csv(PI_CSV, index=False)
    return summarize(pd.read_csv(METRICS_CSV), pd.read_csv(PI_CSV))


def panel(ax, res: pd.DataFrame, env: str, x_name: str, legend_loc: str = "center right") -> None:
    """% of states whose greedy action is optimal vs. ``x_name`` ("K" or "U") on ``env``, one colour
    per fixed value of the other parameter; dashed: policy iteration."""
    f_name = "U" if x_name == "K" else "K"
    x_max = X_PLOT.get((env, x_name), X_PLOT_DEFAULT)
    P.optimal_line(ax)
    values, curves = FIXED[env][f_name], []
    for f in values:
        r = res[(res.env == env) & (res.x == x_name) & (res.fixed == f)]
        r = r[r[x_name] <= x_max].sort_values(x_name)
        xs = r[x_name].values + P.dodge(values, f, x_max)
        curves += [(xs, r.net_median.values), (xs, r.pi_median.values)]
        c = P.rank_color(values, f)
        ax.fill_between(xs, r.net_p25, r.net_p75, color=c, alpha=P.IQR_ALPHA, linewidth=0, zorder=2)
        ax.plot(xs, r.net_median, "-", marker="o", color=c, lw=1.0, ms=2.6, zorder=3)
        ax.plot(xs, r.pi_median, "--", marker="^", color=c, lw=0.9, ms=2.6, zorder=4, alpha=0.9)
    P.actions_axis(ax, YMIN)
    x_min = P.axis_start(curves, YMIN)          # one unit before the first median curve enters the plot
    ax.set_xticks([t for t in range(0, x_max + 1, 5) if t >= x_min])
    ax.set_xlim(x_min, x_max * 31 / 30)
    ax.set_xlabel("Filter order $K$" if x_name == "K" else "Number of unrolls $U$")
    leg = P.color_legend(ax, f_name, values)
    leg.set_loc(legend_loc)
