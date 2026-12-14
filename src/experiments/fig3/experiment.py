"""Training of the grid-world policy-map model and its panels (see the package docstring)."""

from __future__ import annotations

import shutil
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from src import plotting as P
from src.envs import ENVS
from src.evaluation import optimal_actions
from src.experiments import Q_STAR, RESULTS, RUNS, save_config
from src.experiments.fig1.experiment import CONFIG
from src.sweep import load_or_compute_q_star, run_id, run_sweep, sweep_config

K, U, RUN = 10, 10, 0
MODEL_NPZ = RESULTS / "fig3_model.npz"
SWEEP_DIR = RUNS / "fig3"


def config() -> dict:
    """Full description of the experiment (written to results/fig3_config.json)."""
    return sweep_config(CONFIG, [(K, U)], [RUN])


def run(workers: Optional[int] = None) -> None:
    """Train the single model of the figure and store it in ``results/``."""
    if run_sweep([(K, U)], [RUN], CONFIG, SWEEP_DIR, Q_STAR, workers):
        raise RuntimeError("training failed")
    RESULTS.mkdir(parents=True, exist_ok=True)
    shutil.copy(SWEEP_DIR / "models" / f"{run_id(K, U, RUN)}.npz", MODEL_NPZ)
    print(f"-> {MODEL_NPZ}, {save_config('fig3', config())}")


def load():
    """(model npz, q* per environment)."""
    return np.load(MODEL_NPZ), load_or_compute_q_star(Q_STAR, CONFIG.gamma)


ACTION_NAMES = ("up", "right", "down", "left")


def policy_panel(ax, key: str, model, q_star) -> list:
    """Policy map of the model on environment ``key`` (colour: max_a q normalised per environment;
    arrows: greedy action, white if optimal, red otherwise). Returns its plotted values, one row per
    cell: [env, row, col, cell, value_max_q, greedy_action, greedy_is_optimal]."""
    env = ENVS[key].build()
    q = model[f"q_{key}"].astype(np.float64)
    mask = optimal_actions(q_star[key], env.nS, env.nA)
    Q = q.reshape(env.nS, env.nA)
    free = [s for s in range(env.nS) if s not in env.cliff_set]
    V, greedy = Q.max(axis=1), Q.argmax(axis=1)
    P.policy_map(ax, env, q, opt_mask=mask, vmin=V[free].min(), vmax=V[free].max())
    rows = []
    for s in range(env.nS):
        kind = ("cliff" if s in env.cliff_set else "goal" if s == env.goal_state
                else "start" if s == env.start_state else "free")
        cliff = kind == "cliff"
        rows.append([key, *divmod(s, env.ncols), kind, "" if cliff else V[s],
                     "" if cliff else ACTION_NAMES[greedy[s]], "" if cliff else int(mask[s, greedy[s]])])
    return rows


MAP_HEADER = ["env", "row", "col", "cell", "value_max_q", "greedy_action", "greedy_is_optimal"]


def value_colorbar(fig, cax, fontsize: float = 7) -> None:
    """The low-high colour bar of the policy maps (values are normalised per environment)."""
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis"), cax=cax)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["low", "high"])
    cbar.ax.tick_params(labelsize=fontsize, length=0)
    cbar.outline.set_linewidth(0.4)
