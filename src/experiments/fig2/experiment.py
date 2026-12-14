"""Training and evaluation of the grid-world unroll study and its panels (see the package docstring)."""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from matplotlib.ticker import MultipleLocator

from src import plotting as P
from src.envs import ENVS, TRAIN_ENV
from src.evaluation import agreement, optimal_actions, policy_iteration_policies
from src.experiments import Q_STAR, RESULTS, save_config
from src.model import BellNet
from src.sweep import load_or_compute_q_star, software_versions
from src.training import TrainConfig, train

GRIDS = (TRAIN_ENV, "large")          # 4 x 12 (training), 8 x 24 (test)
KS = (1, 5, 10, 15)
SEEDS = tuple(range(100))             # training seeds (torch seed 1000 * s + K)
U_EVAL = 20                           # unrolls run at test time
PI_SEEDS = 301                        # tie-break seeds of policy iteration; median over them
GAMMA = 0.99
# Full Bellman residual of the network's own policy (only the policy detached) after U = 10
# unrolls, log loss, constant temperature tau = 0.3, 3000 steps (as experiment fig1).
CONFIG = TrainConfig(U=10, loss="residual", log_loss=True, detach_policy=True, tau=0.3, epochs=3000,
                     gamma=GAMMA)
CURVES_CSV = RESULTS / "fig2_bellnet.csv"
PI_CSV = RESULTS / "fig2_policy_iteration.csv"
MODELS_JSON = RESULTS / "fig2_models.json"

# Panel layout.
YMIN = 60
# Display only: the policy-iteration curves of K = 5, 10, 15 nearly coincide; they are drawn shifted
# by these many unrolls so that all of them can be seen (the stored results are unchanged).
PI_DODGE = {1: -0.2, 5: -0.07, 10: 0.07, 15: 0.2}


def q0_seed(seed: int) -> int:
    """Seed of the test-time q_0 ~ N(0, I) of training seed ``seed``."""
    return 50_000 + seed


def config() -> dict:
    """Full description of the experiment (written to results/fig2_config.json)."""
    return {"train_env": TRAIN_ENV, "eval_envs": list(GRIDS), "K": KS,
            "train": {k: v for k, v in CONFIG.to_dict().items() if k != "K"},
            "train_seeds": list(SEEDS), "train_torch_seed": "1000 * seed + K",
            "eval_q0_seed": "50000 + seed", "unrolls": U_EVAL,
            "pi_tie_break_seeds": PI_SEEDS, "software": software_versions()}


# ── computation ──────────────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def _env(name: str):
    env = ENVS[name].build()
    return env, optimal_actions(load_or_compute_q_star(Q_STAR, GAMMA)[name], env.nS, env.nA)


def _train(job):
    K, seed = job
    torch.set_num_threads(1)
    h, _, secs = train(_env(TRAIN_ENV)[0], replace(CONFIG, K=K), seed=1000 * seed + K)
    return K, seed, h.tolist(), secs


def bellnet_curve(name: str, K: int, seed: int, h) -> list:
    """% optimal actions after each of U_EVAL unrolls."""
    env, opt = _env(name)
    net = BellNet.for_env(env, K, U_EVAL, tau=CONFIG.tau)
    net.load_coefficients(torch.tensor(h))
    torch.manual_seed(q0_seed(seed))
    q0, Pi0 = torch.randn(env.nS * env.nA), torch.full((env.nS, env.nA), 1.0 / env.nA)
    with torch.no_grad():
        return [agreement(env, q.view(env.nS, env.nA).numpy().argmax(1), opt)
                for q, _ in net.forward_all(q0, Pi0)]


def pi_curve(name: str, K: int) -> list:
    """Truncated policy iteration (q_0 = 0, K + 1 sweeps per unroll): median over PI_SEEDS
    random tie-breaks of the % optimal actions after each of U_EVAL unrolls."""
    env, opt = _env(name)
    curves = [[agreement(env, Pi.numpy().argmax(1), opt)
               for Pi in policy_iteration_policies(env, GAMMA, K, U_EVAL, s)] for s in range(PI_SEEDS)]
    return np.median(curves, 0).tolist()


def _eval(job):
    name, K, seed, h = job
    torch.set_num_threads(1)
    return name, K, seed, bellnet_curve(name, K, seed, h)


def _pi(job):
    name, K = job
    torch.set_num_threads(1)
    return name, K, pi_curve(name, K)


def run(workers: Optional[int] = None) -> None:
    """Train len(KS) x len(SEEDS) models on the 4 x 12 grid, evaluate them and policy iteration on
    both grids and write the results/ files."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        models = pool.map(_train, [(K, s) for K in KS for s in SEEDS])
        MODELS_JSON.write_text(json.dumps([dict(K=K, seed=s, h=h, train_sec=t) for K, s, h, t in models],
                                          indent=1))
        rows, pis = [], []
        for name, K, s, c in pool.imap_unordered(_eval, [(n, K, s, h) for n in GRIDS for K, s, h, _ in models]):
            rows += [(name, K, s, u, round(v, 4)) for u, v in enumerate(c, 1)]
        for name, K, c in pool.imap_unordered(_pi, [(n, K) for n in GRIDS for K in KS]):
            pis += [(name, K, u, round(v, 4)) for u, v in enumerate(c, 1)]
    _write(CURVES_CSV, ["env", "K", "seed", "U", "opt_pct"], sorted(rows))
    _write(PI_CSV, ["env", "K", "U", "opt_pct"], sorted(pis))
    print(f"-> {CURVES_CSV}, {PI_CSV}, {MODELS_JSON}, {save_config('fig2', config())}")


def _write(path: Path, header, rows) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


# ── figure ───────────────────────────────────────────────────────────────────

def load():
    """{(K, method, env): array (runs, U)}; method = "bellnet" or "pi"."""
    data = {}
    with open(CURVES_CSV) as fh:
        for r in csv.DictReader(fh):
            data.setdefault((int(r["K"]), "bellnet", r["env"]), {}).setdefault(int(r["seed"]), []).append(
                float(r["opt_pct"]))
    with open(PI_CSV) as fh:
        for r in csv.DictReader(fh):
            data.setdefault((int(r["K"]), "pi", r["env"]), {}).setdefault(0, []).append(float(r["opt_pct"]))
    return {k: np.array([v[s] for s in sorted(v)]) for k, v in data.items()}


def panel(ax, data, name: str) -> None:
    """% optimal actions vs U' on grid ``name``: BellNet (median, IQR) and policy iteration, colour = K."""
    u = np.arange(1, U_EVAL + 1)
    curves = [(u, np.median(data[K, m, name], 0)) for K in KS for m in ("bellnet", "pi")]
    P.optimal_line(ax)
    for K in KS:
        col = P.K_COLORS[K]
        P.unroll_curve(ax, u, data[K, "bellnet", name], col, "-", "o")
        P.unroll_curve(ax, u + PI_DODGE[K], data[K, "pi", name], col, "--", "^")
    ax.set_xlim(P.axis_start(curves, YMIN), U_EVAL)
    ax.set_ylim(YMIN, 101)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.grid(True, lw=0.4, color="0.85")
    ax.set_xlabel(r"Unrolls at test $U'$")
    P.color_legend(ax, "K", KS, colors=P.K_COLORS, loc="lower right")


def save_data(data, path) -> None:
    """Plotted values (U' and the plotted x position of policy iteration, shifted by PI_DODGE)."""
    P.save_curves(data, KS, GRIDS, path, pi_dodge={(K, g): -d for K, d in PI_DODGE.items() for g in GRIDS})
