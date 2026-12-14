"""Evaluation of the NYC models on the test MDPs and its panels (see the package docstring)."""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src import plotting as P
from src.experiments import RESULTS, save_config
from src.experiments.fig7 import experiment as F7
from src.experiments.fig7.experiment import BEST, KS, SEEDS, TESTS as ALL_TESTS, bellnet_curve, pi_curve
from src.experiments.nyc import PI_SEEDS, Q0_SEEDS

from src.sweep import software_versions

X_MAX = 30
US = tuple(range(1, X_MAX + 1, 2))                           # test unrolls U' (odd)
YMIN = 60
BELLNET_CSV = RESULTS / "fig4_bellnet.csv"
PI_CSV = RESULTS / "fig4_policy_iteration.csv"
# The two test MDPs of experiment fig7 (the training MDP is shown in its table, not here).
TESTS = {t: d for t, d in ALL_TESTS.items() if t != "train"}


def config() -> dict:
    return {"env": "src.envs_nyc.nyc_taxi(32, **kw): trained on the default MDP, tested on each kw",
            "tests": {t: d["kw"] for t, d in TESTS.items()}, "K": KS, "U_test": US,
            "models": "the best-recipe models of experiment fig7 (runs/fig7/models.jsonl, variant 'best'); one model "
                      "per (K, seed), unrolled to each U'",
            "best": {K: {k: x for k, x in d["cfg"].to_dict().items() if k != "K"} for K, d in BEST.items()},
            "h_init": "N(0, 0.1^2) (src.model.H_INIT_STD)",
            "train_seeds": SEEDS, "train_torch_seed": "100 * seed + K", "q0_seeds": Q0_SEEDS,
            "pi_tie_break_seeds": PI_SEEDS, "software": software_versions()}


def _eval(job):
    test, K, s, h = job
    torch.set_num_threads(1)
    if h is None:
        return test, K, None, pi_curve(test, K, max(US))
    return test, K, s, bellnet_curve(test, F7.cfg_of("best", K), K, h, U=max(US))


def run(workers: Optional[int] = None) -> None:
    """Take the best-recipe models of experiment fig7 (training the missing ones, shared with fig7) and run
    them, and policy iteration, on every test MDP up to U' = max(US)."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    ctx = mp.get_context("spawn")
    F7.MODELS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    by_key = {m["key"]: m for m in F7._read_jsonl(F7.MODELS_JSONL)}
    jobs = [("best", K, s) for K in KS for s in SEEDS if F7.train_key("best", K, s) not in by_key]
    print(f"fig4: {len(jobs)} trainings (experiment fig7 best recipe)", flush=True)
    if jobs:
        with ctx.Pool(workers) as pool, open(F7.MODELS_JSONL, "a") as fh:
            for m in pool.imap_unordered(F7._train, jobs):
                fh.write(json.dumps(m) + "\n"); fh.flush()
                by_key[m["key"]] = m
                print(f"trained best K={m['K']} seed {m['seed']} ({m['train_sec']:.0f} s)", flush=True)
    ev = [(t, K, s, by_key[F7.train_key("best", K, s)]["h"]) for t in TESTS for K in KS for s in SEEDS]
    ev += [(t, K, 0, None) for t in TESTS for K in KS]
    net, pi = [], []
    with ctx.Pool(workers) as pool:
        for t, K, s, c in pool.imap_unordered(_eval, ev):
            if s is None:
                pi += [(t, K, u, round(c[u - 1], 4)) for u in US]
            else:
                net += [(t, K, u, s, round(c[u - 1], 4)) for u in US]
    _write(BELLNET_CSV, ["test", "K", "U", "seed", "opt_pct"], sorted(net))
    _write(PI_CSV, ["test", "K", "U", "opt_pct"], sorted(pi))
    print(f"-> {BELLNET_CSV}, {PI_CSV}, {save_config('fig4', config())}")


def _write(path: Path, header, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


def load():
    net, pi = {}, {}
    with open(BELLNET_CSV) as fh:
        for r in csv.DictReader(fh):
            net.setdefault((r["test"], int(r["K"]), int(r["U"])), []).append(float(r["opt_pct"]))
    with open(PI_CSV) as fh:
        for r in csv.DictReader(fh):
            pi[r["test"], int(r["K"]), int(r["U"])] = float(r["opt_pct"])
    return net, pi


DATA_HEADER = ["test", "K", "U", "n", "net_median", "net_p25", "net_p75", "pi"]


def panel(ax, net, pi, t: str, xmin: Optional[int] = None) -> list:
    """% optimal actions vs U' on test MDP ``t``: BellNet (median, IQR) and policy iteration, colour = K.
    The axis starts at ``xmin`` (default: where the first curve enters the plot). Returns the plotted
    values (rows of DATA_HEADER)."""
    rows, curves = [], []
    U = np.array([u for u in US if u <= X_MAX])
    P.optimal_line(ax)
    for K in KS:
        c = P.K_COLORS[K]
        B = np.array([net[t, K, u] for u in U])
        med, p25, p75 = np.median(B, 1), np.percentile(B, 25, 1), np.percentile(B, 75, 1)
        p = np.array([pi[t, K, u] for u in U])
        curves += [(U, med), (U, p)]
        ax.fill_between(U, p25, p75, color=c, alpha=P.IQR_ALPHA, linewidth=0, zorder=2)
        ax.plot(U, med, "-", marker="o", color=c, lw=1.0, ms=2.6, zorder=3)
        ax.plot(U, p, "--", marker="^", color=c, lw=0.9, ms=2.6, zorder=4, alpha=0.9)
        rows += [[t, K, u, B.shape[1], med[i], p25[i], p75[i], p[i]] for i, u in enumerate(U)]
    P.actions_axis(ax, YMIN)
    if xmin is None:
        xmin = P.axis_start(curves, YMIN)
    ax.set_xlim(xmin, U[-1])                    # the axis ends at the last test U'
    ax.set_xticks([x for x in range(0, X_MAX + 1, 5) if xmin <= x <= U[-1]])
    ax.set_xlabel("Number of unrolls $U$")
    P.color_legend(ax, "K", KS, colors=P.K_COLORS, loc="lower right")
    return rows


def axis_start(net, pi, tests) -> int:
    """Common left end of the panels of ``tests``: where the first curve of any of them enters the plot."""
    U = [u for u in US if u <= X_MAX]
    return min(P.axis_start([(U, np.median([net[t, K, u] for u in U], 1)) for K in KS] +
                            [(U, [pi[t, K, u] for u in U]) for K in KS], YMIN) for t in tests)
