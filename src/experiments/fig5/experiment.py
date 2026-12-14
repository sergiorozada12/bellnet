"""Evaluation of the NYC models on finer grids and its panels (see the package docstring)."""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from src import plotting as P
from src.experiments import RESULTS, RUNS, save_config
from src.experiments import nyc
from src.experiments.fig4.experiment import SEEDS
from src.experiments.fig7 import experiment as F7
from src.experiments.nyc import PI_SEEDS, Q0_SEEDS
from src.sweep import software_versions

GRIDS = (32, 43, 64)                  # 1 km (training), ~750 m (43 x 54: 744 m x 741 m cells), 500 m
KS = F7.KS
U_EVAL = 60
XMAX = {32: 30, 43: 35, 64: 40}       # x axis end per grid (last U' shown)
YMIN = 60
LABEL = {32: "1 km", 43: "750 m", 64: "500 m"}   # 32 x 40, 43 x 54, 64 x 80 cells
CURVES_JSONL = RUNS / "fig5" / "curves.jsonl"
CURVES_CSV = RESULTS / "fig5_bellnet.csv"
PI_CSV = RESULTS / "fig5_policy_iteration.csv"


def config() -> dict:
    return {"env": "src.envs_nyc.nyc_taxi(n), models trained on n = 32", "grids": GRIDS, "K": KS,
            "models": "the best-recipe models of experiment fig7 (runs/fig7/models.jsonl, variant 'best')",
            "train_seeds": SEEDS, "q0_seeds": Q0_SEEDS, "pi_tie_break_seeds": PI_SEEDS, "unrolls": U_EVAL,
            "software": software_versions()}


def _job(j):
    n, K, s, h, key = j
    torch.set_num_threads(1)
    env = nyc.env_of(n)
    if h is None:
        c = nyc.pi_curve(*env, K, U_EVAL)
    else:
        c = nyc.bellnet_curve(*env, F7.cfg_of("best", K), K, h, U_EVAL)
    return dict(grid=n, K=K, seed=s, method="pi" if h is None else "bellnet", model=key, curve=c)


def run(workers: Optional[int] = None) -> None:
    """Run the experiment fig7 best models (training any missing) and policy iteration on every grid (resumable)."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    ctx = mp.get_context("spawn")
    by_key = {m["key"]: m for m in F7._read_jsonl(F7.MODELS_JSONL)}
    missing = [("best", K, s) for K in KS for s in SEEDS if F7.train_key("best", K, s) not in by_key]
    print(f"fig5: {len(missing)} trainings (experiment fig7 best recipe)", flush=True)
    if missing:
        with ctx.Pool(workers) as pool, open(F7.MODELS_JSONL, "a") as fh:
            for m in pool.imap_unordered(F7._train, missing):
                fh.write(json.dumps(m) + "\n"); fh.flush()
                by_key[m["key"]] = m
    CURVES_JSONL.parent.mkdir(parents=True, exist_ok=True)
    # a curve is current if it was computed with the model the best recipe uses now
    current = {(r["grid"], r["K"], r["seed"], r["method"]): r for r in F7._read_jsonl(CURVES_JSONL)
               if r["model"] == ("pi" if r["method"] == "pi" else F7.train_key("best", r["K"], r["seed"]))}
    jobs = [(n, K, s, by_key[F7.train_key("best", K, s)]["h"], F7.train_key("best", K, s))
            for n in GRIDS for K in KS for s in SEEDS if (n, K, s, "bellnet") not in current]
    jobs += [(n, K, 0, None, "pi") for n in GRIDS for K in KS if (n, K, 0, "pi") not in current]
    jobs.sort(key=lambda j: -j[0] * (j[1] + 1))
    print(f"fig5: {len(jobs)} evaluations", flush=True)
    with ctx.Pool(workers) as pool, open(CURVES_JSONL, "a") as fh:
        for r in pool.imap_unordered(_job, jobs):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            current[r["grid"], r["K"], r["seed"], r["method"]] = r
    rows = [r for r in current.values() if r["grid"] in GRIDS and r["K"] in KS]
    _write(CURVES_CSV, ["K", "seed", "grid", "U", "opt_pct"],
           sorted((r["K"], r["seed"], r["grid"], u, round(v, 4)) for r in rows if r["method"] == "bellnet"
                  for u, v in enumerate(r["curve"], 1)))
    _write(PI_CSV, ["K", "grid", "U", "opt_pct"],
           sorted((r["K"], r["grid"], u, round(v, 4)) for r in rows if r["method"] == "pi"
                  for u, v in enumerate(r["curve"], 1)))
    print(f"-> {CURVES_CSV}, {PI_CSV}, {save_config('fig5', config())}")


def _write(path: Path, header, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


def load():
    """{(K, method, grid): array (runs, U)}; method = "bellnet" or "pi"."""
    data = {}
    with open(CURVES_CSV) as fh:
        for r in csv.DictReader(fh):
            data.setdefault((int(r["K"]), "bellnet", int(r["grid"])), {}).setdefault(int(r["seed"]), []).append(
                float(r["opt_pct"]))
    with open(PI_CSV) as fh:
        for r in csv.DictReader(fh):
            data.setdefault((int(r["K"]), "pi", int(r["grid"])), {}).setdefault(0, []).append(float(r["opt_pct"]))
    return {k: np.array([v[s] for s in sorted(v)]) for k, v in data.items()}


def panel(ax, data, n: int) -> None:
    """% optimal actions vs U' on the n-wide grid: BellNet (median, IQR) and policy iteration, colour = K."""
    u = np.arange(1, XMAX[n] + 1)
    curves = [(u, np.median(data[K, m, n], 0)[:XMAX[n]]) for K in KS for m in ("bellnet", "pi")]
    P.optimal_line(ax)
    ax.set_xlim(P.axis_start(curves, YMIN), XMAX[n])      # the axis ends at the last U' shown
    ax.set_ylim(YMIN, 101)
    ax.xaxis.set_major_locator(plt.MultipleLocator(10))
    ax.grid(True, lw=0.4, color="0.85")
    for K in KS:
        col = P.K_COLORS[K]
        P.unroll_curve(ax, u, data[K, "bellnet", n][:, :XMAX[n]], col, "-", "o")
        P.unroll_curve(ax, u, data[K, "pi", n][:, :XMAX[n]], col, "--", "^")
    ax.set_xlabel(r"Unrolls at test $U'$")
    P.color_legend(ax, "K", KS, colors=P.K_COLORS, loc="lower right")


def save_data(data, path) -> None:
    P.save_curves(data, KS, GRIDS, path)
