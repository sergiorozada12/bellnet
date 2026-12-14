"""Training, evaluation and tables of experiment fig7 (see the package docstring)."""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from src import plotting as P
from src.envs_nyc import GAMMA, TRAIN_N
from src.experiments import FIGURES, RESULTS, RUNS, save_config
from src.experiments import nyc
from src.experiments.nyc import CONFIG as BASE, PI_SEEDS, Q0_SEEDS, env_of
from src.model import H_INIT_STD
from src.sweep import software_versions
from src.training import TrainConfig, train

KS = (1, 5, 10, 15)
GRID = TRAIN_N                        # 32 x 40, 1 km cells
SEEDS = tuple(range(40))              # training seeds (torch seed 100 * s + K)
LEVEL = 99.0                          # entry: first unroll U' from which >= LEVEL % optimal actions are kept
U_EVAL = 200                          # unrolls run at test time
# Test MDPs (same 32 x 40 grid; models are trained on "train" only).
TESTS: Dict[str, dict] = {
    "train": dict(label="Original", kw={}),
    "fare3": dict(label=r"Fares $\times 3$", kw=dict(fare_scale=3.0)),
    "conc2": dict(label=r"Pickup density$^2$", kw=dict(density_power=2.0)),
}
# Best training recipe per K (the reference row; one model per seed, unrolled to any U'): the base recipe
# with the number of training unrolls U that worked best for that K; K = 1 also trains 3000 epochs (with
# 1000, some seeds stay in an expansive filter, h_0 > 1).
BEST: Dict[int, dict] = {
    1: dict(cfg=replace(BASE, U=70, epochs=3000)),
    5: dict(cfg=replace(BASE, U=30)),
    10: dict(cfg=replace(BASE, U=20)),
    15: dict(cfg=replace(BASE, U=12)),
}
# Each row changes one component of the best recipe of its column.
VARIANTS: Dict[str, dict] = {
    "best":       dict(label="BellNet (best recipe)", mod=lambda c: c),
    # baselines
    "h_random":   dict(label=r"Random $h$ (not learned)", mod=lambda c: c, h="random"),
    "h_gamma":    dict(label=r"Fixed $h_k = \gamma^k$", mod=lambda c: c, h="gamma"),
    "pi":         dict(label="Policy iteration (same $K$)", mod=lambda c: c, h="pi"),
    # training
    "no_log":     dict(label="MSE loss (no log)", mod=lambda c: replace(c, log_loss=False)),
    "td":         dict(label="TD loss (target detached)", mod=lambda c: replace(c, loss="original_with_detach")),
    "no_detach":  dict(label="Full backprop. (through the policy)", mod=lambda c: replace(c, detach_policy=False)),
    # architecture: number of training unrolls
    **{f"fixed_U{u}": dict(label=f"Fixed $U = {u}$", mod=lambda c, u=u: replace(c, U=u))
       for u in (10, 20, 30, 50, 70)},
    # temperature
    "tau_1":      dict(label=r"Constant $\tau = 1$", mod=lambda c: replace(c, tau_rule="constant", tau=1.0)),
    "tau_0.1":    dict(label=r"Constant $\tau = 10^{-1}$", mod=lambda c: replace(c, tau_rule="constant", tau=0.1)),
    "tau_0.001":  dict(label=r"Constant $\tau = 10^{-3}$", mod=lambda c: replace(c, tau_rule="constant", tau=0.001)),
    "tau_1e-5":   dict(label=r"Constant $\tau = 10^{-5}$", mod=lambda c: replace(c, tau_rule="constant")),
}
BASELINES = ("h_random", "h_gamma", "pi")
BLOCKS = (("best",), BASELINES, ("no_log", "td", "no_detach"),
          tuple(f"fixed_U{u}" for u in (10, 20, 30, 50, 70)), ("tau_1", "tau_0.1", "tau_0.001", "tau_1e-5"))
MODELS_JSONL = RUNS / "fig7" / "models.jsonl"
CURVES_JSONL = RUNS / "fig7" / "curves.jsonl"
CURVES_CSV = RESULTS / "fig7_bellnet.csv"


def torch_seed(seed: int, K: int) -> int:
    return 100 * seed + K


def cfg_of(variant: str, K: int) -> TrainConfig:
    return replace(VARIANTS[variant]["mod"](BEST[K]["cfg"]), K=K)


def train_key(variant: str, K: int, seed: int) -> str:
    """Identity of a training run: rows whose recipe coincides for a K share one model."""
    return json.dumps([cfg_of(variant, K).to_dict(), seed], sort_keys=True)


def model_key(variant: str, K: int, seed: int) -> str:
    """Key of a model in MODELS_JSONL: its train_key, or "variant|K|seed" for the rows that fix h. Curves
    store it, so a curve is recomputed when the recipe of its row changes."""
    return train_key(variant, K, seed) if "h" not in VARIANTS[variant] else f"{variant}|{K}|{seed}"


def config() -> dict:
    """Full description of the experiment (written to results/fig7_config.json)."""
    return {"env": f"src.envs_nyc.nyc_taxi({GRID}, **kw): trained on the default MDP, tested on each kw",
            "tests": {t: d["kw"] for t, d in TESTS.items()}, "K": KS,
            "best": {K: {k: x for k, x in d["cfg"].to_dict().items() if k != "K"} for K, d in BEST.items()},
            "h_init": "N(0, 0.1^2) (src.model.H_INIT_STD)",
            "variants": {v: {"change": v, "h": d.get("h", "learned")} for v, d in VARIANTS.items()},
            "train_seeds": SEEDS, "train_torch_seed": "100 * seed + K", "q0_seeds": Q0_SEEDS,
            "pi_tie_break_seeds": PI_SEEDS, "unrolls": U_EVAL, "level": LEVEL, "software": software_versions()}


# ── computation ──────────────────────────────────────────────────────────────

def test_env(test: str):
    """(env, optimal-action mask, decision states) of a test MDP."""
    return env_of(GRID, **TESTS[test]["kw"])


def coefficients(variant: str, K: int, seed: int):
    """(h, train_sec) of a model; trains it unless the variant fixes h."""
    d = VARIANTS[variant]
    if d.get("h") == "gamma":
        return [GAMMA ** k for k in range(K + 2)], 0.0
    if d.get("h") == "random":
        torch.manual_seed(torch_seed(seed, K))
        h = torch.randn(K + 2) * H_INIT_STD
        h[0] = h[0].abs()
        return h.tolist(), 0.0
    h, _, secs = train(test_env("train")[0], cfg_of(variant, K), seed=torch_seed(seed, K))
    return h.tolist(), secs


def _train(job):
    variant, K, seed = job
    torch.set_num_threads(1)
    h, secs = coefficients(variant, K, seed)
    return dict(variant=variant, K=K, seed=seed, key=train_key(variant, K, seed), h=h, train_sec=round(secs, 1))


def bellnet_curve(test: str, cfg: TrainConfig, K: int, h, U: int = U_EVAL) -> list:
    """% optimal actions after each of U unrolls (median over Q0_SEEDS)."""
    return nyc.bellnet_curve(*test_env(test), cfg, K, h, U)


def pi_curve(test: str, K: int, U: int = U_EVAL) -> list:
    """Greedy truncated policy iteration (q_0 = 0, K + 1 sweeps per unroll, random tie-break)."""
    return nyc.pi_curve(*test_env(test), K, U)


def _eval(job):
    test, variant, K, seed, h, key = job
    torch.set_num_threads(1)
    c = pi_curve(test, K) if variant == "pi" else bellnet_curve(test, cfg_of(variant, K), K, h)
    return dict(test=test, variant=variant, K=K, seed=seed, model=key, curve=c)


def _read_jsonl(path: Path) -> list:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def run(workers: Optional[int] = None) -> None:
    """Train every row and K (resumable; rows with the same recipe share models) and evaluate them on
    every test MDP (resumable)."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    ctx = mp.get_context("spawn")
    MODELS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    by_key = {m["key"]: m for m in _read_jsonl(MODELS_JSONL)}
    rows = [(v, K, s) for K in KS for v in VARIANTS if v != "pi" for s in SEEDS]
    jobs, seen = [], set()
    for v, K, s in rows:
        k = model_key(v, K, s)
        if k not in by_key and k not in seen:
            seen.add(k); jobs.append((v, K, s))
    # longest first: cost ~ (K + 1) * mean training unrolls
    jobs.sort(key=lambda j: -(j[1] + 1) * cfg_of(j[0], j[1]).U * (2 if j[0] == "no_detach" else 1))
    print(f"fig7: {len(jobs)} trainings", flush=True)
    with ctx.Pool(workers) as pool, open(MODELS_JSONL, "a") as fh:
        for m in pool.imap_unordered(_train, jobs):
            m["key"] = model_key(m["variant"], m["K"], m["seed"])
            fh.write(json.dumps(m) + "\n"); fh.flush()
            by_key[m["key"]] = m
            print(f"trained {m['variant']} K={m['K']} seed {m['seed']} ({m['train_sec']:.0f} s)", flush=True)

    # a curve is current if it was computed with the model the row uses now
    current = {(c["test"], c["variant"], c["K"], c["seed"]): c for c in _read_jsonl(CURVES_JSONL)
               if c["model"] == ("pi" if c["variant"] == "pi" else model_key(c["variant"], c["K"], c["seed"]))}
    ev = [(t, v, K, s, by_key[model_key(v, K, s)]["h"], model_key(v, K, s))
          for t in TESTS for v, K, s in rows if (t, v, K, s) not in current]
    ev += [(t, "pi", K, 0, None, "pi") for t in TESTS for K in KS if (t, "pi", K, 0) not in current]
    ev.sort(key=lambda j: -(j[2] + 1))
    print(f"fig7: {len(ev)} evaluations", flush=True)
    with ctx.Pool(workers) as pool, open(CURVES_JSONL, "a") as fh:
        for c in pool.imap_unordered(_eval, ev):
            fh.write(json.dumps(c) + "\n"); fh.flush()
            current[c["test"], c["variant"], c["K"], c["seed"]] = c
    out = [(c["test"], c["variant"], c["K"], c["seed"], u, round(x, 4))
           for c in current.values() if c["variant"] in VARIANTS for u, x in enumerate(c["curve"], 1)]
    _write(CURVES_CSV, ["test", "variant", "K", "seed", "U", "opt_pct"], sorted(out))
    print(f"-> {CURVES_CSV}, {MODELS_JSONL}, {save_config('fig7', config())}")


def _write(path: Path, header, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


# ── tables ───────────────────────────────────────────────────────────────────

def first_reach(y) -> Optional[int]:
    """First unroll (1-based) from which the % optimal actions stays >= LEVEL up to U_EVAL; None if
    it is below LEVEL at U_EVAL. A curve that passes the level and drops back does not count."""
    below = np.nonzero(np.asarray(y) < LEVEL - 1e-9)[0]
    if not len(below):
        return 1
    return int(below[-1]) + 2 if below[-1] + 1 < len(y) else None


def _cell(u) -> str:
    """'median ± IQR' over seeds of the unrolls needed (a seed that does not keep the level up to U_EVAL
    counts as U_EVAL). One run (policy iteration): its value."""
    x = np.array([v if v is not None else U_EVAL for v in u], float)
    med = np.median(x)
    if len(x) == 1:
        return f"{med:g}"
    p25, p75 = np.percentile(x, [25, 75], method="nearest")
    return f"{med:g} ± {p75 - p25:g}"


def load_curves() -> dict:
    curves: dict = {}
    with open(CURVES_CSV) as fh:
        for r in csv.DictReader(fh):
            curves.setdefault((r["test"], r["variant"], int(r["K"]), int(r["seed"])), []).append(float(r["opt_pct"]))
    return curves


def table(test: str, curves: Optional[dict] = None) -> list:
    """[(row label, [cell per K])] for one test MDP."""
    curves = curves or load_curves()
    seeds = lambda v: (0,) if v == "pi" else SEEDS
    return [(VARIANTS[v]["label"], [_cell([first_reach(curves[test, v, K, s]) for s in seeds(v)]) for K in KS])
            for block in BLOCKS for v in block]


def plot(out_dir: Path = FIGURES, name: str = "fig7") -> None:
    """Render the three test-MDP tables side by side (<name>.pdf/png) and write them to <name>_table.csv."""
    curves = load_curves()
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {t: table(t, curves) for t in TESTS}
    with open(out_dir / f"{name}_table.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["test", "variant"] + [f"K{K}" for K in KS])
        w.writerows([[t, lab] + cells for t, rows in tables.items() for lab, cells in rows])
    P.ieee_style()
    n = len(next(iter(tables.values())))
    rules = {0} | set(np.cumsum([len(b) for b in BLOCKS]).tolist())   # table row index of each rule
    lw = 0.52                                     # label column, fraction of the first table
    fig, axs = plt.subplots(1, len(TESTS), figsize=(P.PAGE_WIDTH * 1.25 * len(KS) / 3, 0.17 * (n + 2)),
                            gridspec_kw={"width_ratios": [1 / (1 - lw)] + [1] * (len(TESTS) - 1)})
    for k, (ax, (t, rows)) in enumerate(zip(axs, tables.items())):
        ax.axis("off")
        first = k == 0
        text = [([lab] if first else []) + cells for lab, cells in rows]
        head = (["Variant"] if first else []) + [f"$K={K}$" for K in KS]
        tab = ax.table(cellText=text, colLabels=head, cellLoc="center", bbox=[0, 0, 1, 1],
                       colWidths=([lw] if first else []) + [(1 - lw if first else 1) / len(KS)] * len(KS))
        tab.auto_set_font_size(False); tab.set_fontsize(7)
        off = 1 if first else 0
        val = lambda cell: float(cell.split(" ")[0])
        for c in range(len(KS)):     # bold: the best recipe when it beats every baseline
            if val(rows[0][1][c]) < min(val(r[1][c]) for r in rows[1:1 + len(BASELINES)]):
                tab[1, c + off].set_text_props(weight="bold")
        for (i, j), cell in tab.get_celld().items():
            cell.set_linewidth(0.3)
            cell.visible_edges = "B" if i in rules else ""
            if first and j == 0:
                cell.get_text().set_horizontalalignment("left"); cell._loc = "left"
            if i == 0 and first and j == 0:
                cell.set_text_props(weight="bold")
        x0 = lw if first else 0
        ax.text((x0 + 1) / 2, 1.02, TESTS[t]["label"], transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.5, weight="bold")
    fig.suptitle(f"Unrolls $U'$ after which {LEVEL:g}% optimal actions are kept (median $\\pm$ IQR over "
                 f"{len(SEEDS)} seeds, a seed that does not keep it up to $U'={U_EVAL}$ counts as {U_EVAL})", fontsize=7, y=1.04)
    fig.subplots_adjust(wspace=0.04)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_dir / name}.pdf")

