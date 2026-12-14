"""Parallel, resumable training sweeps.

A sweep trains one BellNet per ``(K, U, seed)`` on the training environment and
evaluates the learned coefficients, without retraining, on every environment
in :data:`src.envs.ENVS`.

Output layout of ``run_sweep(..., out_dir)``::

    out_dir/
      config.json        base TrainConfig of the sweep
      runs.jsonl         one JSON record per finished run (appended live)
      models/<id>.npz    learned h, loss curve and q on every environment

The sweep is resumable: runs already present in ``runs.jsonl`` are skipped,
so an interrupted sweep is continued by calling it again. :func:`collect`
turns ``runs.jsonl`` into a tidy table with one row per (run, environment).
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from src.envs import ENVS, TRAIN_ENV
from src.training import TrainConfig

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def limit_threads() -> None:
    """One BLAS thread per process (workers run in parallel) and no GPU."""
    for var in THREAD_VARS:
        os.environ[var] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


# ── Seeds ────────────────────────────────────────────────────────────────────

def make_seed(cfg: TrainConfig, K: int, U: int, run: int) -> int:
    """Deterministic training seed of run ``run`` of cell ``(K, U)``.

    A hash (rather than a linear formula) keeps neighbouring cells
    uncorrelated. The key format is fixed: changing it changes every result
    ("random" and "arch1" name the q_0 initialisation and the architecture).
    """
    key = f"{cfg.loss}|random|arch1|K{K}|U{U}|run{run}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % (2 ** 31 - 1)


def eval_seed(train_seed: int, env_key: str) -> int:
    """Seed of the initial q_0 used to evaluate a model on ``env_key``."""
    return train_seed + 10_000 + 101 * ENVS[env_key].eval_index


def run_id(K: int, U: int, run: int) -> str:
    return f"K{K}_U{U}_s{run}"


# ── Q* ───────────────────────────────────────────────────────────────────────

def load_or_compute_q_star(path: Path, gamma: float) -> Dict[str, np.ndarray]:
    """q* of every environment, cached in ``path`` (an .npz file)."""
    path = Path(path)
    if path.exists():
        data = np.load(path)
        if set(ENVS) <= set(data.files):
            return {k: data[k] for k in ENVS}
    from src.evaluation import optimal_q
    q_star = {k: optimal_q(spec.build(), gamma).numpy() for k, spec in ENVS.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **q_star)
    return q_star


# ── Worker ───────────────────────────────────────────────────────────────────

_WORKER_CACHE: Dict[str, object] = {}


def _worker(task: dict) -> dict:
    """Train one run and evaluate it on every environment."""
    import torch
    from src.evaluation import metrics, run_bellnet
    from src.training import train

    torch.set_num_threads(1)
    if "envs" not in _WORKER_CACHE:
        _WORKER_CACHE["envs"] = {k: s.build() for k, s in ENVS.items()}
        data = np.load(task["q_star_path"])
        _WORKER_CACHE["q_star"] = {k: torch.from_numpy(data[k]) for k in ENVS}
    envs, q_star = _WORKER_CACHE["envs"], _WORKER_CACHE["q_star"]

    cfg = TrainConfig(**task["cfg"])
    seed = task["seed"]
    config = {**task["cfg"], "seed": seed, "train_env": TRAIN_ENV}
    try:
        h, losses, train_time = train(envs[TRAIN_ENV], cfg, seed)
        rows, arrays = [], {}
        for key, env in envs.items():
            q, Pi = run_bellnet(env, h, cfg.K, cfg.U, eval_seed(seed, key), tau=cfg.tau)
            m = metrics(env, q, Pi, q_star[key], cfg.gamma)
            rows.append({"env": key, **m})
            arrays[f"q_{key}"] = q.numpy().astype(np.float32)
        np.savez_compressed(Path(task["model_dir"]) / f"{task['id']}.npz",
                            h=h.numpy().astype(np.float32),
                            loss_curve=np.asarray(losses, np.float32)[::10],
                            config=json.dumps(config), **arrays)
        return {"id": task["id"], "success": True, "K": cfg.K, "U": cfg.U,
                "run": task["run"], "seed": seed, "train_time_sec": train_time,
                "final_loss": losses[-1] if losses else float("nan"),
                "config": config, "rows": rows}
    except Exception as exc:  # noqa: BLE001 - a failed run must not kill the sweep
        import traceback
        return {"id": task["id"], "success": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()}


# ── Provenance ───────────────────────────────────────────────────────────────

def software_versions() -> Dict[str, str]:
    import platform
    import pytorch_lightning
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__,
            "pytorch_lightning": pytorch_lightning.__version__,
            "numpy": np.__version__, "pandas": pd.__version__}


def sweep_config(base_cfg: TrainConfig, cells, runs) -> dict:
    """Everything needed to relaunch a sweep: training config, grid, seeds."""
    train_cfg = {k: v for k, v in base_cfg.to_dict().items() if k not in ("K", "U")}
    return {"train_env": TRAIN_ENV, "eval_envs": list(ENVS),
            "train": train_cfg, "cells_KU": [list(c) for c in cells],
            "runs": list(runs),
            "seed": "src.sweep.make_seed(cfg, K, U, run)",
            "eval_q0_seed": "src.sweep.eval_seed(seed, env)",
            "software": software_versions()}


# ── Sweep ────────────────────────────────────────────────────────────────────

def completed_runs(jsonl: Path) -> set:
    done = set()
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue                  # truncated line: rerun that task
            if rec.get("success"):
                done.add(rec["id"])
    return done


def run_sweep(cells: Iterable[Tuple[int, int]], runs: Iterable[int],
              base_cfg: TrainConfig, out_dir: Path, q_star_path: Path,
              workers: Optional[int] = None) -> int:
    """Train every ``(K, U)`` in ``cells`` for every run index in ``runs``.

    Returns the number of failed runs.
    """
    limit_threads()
    out_dir = Path(out_dir)
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    cells, runs = list(dict.fromkeys(cells)), list(runs)
    # A sweep directory holds a single training configuration: resuming with a
    # different one would silently mix results.
    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text()).get("train")
        new = sweep_config(base_cfg, cells, runs)["train"]
        if old != new:
            raise ValueError(f"{out_dir} was trained with a different config: "
                             f"{old} != {new}; use another directory")
    cfg_path.write_text(json.dumps(sweep_config(base_cfg, cells, runs), indent=2))
    load_or_compute_q_star(q_star_path, base_cfg.gamma)

    tasks = []
    for K, U in cells:
        cfg = replace(base_cfg, K=K, U=U)
        for run in runs:
            tasks.append({"id": run_id(K, U, run), "run": run,
                          "seed": make_seed(cfg, K, U, run), "cfg": cfg.to_dict(),
                          "model_dir": str(model_dir),
                          "q_star_path": str(q_star_path)})
    jsonl = out_dir / "runs.jsonl"
    done = completed_runs(jsonl)
    pending = [t for t in tasks if t["id"] not in done]
    workers = workers or max(1, mp.cpu_count() - 1)
    print(f"{len(tasks)} runs in total, {len(tasks) - len(pending)} already done, "
          f"{len(pending)} to go on {workers} workers -> {out_dir}", flush=True)
    if not pending:
        return 0

    n_fail, t0 = 0, time.time()
    ctx = mp.get_context("spawn")
    with jsonl.open("a") as fh, ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        futures = [pool.submit(_worker, t) for t in pending]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if not res["success"]:
                n_fail += 1
                print(f"  FAILED {res['id']}: {res['error']}", file=sys.stderr, flush=True)
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if i % 25 == 0 or i == len(pending):
                el = time.time() - t0
                print(f"  [{i}/{len(pending)}] {el / 60:.1f} min elapsed, "
                      f"ETA {el / i * (len(pending) - i) / 60:.1f} min, "
                      f"{n_fail} failed", flush=True)
    return n_fail


def collect(out_dir: Path) -> pd.DataFrame:
    """One row per (run, environment) from ``out_dir/runs.jsonl``."""
    rows = []
    for line in (Path(out_dir) / "runs.jsonl").read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not rec.get("success"):
            continue
        for r in rec["rows"]:
            rows.append({"env": r["env"], "K": rec["K"], "U": rec["U"],
                         "run": rec["run"], "seed": rec["seed"],
                         "pog": r["pog"], "agreement": r["agreement"],
                         "bellman_error": r["bellman_error"], "og": r["og"],
                         "final_loss": rec["final_loss"],
                         "train_time_sec": rec["train_time_sec"]})
    df = pd.DataFrame(rows).drop_duplicates(["env", "K", "U", "run"], keep="last")
    return df.sort_values(["env", "K", "U", "run"]).reset_index(drop=True)
