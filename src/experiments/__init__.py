"""Experiments behind the paper's figures (one sub-package per figure).

Each sub-package exposes ``run(...)`` (compute the results, possibly long) and
``plot(...)`` (draw the figure from the stored results). Use ``run.py`` at the
repository root as the entry point.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"           # processed results shipped with the repo
RUNS = ROOT / "runs"                 # raw outputs of retraining (not versioned)
FIGURES = ROOT / "figures"
Q_STAR = RESULTS / "q_star.npz"


def save_config(name: str, config: dict) -> Path:
    """Write ``results/<name>_config.json`` next to the results it describes."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}_config.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path
