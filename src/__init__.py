"""BellNet: unrolled policy iteration with graph filters.

Modules
-------
envs        Tabular grid-world MDPs (cliff walking and its variants).
envs_nyc    New York City single-taxi MDP (TLC GPS trips), any grid resolution.
model       BellNet: graph-filter evaluation layers + softmax improvement
            (constant or rule-based temperature).
training    Bellman-residual training (TrainConfig holds every option).
evaluation  Exact policy evaluation, q*, metrics, policy-iteration baseline.
sweep       Parallel, resumable training sweeps.
plotting    Figure style and drawing helpers.
experiments The experiments behind each figure of the paper.
"""

__version__ = "1.0.0"
