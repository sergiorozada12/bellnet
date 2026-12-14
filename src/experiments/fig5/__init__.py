"""Experiment fig5 (bottom of paper Fig. 4): BellNet vs policy iteration on finer NYC taxi grids (src.envs_nyc).

The best-recipe models of experiment fig7 (K = 1, 5, 10, 15; 40 seeds; trained on the 1 km grid, 32 x 40) are
run without retraining on the 1 km, ~750 m (43 x 54) and 500 m (64 x 80) grids. One panel per grid:
% of states whose greedy action is optimal after each unroll U', for BellNet (median and IQR over the
training seeds) and greedy truncated policy iteration with the same K (q_0 = 0).
"""

from src.experiments.fig5.experiment import run

__all__ = ["run"]
