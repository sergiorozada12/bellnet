"""Experiment fig2 (paper Fig. 3): unrolls run at test time on the training grid and on the large 8x24 grid.

BellNet (K = 1, 5, 10, 15) is trained on the original 4x12 cliff walk by minimising the log of the
full Bellman residual of its own policy after U = 10 unrolls (constant temperature tau = 0.3),
then run without retraining with U' = 1, ..., 20 unrolls on the training grid (left) and on the
large grid (right). Curves: % of states whose greedy action is optimal, median and interquartile
range over the training seeds; dashed: truncated policy iteration with the same K.
"""

from src.experiments.fig2.experiment import KS, run

__all__ = ["KS", "run"]
