"""Experiment fig6 (top of paper Fig. 4): the NYC taxi MDP (src.envs_nyc).

(a) pickup probability on the 1 km training grid, (b) the same on the 500 m test grid,
(c) optimal policy on the 500 m grid (optimal value function + optimal moves).
"""

from src.experiments.fig6.experiment import run

__all__ = ["run"]
