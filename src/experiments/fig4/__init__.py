"""Experiment fig4 (paper Fig. 5): the NYC taxi models on the test MDPs (src.envs_nyc, 32 x 40 grid).

For K = 1, 5, 10, 15, the best-recipe BellNet models of experiment fig7 (one model per seed, the temperature cut
at u = 6) are unrolled U' = 1, 3, ..., 29 times, against policy iteration with the same K and U'
(q_0 = 0). The two test MDPs (fares x 3, pickup density squared) on which the
models, trained on the training MDP, are run without retraining.
"""

from src.experiments.fig4.experiment import run

__all__ = ["run"]
