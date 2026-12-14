"""Experiment fig3 (maps of paper Figs. 1 and 2): policy maps of one trained BellNet on the five environments.

A single model (K = 10, U = 10, first seed), trained on the original grid,
is run without retraining on every environment. Colour: the network's value
estimate ``max_a q(s, a)``, normalised per environment; arrows: greedy action
(white if optimal, red otherwise).
"""

from src.experiments.fig3.experiment import K, U, run

__all__ = ["K", "U", "run"]
