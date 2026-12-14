"""Experiment fig1 (paper Figs. 1 and 2): % optimal actions of BellNet vs. filter order K and number of unrolls U.

BellNet is trained on the original 4x12 cliff walk and evaluated, without
retraining, on the five environments (columns). Top row: vs. K with U fixed;
bottom row: vs. U with K fixed (three fixed values per panel).
Curves are medians over ``N_RUNS`` training seeds with the interquartile
range shaded; the dashed curves are the matched policy-iteration baseline.
"""

from src.experiments.fig1.experiment import (FIXED, N_RUNS, cells, run)

__all__ = ["FIXED", "N_RUNS", "cells", "run"]
