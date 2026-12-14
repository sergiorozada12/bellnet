"""Experiment fig7 (paper Fig. 6, tables): ablation of BellNet's training recipe on the NYC taxi MDP (src.envs_nyc), against
the baselines, on three test MDPs.

Models are trained on the 32 x 40 training MDP only, from a random h. Reference row per K (K = 1, 5, 10,
15): the best recipe for that K, the base recipe (src.experiments.nyc.CONFIG) with a fixed number of
training unrolls: U = 70 (and 3000 epochs) for K = 1, U = 30 for K = 5, U = 20 for K = 10 and U = 12 for
K = 15 (one model per seed, unrolled to any U'; the models of experiments fig4 and fig5). Row groups: the
baselines (h left at its random initialisation, the Bellman filter h_k = gamma^k, policy iteration with
the same K); training (MSE loss instead of the log loss, TD loss with the target detached, full
backpropagation through the policy); architecture (fixed U = 10, 20, 30, 50, 70 training unrolls);
temperature (constant tau = 1, 1e-1, 1e-3, 1e-5). Each non-baseline row changes one component of the
best recipe of its column. One table per test MDP, side by side in paper Fig. 6: Original (the training MDP),
fares x 3,
pickup density squared. Entry: unrolls U' from which >= 99 % optimal actions are kept up to U' = 200.
"""

from src.experiments.fig7.experiment import plot, run

__all__ = ["plot", "run"]
