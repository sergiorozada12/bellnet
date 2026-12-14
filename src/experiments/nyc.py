"""Shared pieces of the NYC taxi figures (paper Figs. 4-6): base training recipe, test protocol, grids,
BellNet and policy-iteration curves."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from src.envs_nyc import GAMMA, nyc_taxi
from src.evaluation import decision_states, optimal_actions, robust_optimal_q
from src.model import BellNet, policy_operator
from src.training import TrainConfig, tau_params

Q0_SEEDS = (1234, 1235, 1236)         # q_0 ~ N(0, I) at test; median over them
PI_SEEDS = (0, 1, 2)                  # tie-break seeds of policy iteration; median over them
# Base recipe (the best recipe of each K sets the number of training unrolls U, see fig7.experiment.BEST):
# full Bellman residual of the network's own policy (only the policy detached) after a fixed number U of
# unrolls, log loss; temperature 0.07 * 0.75^u for u < 6, then greedy (floor tau = 1e-5); random initial h
# (src.model.H_INIT_STD).
CONFIG = TrainConfig(U=20, loss="residual", log_loss=True, detach_policy=True, tau=1e-5,
                     tau_rule="exponential", tau_a=0.07, tau_rho=0.75, tau_cut=6, epochs=1000, gamma=GAMMA)


@lru_cache(maxsize=None)
def env_of(n: int, **kw):
    """(env, optimal-action mask, decision states) of the n-wide NYC grid (variant kw)."""
    env = nyc_taxi(n, **kw)
    opt = optimal_actions(robust_optimal_q(env, GAMMA).numpy(), env.nS, env.nA)
    return env, opt, np.array(decision_states(env))


def agreement(q, env, opt, ds) -> float:
    """% of decision states whose greedy action is optimal."""
    a = q.view(env.nS, env.nA).argmax(1).numpy()
    return 100.0 * float(opt[ds, a[ds]].mean())


def bellnet_curve(env, opt, ds, cfg: TrainConfig, K: int, h, U: int) -> list:
    """% optimal actions after each of U unrolls (q_0 ~ N(0, I), Pi_0 uniform; median over Q0_SEEDS)."""
    net = BellNet.for_env(env, K, U, tau=cfg.tau, tau_rule=cfg.tau_rule, tau_params=tau_params(cfg))
    net.load_coefficients(torch.tensor(h))
    out = []
    for s in Q0_SEEDS:
        torch.manual_seed(s)
        q0, Pi0 = torch.randn(env.nS * env.nA), torch.full((env.nS, env.nA), 1.0 / env.nA)
        with torch.no_grad():
            out.append([agreement(q, env, opt, ds) for q, _ in net.forward_all(q0, Pi0)])
    return np.median(out, 0).tolist()


def pi_curve(env, opt, ds, K: int, U: int) -> list:
    """Greedy truncated policy iteration (q_0 = 0, K + 1 sweeps per unroll, random tie-break; median
    over PI_SEEDS)."""
    nS, nA = env.nS, env.nA
    Pm, r = env.P.double(), env.r.double()
    curves = []
    for sd in PI_SEEDS:
        gen = torch.Generator().manual_seed(sd)
        q, c = torch.zeros(nS * nA, dtype=torch.float64), []
        for _ in range(U):
            Q = q.view(nS, nA)
            ties = (Q >= Q.max(1, keepdim=True).values - 1e-12).double()
            a = torch.multinomial(ties / ties.sum(1, keepdim=True), 1, generator=gen).squeeze(1)
            Pi = torch.zeros(nS, nA, dtype=torch.float64); Pi[torch.arange(nS), a] = 1
            op = policy_operator(Pm, Pi)
            for _ in range(K + 1):
                q = r + GAMMA * op(q)
            c.append(agreement(q, env, opt, ds))
        curves.append(c)
    return np.median(curves, 0).tolist()
