"""Evaluation: exact policy evaluation, q*, the metrics and the
policy-iteration baseline.

The figures report ``agreement``, the percentage of decision states whose
greedy action is optimal. :func:`metrics` also records the policy optimality
gap ``POG = ||q_pi - q*||^2 / ||q*||^2`` of the greedy policy (``q_pi`` its
exact action-value function), a Bellman residual and the distance to q*.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.model import BellNet, lift_policy, policy_operator
from src.training import InitialStates


# ── Policies and exact evaluation ───────────────────────────────────────────

def greedy_policy(Pi: torch.Tensor) -> torch.Tensor:
    """Deterministic greedy policy; ties are broken uniformly at random.

    Non-finite rows (a diverged network) are treated as a tie among all
    actions instead of failing.
    """
    Pi = torch.nan_to_num(Pi, nan=0.0, posinf=0.0, neginf=0.0)
    is_max = Pi == Pi.max(dim=1, keepdim=True).values
    is_max = is_max | (is_max.sum(dim=1, keepdim=True) == 0)
    action = torch.multinomial(is_max.float(), num_samples=1).squeeze(1)
    Pi_det = torch.zeros_like(Pi)
    Pi_det[torch.arange(Pi.shape[0]), action] = 1.0
    return Pi_det


def _evaluate_policy_sparse(env, Pi: torch.Tensor, gamma: float) -> torch.Tensor:
    """Exact ``q_pi`` for a sparse ``env.P``, solved on the state space:
    ``v = (I - gamma Pi_ext P)^{-1} Pi_ext r`` and ``q = r + gamma P v``."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    nS, nA = env.nS, env.nA
    P = env.P.coalesce()
    idx = P.indices().numpy()
    P = sp.csr_matrix((P.values().double().numpy(), (idx[0], idx[1])),
                      shape=tuple(P.shape))
    Pi_ext = sp.csr_matrix((Pi.double().flatten().numpy(),
                            (np.repeat(np.arange(nS), nA), np.arange(nS * nA))),
                           shape=(nS, nS * nA))
    r = env.r.double().numpy()
    v = spsolve((sp.identity(nS, format="csc") - gamma * (Pi_ext @ P)).tocsc(),
                Pi_ext @ r)
    return torch.from_numpy(r + gamma * (P @ v)).to(env.r.dtype)


def evaluate_policy(env, Pi: torch.Tensor, gamma: float) -> torch.Tensor:
    """Exact ``q_pi = (I - gamma P_pi)^{-1} r`` (solved in float64)."""
    if env.P.is_sparse:
        return _evaluate_policy_sparse(env, Pi, gamma)
    P_pi = env.P @ lift_policy(Pi)
    A = torch.eye(P_pi.shape[0], dtype=torch.float64) - gamma * P_pi.double()
    b = env.r.double()
    try:
        q = torch.linalg.solve(A, b)
    except RuntimeError:          # singular system: fall back to least squares
        q = torch.linalg.lstsq(A, b.unsqueeze(1)).solution.squeeze(1)
    return q.to(env.r.dtype)


def optimal_q(env, gamma: float, max_iter: int = 1000) -> torch.Tensor:
    """q* by exact policy iteration (grid worlds; ties go to the first action)."""
    nS, nA = env.nS, env.nA
    Pi = torch.full((nS, nA), 1.0 / nA)
    for _ in range(max_iter):
        q = evaluate_policy(env, Pi, gamma)
        Pi_new = torch.zeros(nS, nA)
        Pi_new[torch.arange(nS), q.view(nS, nA).argmax(dim=1)] = 1.0
        if torch.equal(Pi_new, Pi):
            return q
        Pi = Pi_new
    raise RuntimeError("policy iteration did not converge")


def robust_optimal_q(env, gamma: float, max_iter: int = 1000) -> torch.Tensor:
    """q* by exact policy iteration that only switches action on a strict improvement
    (> 1e-9), so exact ties (e.g. cruise vs move in symmetric cells) cannot make it
    cycle (NYC taxi MDP)."""
    nS, nA = env.nS, env.nA
    a = torch.zeros(nS, dtype=torch.long)
    for _ in range(max_iter):
        Pi = torch.zeros(nS, nA); Pi[torch.arange(nS), a] = 1
        q = evaluate_policy(env, Pi, gamma).view(nS, nA)
        best = q.argmax(1)
        better = q[torch.arange(nS), best] > q[torch.arange(nS), a] + 1e-9
        if not better.any():
            return q.reshape(-1)
        a = torch.where(better, best, a)
    raise RuntimeError("policy iteration did not converge")


def pog(q_pi: torch.Tensor, q_star: torch.Tensor) -> float:
    """Policy optimality gap ``||q_pi - q*||^2 / ||q*||^2``."""
    return float((torch.norm(q_pi - q_star) / torch.norm(q_star)) ** 2)


def optimal_actions(q_star: np.ndarray, nS: int, nA: int,
                    tol: float = 1e-6) -> np.ndarray:
    """Boolean ``(nS, nA)`` mask of *all* optimal actions in each state."""
    Q = np.asarray(q_star).reshape(nS, nA)
    return Q >= Q.max(axis=1, keepdims=True) - tol


def decision_states(env) -> list:
    """States where the agreement metric is computed: all but the grid's cliff
    cells and goal, or the env's ``irrelevant_states`` (water cells and sink of the NYC MDP)."""
    if hasattr(env, "irrelevant_states"):
        skip = set(env.irrelevant_states)
    else:
        skip = set(env.cliff_set) | {env.goal_state}
    return [s for s in range(env.nS) if s not in skip]


def agreement(env, actions: np.ndarray, opt: np.ndarray) -> float:
    """% of decision states whose action in ``actions`` (one per state) is optimal
    (``opt`` from :func:`optimal_actions`)."""
    return 100.0 * float(np.mean([opt[s, actions[s]] for s in decision_states(env)]))


def metrics(env, q: torch.Tensor, Pi: torch.Tensor, q_star: torch.Tensor,
            gamma: float) -> Dict[str, float]:
    """Metrics of a network output ``(q, Pi)`` on ``env``.

    * ``pog``: policy optimality gap of the greedy policy;
    * ``agreement``: % of decision states where the greedy action of ``q`` is optimal;
    * ``bellman_error``: relative residual ``||q - (r + gamma P_pi q)|| / ||.||``
      under the greedy policy;
    * ``og``: relative distance ``||q - q*|| / ||q*||``.
    """
    nS, nA = env.nS, env.nA
    q, Pi = q.detach().flatten(), Pi.detach()
    Pi_det = greedy_policy(Pi)
    target = env.r + gamma * policy_operator(env.P, Pi_det)(q)
    q_pi = evaluate_policy(env, Pi_det, gamma)
    opt = optimal_actions(q_star.numpy(), nS, nA)
    return {
        "pog": pog(q_pi, q_star),
        "agreement": agreement(env, q.view(nS, nA).numpy().argmax(axis=1), opt),
        "bellman_error": float(torch.norm(q - target) / torch.norm(target)),
        "og": float(torch.norm(q - q_star) / torch.norm(q_star)),
    }


# ── Running a trained model on an environment ───────────────────────────────

def run_bellnet(env, h: torch.Tensor, K: int, U: int, q0_seed: int,
                tau: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward pass of a BellNet with learned coefficients ``h`` on ``env``.

    ``U`` may differ from the number of unrolls used in training (paper Fig. 3).
    The initial ``q_0`` is drawn after seeding the RNG with ``q0_seed``.
    """
    model = BellNet.for_env(env, K, U, tau=tau)
    model.load_coefficients(h)
    torch.manual_seed(q0_seed)
    q0, Pi0 = InitialStates(env.nS, env.nA)[0]
    with torch.no_grad():
        q, Pi = model(q0, Pi0)
    return q, Pi


# ── Policy-iteration baseline (grid worlds) ─────────────────────────────────

def policy_iteration_policies(env, gamma: float, K: int, U_max: int, seed: int
                              ) -> List[torch.Tensor]:
    """Truncated policy iteration matched to a BellNet with filter order ``K``.

    Starting from ``q = 0``, each iteration is a greedy improvement followed by
    ``K + 1`` sweeps of the Bellman evaluation operator, i.e. BellNet with
    ``h_k = gamma^k`` and a hard (max) improvement; ties are broken uniformly
    at random (RNG seeded with ``seed``). Returns the final greedy policy
    ``(nS, nA)`` after ``U = 1, ..., U_max`` iterations.
    """
    nS, nA = env.nS, env.nA
    torch.manual_seed(seed)

    def improve(q):
        Q = q.view(nS, nA)
        ties = (Q >= Q.max(dim=1, keepdim=True).values - 1e-12).to(q.dtype)
        return greedy_policy(ties / ties.sum(dim=1, keepdim=True))

    q = torch.zeros(nS * nA, dtype=env.r.dtype)
    Pi, policies = improve(q), []
    for _ in range(U_max):
        P_pi = policy_operator(env.P, Pi)
        for _ in range(K + 1):
            q = env.r + gamma * P_pi(q)
        Pi = improve(q)
        policies.append(Pi)
    return policies


@lru_cache(maxsize=None)
def _pi_runs(env_key: str, K: int, U: int, n_seeds: int, gamma: float,
             q_star_bytes: bytes) -> Tuple[float, ...]:
    """% optimal actions of the baseline after ``U`` iterations, one value per tie-break seed."""
    from src.envs import ENVS
    env = ENVS[env_key].build()
    opt = optimal_actions(np.frombuffer(q_star_bytes, dtype=np.float32), env.nS, env.nA)
    out = []
    for s in range(n_seeds):
        Pi = policy_iteration_policies(env, gamma, K, U, s)[-1]
        out.append(agreement(env, Pi.numpy().argmax(axis=1), opt))
    return tuple(out)


def policy_iteration_agreement_median(env_key: str, q_star: np.ndarray, gamma: float,
                                      K: int, U: int, n_seeds: int) -> float:
    """Median % of optimal actions of the policy-iteration baseline over ``n_seeds`` tie-breaks."""
    q = np.ascontiguousarray(q_star, dtype=np.float32)
    return float(np.median(_pi_runs(env_key, int(K), int(U), int(n_seeds), float(gamma), q.tobytes())))
