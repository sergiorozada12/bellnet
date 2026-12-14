"""BellNet: unrolled policy iteration with graph-filter evaluation layers.

One unroll = one policy-evaluation layer followed by one policy-improvement
layer. The evaluation layer is a polynomial graph filter on the state-action
transition graph ``P_pi = P Pi_ext``,

    q' = sum_{k=0}^{K} h_k P_pi^k r + h_{K+1} P_pi^{K+1} q,

with a single coefficient vector ``h`` shared by all unrolls. With
``h_k = gamma^k`` it is exactly ``K + 1`` sweeps of the Bellman evaluation
operator, i.e. truncated policy iteration. The improvement layer is a softmax
with temperature ``tau``, constant or set per unroll by :class:`Temperature`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Filter coefficients are initialised as h ~ N(0, H_INIT_STD^2).
H_INIT_STD = 0.1


def lift_policy(Pi: torch.Tensor) -> torch.Tensor:
    """Lift a policy ``(nS, nA)`` to the ``(nS, nS * nA)`` matrix Pi_ext.

    ``P @ lift_policy(Pi)`` is the state-action transition matrix under ``Pi``.
    A leading batch dimension of size one is accepted.
    """
    nS, nA = Pi.shape[-2:]
    Pi_ext = torch.zeros(nS, nS * nA, dtype=Pi.dtype, device=Pi.device)
    rows = torch.arange(nS, device=Pi.device).repeat_interleave(nA)
    cols = torch.arange(nS * nA, device=Pi.device)
    Pi_ext[rows, cols] = Pi.flatten()
    return Pi_ext


def policy_operator(P: torch.Tensor, Pi: torch.Tensor):
    """The map ``x -> P_pi x`` with ``P_pi = P Pi_ext``.

    For a dense ``P`` (grid worlds) it forms ``P_pi``; for a sparse ``P``
    (:mod:`src.envs_nyc`) it never does: ``P_pi x = P (sum_a Pi[s, a] x[s, a])``.
    """
    if P.is_sparse:
        nS, nA = Pi.shape[-2:]
        Pi = Pi.reshape(nS, nA)
        return lambda x: torch.sparse.mm(
            P, (Pi * x.reshape(nS, nA)).sum(dim=1, keepdim=True)).squeeze(1)
    P_pi = P @ lift_policy(Pi)
    return lambda x: P_pi @ x


class EvaluationLayer(nn.Module):
    """Policy evaluation as a polynomial graph filter on ``P_pi``."""

    def __init__(self, P: torch.Tensor, r: torch.Tensor, K: int, h: nn.Parameter):
        super().__init__()
        self.K = K
        self.register_buffer("P", P)
        self.register_buffer("r", r)
        self.h = h

    def forward(self, q: torch.Tensor, Pi: torch.Tensor) -> torch.Tensor:
        P_pi = policy_operator(self.P, Pi)
        h = self.h
        # Reward term: sum_{k=0}^{K} h_k P_pi^k r.
        out = h[0] * self.r
        r_k = self.r.clone()
        for k in range(1, self.K + 1):
            r_k = P_pi(r_k)
            out = out + h[k] * r_k
        # Feedback term: h_{K+1} P_pi^{K+1} q.
        q_k = q.clone()
        for _ in range(self.K + 1):
            q_k = P_pi(q_k)
        return out + h[self.K + 1] * q_k


class ImprovementLayer(nn.Module):
    """Soft policy improvement: ``Pi = softmax(q / tau)`` over actions."""

    def __init__(self, nS: int, nA: int, tau: float):
        super().__init__()
        self.nS, self.nA, self.tau = nS, nA, tau

    def forward(self, q: torch.Tensor, tau: Optional[float] = None) -> torch.Tensor:
        return F.softmax(q.view(self.nS, self.nA) / (self.tau if tau is None else tau), dim=1)


TAU_RULES = ("constant", "exponential")


class Temperature:
    """Global temperature of the improvement layer at unroll ``u = 1, 2, ...``.

    * ``constant``:    tau_u = tau
    * ``exponential``: tau_u = tau + a rho^u for u < cut, tau afterwards

    With a small floor ``tau`` the exponential rule is soft over the first
    unrolls, while the values still move, and greedy afterwards.
    """

    def __init__(self, rule: str = "constant", tau: float = 1.0, a: float = 0.1,
                 rho: float = 0.7, cut: Optional[int] = None):
        assert rule in TAU_RULES, rule
        self.rule, self.tau, self.a, self.rho, self.cut = rule, tau, a, rho, cut
        self.u = 0

    def start(self) -> None:
        self.u = 0

    def __call__(self) -> float:
        self.u += 1
        if self.rule == "exponential" and (self.cut is None or self.u < self.cut):
            return self.tau + self.a * self.rho ** self.u
        return self.tau


class BellNet(nn.Module):
    """``U`` unrolls of (evaluation, improvement) sharing one coefficient vector ``h``.

    Because ``h`` does not depend on the MDP, a trained ``h`` can be loaded
    (:meth:`load_coefficients`) into a BellNet built for a different
    environment or with a different number of unrolls. ``temperature``
    (optional) replaces the constant ``tau`` by a :class:`Temperature` rule;
    with ``detach_policy`` no gradient flows through the improvement layers.
    """

    def __init__(self, P: torch.Tensor, r: torch.Tensor, nS: int, nA: int, K: int, U: int,
                 tau: float = 1.0, temperature: Optional[Temperature] = None,
                 detach_policy: bool = False):
        super().__init__()
        self.nS, self.nA, self.K, self.U = nS, nA, K, U
        self.temperature, self.detach_policy = temperature, detach_policy
        self.h = nn.Parameter(torch.randn(K + 2) * H_INIT_STD)
        self.layers = nn.ModuleList()
        for _ in range(U):
            self.layers.append(EvaluationLayer(P, r, K, self.h))
            self.layers.append(ImprovementLayer(nS, nA, tau))

    @classmethod
    def for_env(cls, env, K: int, U: int, tau: float = 1.0, tau_rule: str = "constant",
                tau_params: Optional[dict] = None, detach_policy: bool = False) -> "BellNet":
        """Build a BellNet for an environment exposing ``P, r, nS, nA``. A ``tau_rule`` other
        than ``constant`` uses ``tau`` as its floor and ``tau_params`` (a, rho, cut)."""
        temperature = None
        if tau_rule != "constant":
            temperature = Temperature(tau_rule, tau, **(tau_params or {}))
        return cls(env.P, env.r, env.nS, env.nA, K, U, tau=tau, temperature=temperature,
                   detach_policy=detach_policy)

    @torch.no_grad()
    def load_coefficients(self, h: torch.Tensor) -> None:
        self.h.copy_(h)

    def _improve(self, layer: ImprovementLayer, q: torch.Tensor) -> torch.Tensor:
        if self.detach_policy:
            q = q.detach()
        return layer(q, None if self.temperature is None else self.temperature())

    def forward_all(self, q0: torch.Tensor, Pi0: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """``(q, Pi)`` after every unroll."""
        q, Pi, outputs = q0.squeeze(), Pi0, []
        if self.temperature is not None:
            self.temperature.start()
        for layer in self.layers:
            if isinstance(layer, EvaluationLayer):
                q = layer(q, Pi)
            else:
                Pi = self._improve(layer, q)
                outputs.append((q, Pi))
        return outputs

    def forward(self, q0: torch.Tensor, Pi0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Final ``(q, Pi)``: ``q`` has shape ``(nS * nA,)``, ``Pi`` ``(nS, nA)``."""
        return self.forward_all(q0, Pi0)[-1]
