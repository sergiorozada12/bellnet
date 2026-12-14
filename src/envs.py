"""Tabular grid-world MDPs used in the experiments.

Every environment is a :class:`CliffGridWorld`: a deterministic (optionally
windy) grid with cliff cells, a start cell and an absorbing goal. The MDP is
exposed in matrix form, which is what BellNet operates on:

* ``P``: transition matrix of shape ``(nS * nA, nS)``; row ``s * nA + a`` is the
  next-state distribution after taking action ``a`` in state ``s``.
* ``r``: expected immediate reward, shape ``(nS * nA,)``.

Models are always trained on :data:`TRAIN_ENV` (the standard 4x12 cliff walk)
and evaluated, without retraining, on every environment in :data:`ENVS`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional, Tuple

import torch

# Actions, shared by all grids.
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
N_ACTIONS = 4
# (dx, dy) in image coordinates (y grows downwards), used for drawing arrows.
ACTION_DELTA: Dict[int, Tuple[int, int]] = {UP: (0, -1), RIGHT: (1, 0),
                                            DOWN: (0, 1), LEFT: (-1, 0)}

Cell = Tuple[int, int]


class CliffGridWorld:
    """Grid world with cliff cells and an absorbing goal.

    States are numbered row-major, ``s = row * ncols + col``, with row 0 at the
    top. Dynamics:

    * a regular move costs ``step_reward``; moving into a wall leaves the agent
      in place (same cost);
    * moving into a cliff cell costs ``cliff_reward`` and teleports the agent
      back to ``start``;
    * the goal is absorbing with zero reward.

    ``wind`` optionally makes some cells stochastic: ``{state: (p, direction)}``
    replaces the chosen action by ``direction`` with probability ``p``.
    """

    def __init__(self, nrows: int, ncols: int, cliff: Iterable[Cell],
                 start: Cell, goal: Cell, cliff_reward: float = -100.0,
                 step_reward: float = -1.0,
                 wind: Optional[Dict[int, Tuple[float, int]]] = None) -> None:
        self.nrows, self.ncols = nrows, ncols
        self.nS, self.nA = nrows * ncols, N_ACTIONS
        self.start, self.goal = tuple(start), tuple(goal)
        self.start_state = self.start[0] * ncols + self.start[1]
        self.goal_state = self.goal[0] * ncols + self.goal[1]
        self.cliff_set = frozenset(r * ncols + c for r, c in cliff)
        self.cliff_reward, self.step_reward = cliff_reward, step_reward
        self.wind = dict(wind or {})
        if self.goal_state in self.cliff_set or self.start_state in self.cliff_set:
            raise ValueError("start and goal cannot be cliff cells")
        self.P, self.r = self._build_dynamics()

    def _next_state(self, s: int, a: int) -> int:
        row, col = divmod(s, self.ncols)
        if a == UP:
            row = max(row - 1, 0)
        elif a == RIGHT:
            col = min(col + 1, self.ncols - 1)
        elif a == DOWN:
            row = min(row + 1, self.nrows - 1)
        else:
            col = max(col - 1, 0)
        return row * self.ncols + col

    def _build_dynamics(self) -> Tuple[torch.Tensor, torch.Tensor]:
        nS, nA = self.nS, self.nA
        P = torch.zeros(nS * nA, nS)
        r = torch.zeros(nS * nA)
        for s in range(nS):
            for a in range(nA):
                idx = s * nA + a
                if s == self.goal_state:          # absorbing, zero reward
                    P[idx, s] = 1.0
                    continue
                s_next = self._next_state(s, a)
                if s_next in self.cliff_set:
                    P[idx, self.start_state] = 1.0
                    r[idx] = self.cliff_reward
                else:
                    P[idx, s_next] = 1.0
                    r[idx] = self.step_reward
        # Wind: with probability p the chosen action is replaced by `direction`.
        P_det, r_det = P.clone(), r.clone()
        for s, (p, direction) in self.wind.items():
            if p <= 0.0 or s == self.goal_state:
                continue
            for a in range(nA):
                idx, idx_w = s * nA + a, s * nA + direction
                P[idx] = (1.0 - p) * P_det[idx] + p * P_det[idx_w]
                r[idx] = (1.0 - p) * r_det[idx] + p * r_det[idx_w]
        return P, r

    def __repr__(self) -> str:
        return (f"CliffGridWorld({self.nrows}x{self.ncols}, "
                f"cliff={len(self.cliff_set)} cells, start={self.start}, "
                f"goal={self.goal}, windy_cells={len(self.wind)})")


# ── The five environments of the paper ──────────────────────────────────────

def original() -> CliffGridWorld:
    """Standard 4x12 cliff walk: cliff on the bottom row (training env)."""
    return CliffGridWorld(4, 12, cliff=[(3, c) for c in range(1, 11)],
                          start=(3, 0), goal=(3, 11))


def mirrored() -> CliffGridWorld:
    """Cliff, start and goal reflected to the top row."""
    return CliffGridWorld(4, 12, cliff=[(0, c) for c in range(1, 11)],
                          start=(0, 0), goal=(0, 11))


def vertical() -> CliffGridWorld:
    """Interior vertical barrier (rows 1-2, column 6); goal at the top right."""
    return CliffGridWorld(4, 12, cliff=[(r, 6) for r in (1, 2)],
                          start=(3, 0), goal=(0, 11))


def large() -> CliffGridWorld:
    """The original layout scaled to 8x24 (four times as many states)."""
    return CliffGridWorld(8, 24, cliff=[(7, c) for c in range(1, 23)],
                          start=(7, 0), goal=(7, 23))


def wind() -> CliffGridWorld:
    """Original layout plus a downward wind (p = 0.1) right above the cliff."""
    return CliffGridWorld(4, 12, cliff=[(3, c) for c in range(1, 11)],
                          start=(3, 0), goal=(3, 11),
                          wind={2 * 12 + c: (0.10, DOWN) for c in range(1, 11)})


@dataclass(frozen=True)
class EnvSpec:
    """An evaluation environment.

    ``eval_index`` fixes the seed of the initial ``q_0`` used when evaluating
    a trained model on this environment (see :func:`src.sweep.eval_seed`). It
    is part of the experimental protocol and must not change.
    """

    key: str
    title: str
    build: Callable[[], CliffGridWorld]
    eval_index: int


ENVS: Dict[str, EnvSpec] = {
    "original": EnvSpec("original", "Original", original, 0),
    "mirrored": EnvSpec("mirrored", "Mirrored", mirrored, 1),
    "vertical": EnvSpec("vertical", "Vertical", vertical, 2),
    "large":    EnvSpec("large", "Large", large, 3),
    "wind":     EnvSpec("wind", "Wind", wind, 6),
}
TRAIN_ENV = "original"
