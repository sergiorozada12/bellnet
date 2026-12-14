"""Training BellNet by minimising a Bellman residual.

The network is trained without supervision from q*: from an initial
``(q_0, Pi_0)`` (``q_0 ~ N(0, I)``, ``Pi_0`` uniform) it produces ``(q, Pi)``
and the loss is the squared residual of the Bellman equation of ``Pi`` at
``q``. :class:`TrainConfig` holds every option; its defaults are the
grid-world setting (paper Figs. 1-3).

Loss (``TrainConfig.loss``):

* ``original_with_detach``: ``||q - (r + gamma P_pi q)||^2`` with the target
  detached (grid worlds);
* ``residual``: the same residual with only the policy detached, so gradients
  also flow through the target (NYC taxi, paper Fig. 6). Once the improvement layer
  is greedy this is the Bellman optimality residual, whose only zero is q*.

``log_loss`` minimises the log of the loss, which keeps a useful gradient when
the residual is small.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, Dataset

from src.model import TAU_RULES, BellNet, policy_operator

LOSSES = ("original_with_detach", "residual")


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters of one training run (defaults = grid-world setting)."""

    K: int = 5                        # filter order
    U: int = 5                        # number of unrolls
    loss: str = "original_with_detach"
    log_loss: bool = False            # minimise log(loss) instead of the loss
    detach_policy: bool = False       # no gradient through the improvement layers
    gamma: float = 0.99
    tau: float = 1.0                  # softmax temperature; floor of a tau_rule
    tau_rule: str = "constant"        # constant | exponential (src.model.Temperature)
    tau_a: float = 0.1                # exponential: amplitude
    tau_rho: float = 0.7              # exponential: decay per unroll
    tau_cut: Optional[int] = None     # exponential: greedy (tau) from this unroll on
    lr: float = 2e-3                  # Adam, cosine decay to 0 over training
    epochs: int = 3000                # one optimisation step per epoch

    def __post_init__(self):
        assert self.loss in LOSSES, self.loss
        assert self.tau_rule in TAU_RULES, self.tau_rule

    def to_dict(self) -> dict:
        return asdict(self)


def tau_params(cfg: TrainConfig) -> dict:
    """Parameters of the temperature rule (empty for a constant tau)."""
    if cfg.tau_rule == "exponential":
        return dict(a=cfg.tau_a, rho=cfg.tau_rho, cut=cfg.tau_cut)
    return {}


def build_model(env, cfg: TrainConfig) -> BellNet:
    return BellNet.for_env(env, cfg.K, cfg.U, tau=cfg.tau, tau_rule=cfg.tau_rule,
                           tau_params=tau_params(cfg), detach_policy=cfg.detach_policy)


class InitialStates(Dataset):
    """``N`` initial pairs ``(q_0, Pi_0)``: ``q_0 ~ N(0, I)``, ``Pi_0`` uniform."""

    def __init__(self, nS: int, nA: int, N: int = 1):
        self.policies = torch.ones(N, nS, nA) / nA
        self.qs = torch.randn(N, nS * nA)

    def __len__(self) -> int:
        return len(self.policies)

    def __getitem__(self, idx):
        return self.qs[idx], self.policies[idx]


class BellNetModule(pl.LightningModule):
    """Lightning wrapper that trains a :class:`BellNet` on one environment."""

    def __init__(self, env, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        self.nS, self.nA = env.nS, env.nA
        self.register_buffer("P", env.P.clone())
        self.register_buffer("r", env.r.clone())
        self.model = build_model(env, cfg)
        # Reproducibility note: the code that produced the published results
        # also built a second, unused BellNet at this point, which draws one
        # more coefficient vector from the global RNG. Drawing it here keeps
        # the random stream (and therefore every result) bit-identical.
        build_model(env, cfg)
        with torch.no_grad():
            self.model.h[0] = self.model.h[0].abs()      # reward weight starts >= 0

    def _bellman_loss(self, q: torch.Tensor, Pi: torch.Tensor) -> torch.Tensor:
        if self.cfg.loss == "original_with_detach":
            target = self.r + self.cfg.gamma * policy_operator(self.P, Pi.detach())(q.detach())
        else:
            target = self.r + self.cfg.gamma * policy_operator(self.P, Pi.detach())(q)
        return mse_loss(q.view(self.nS, self.nA), target.view(self.nS, self.nA))

    def training_step(self, batch, batch_idx):
        q0, Pi0 = batch
        q, Pi = self.model(q0, Pi0)
        loss = self._bellman_loss(q, Pi)
        self.log("loss", loss, on_step=False, on_epoch=True)
        return torch.log(loss + 1e-12) if self.cfg.log_loss else loss

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(self.trainer.max_epochs)))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}

    def train_dataloader(self):
        return DataLoader(InitialStates(self.nS, self.nA), batch_size=1, shuffle=True)


class _LossHistory(pl.Callback):
    def __init__(self):
        self.losses: List[float] = []

    def on_train_epoch_end(self, trainer, pl_module):
        v = trainer.callback_metrics.get("loss")
        self.losses.append(float(v) if v is not None else float("nan"))


def train(env, cfg: TrainConfig, seed: int) -> Tuple[torch.Tensor, List[float], float]:
    """Train BellNet on ``env`` (on CPU, deterministically from ``seed``).

    Returns the learned coefficients ``h``, the per-epoch loss and the wall
    time in seconds.
    """
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 31 - 1))
    module = BellNetModule(env, cfg)
    history = _LossHistory()
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # Lightning's GPU / num_workers hints
        trainer = pl.Trainer(max_epochs=cfg.epochs, accelerator="cpu",
                             enable_progress_bar=False, enable_model_summary=False,
                             logger=False, enable_checkpointing=False,
                             callbacks=[history])
        trainer.fit(module)
    return module.model.h.detach().clone(), history.losses, time.time() - t0
