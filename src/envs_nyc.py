"""Single-taxi passenger-seeking MDP on New York City (Manhattan + Brooklyn + Queens).

Built from TLC yellow-taxi trips with GPS coordinates (January 2015 weekdays, 8-10 am) and the
TLC zone polygons, both preprocessed into ``data/nyc_boro.npz`` (see ``data/prepare_nyc.py``).

* Grid: a 32 x 40 km box (State Plane Long Island, north up) split into ``n x 1.25 n`` cells of
  ``32 / n`` km; n = 16, 32, 64, 128 are nested. A cell is land if its centre lies in a TLC zone,
  or a river-crossing cell if it lies on one of 7 car crossings (Brooklyn-Battery tunnel,
  Brooklyn / Manhattan / Williamsburg bridges, Queens-Midtown tunnel, Queensboro and RFK
  bridges). Water is impassable; the largest 4-connected land component is kept.
* State: the cell of the empty taxi (+ an absorbing sink). Actions: up, right, down, left,
  cruise (stay). A move succeeds with probability 1 - slip, costs ``cost_km`` $/km
  (cruising costs half).
* Pickup: on entering a cell the taxi picks up a passenger with probability p (per step, proportional
  to the distance driven: p = p_km * cell size). p_km comes from the GPS pickup density on a
  125 m raster, Gaussian-smoothed (150 m), scaled to ``pmax`` at its 90th percentile and
  averaged over the cell.
* Trip: one of M = 200 real trips starting in the origin's 500 m block is drawn; the fare is
  earned, the taxi reappears at the drop-off cell after tau = L1 distance (cells) steps. This
  is a semi-MDP folded into the MDP: the drop-off is reached with weight gamma^(tau-1), the
  rest of the mass goes to the sink.
* Rewards are centred by c per elapsed step (c = (1 - gamma) mean v* over land), which is
  policy-invariant, and divided by the reward range of the 32 x 40 training grid.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from matplotlib.path import Path as MPath
from scipy import ndimage

DATA = Path(__file__).resolve().parents[1] / "data" / "nyc_boro.npz"
GAMMA = 0.99
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1), (0, 0))      # (d row, d col): up, right, down, left, stay
BOX_W, BOX_H, ASPECT = 32.0, 40.0, 1.25                # km; grids are n x 1.25 n
NB, SIGMA_KM, NBLK, M = 256, 0.15, 64, 200             # density raster 125 m, origin blocks 500 m
TRAIN_N = 32                                           # 1 km training grid


class TabularMDP:
    """``P`` sparse ``(nS * nA, nS)``, ``r`` ``(nS * nA,)``; ``irrelevant_states`` are left out of
    the optimal-action metric (water cells and the sink)."""

    def __init__(self, nS, nA, rows, cols, vals, r, irrelevant, name):
        P = sp.csr_matrix((vals, (rows, cols)), shape=(nS * nA, nS))
        P.sum_duplicates()
        s = np.asarray(P.sum(1)).ravel()
        assert np.allclose(s, 1, atol=1e-5), (name, s.min(), s.max())
        coo = P.tocoo()
        self.nS, self.nA, self.name = nS, nA, name
        self.P = torch.sparse_coo_tensor(np.vstack([coo.row, coo.col]), coo.data.astype(np.float32),
                                         size=coo.shape).coalesce()
        self.r = torch.as_tensor(np.asarray(r, dtype=np.float32))
        self.irrelevant_states = frozenset(irrelevant)


@lru_cache(maxsize=1)
def _data():
    D = np.load(DATA, allow_pickle=True)
    b = D["box"]                      # data extent ~29.4 x 37.4 km -> centred 32 x 40 km box
    x0, y0 = (b[0] + b[1]) / 2 - BOX_W / 2, (b[2] + b[3]) / 2 - BOX_H / 2
    return {k: D[k] for k in D.files}, x0, y0


def origin():
    """(x0, y0) of the box in State Plane km (to place map labels)."""
    _, x0, y0 = _data()
    return x0, y0


@lru_cache(maxsize=None)
def grid(n: int):
    """-> ny, land (bool), crossing (bool), cell centres (km), cell size (km)."""
    D, X0, Y0 = _data()
    ny, ck = round(ASPECT * n), BOX_W / n
    xs = X0 + (np.arange(n) + 0.5) * ck
    ys = Y0 + (np.arange(ny) + 0.5) * BOX_H / ny
    C = np.array([(x, y) for y in ys for x in xs])
    land = np.zeros(len(C), bool)
    for ring in D["rings"]:
        land |= MPath(ring).contains_points(C)
    cross = np.zeros(len(C), bool)
    for a, b in D["bridges"]:
        for t in np.linspace(0, 1, 400):
            x, y = a + t * (b - a)
            j, i = int((x - X0) / ck), int((y - Y0) / (BOX_H / ny))
            if 0 <= i < ny and 0 <= j < n:
                cross[i * n + j] = True
    cross &= ~land
    lab, _ = ndimage.label((land | cross).reshape(ny, n))
    keep = lab.ravel() == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return ny, land & keep, cross & keep, C, ck


def _cell_of(x, y, n):
    _, X0, Y0 = _data()
    ny = round(ASPECT * n)
    j = np.floor((x - X0) / BOX_W * n).astype(int)
    i = np.floor((y - Y0) / BOX_H * ny).astype(int)
    ok = (j >= 0) & (j < n) & (i >= 0) & (i < ny)
    return np.where(ok, i * n + np.clip(j, 0, n - 1), -1)


def _snap(x, y, n, maxd=None):
    """Land cell containing (x, y), else the nearest land cell (or -1 beyond maxd km)."""
    _, land, _, C, _ = grid(n)
    cand = np.nonzero(land)[0]
    c = _cell_of(x, y, n)
    out = np.where((c >= 0) & land[np.maximum(c, 0)], c, -1)
    bad = np.nonzero(out < 0)[0]
    for k in range(0, len(bad), 5000):
        b = bad[k:k + 5000]
        d2 = (x[b, None] - C[cand, 0]) ** 2 + (y[b, None] - C[cand, 1]) ** 2
        a = d2.argmin(1); res = cand[a]
        if maxd is not None:
            res = np.where(d2[np.arange(len(b)), a] <= maxd ** 2, res, -1)
        out[b] = res
    return out


@lru_cache(maxsize=1)
def _demand():
    """Pickup density on the NB raster and M sampled real trips per origin block."""
    D, _, _ = _data()
    px, py, dx, dy, fare = (D[k].astype(float) for k in ("px", "py", "dx", "dy", "fare"))
    nyB, landB, _, _, ckB = grid(NB)
    cB = _snap(px, py, NB, maxd=0.3)
    cnt = np.bincount(cB[cB >= 0], minlength=NB * nyB).reshape(nyB, NB).astype(float)
    s = SIGMA_KM / ckB
    L2 = landB.reshape(nyB, NB).astype(float)
    dens = np.where(landB, (ndimage.gaussian_filter(cnt, s, mode="constant")
                            / np.maximum(ndimage.gaussian_filter(L2, s, mode="constant"), 1e-9)).ravel(), 0.0)
    _, landK, _, _, _ = grid(NBLK)
    blk = np.nonzero(landK)[0]
    bi = -np.ones(len(landK), int); bi[blk] = np.arange(len(blk))
    ob = _snap(px, py, NBLK, maxd=0.3)
    keep = ob >= 0
    o = bi[ob[keep]]
    rng = np.random.default_rng(0)
    trips = []
    for b in range(len(blk)):
        idx = np.nonzero(o == b)[0]
        k = rng.choice(idx, M, replace=True) if len(idx) else np.array([], int)
        trips.append((dx[keep][k], dy[keep][k], fare[keep][k]))
    return dens, bi, trips


def pickup_probability(n: int, pmax: float = 0.3, density_power: float = 1.0) -> np.ndarray:
    """Per-step pickup probability of every cell of the n-grid (0 off land). ``density_power`` > 1
    concentrates demand on the busiest blocks: p_km = pmax * min(1, density / q90) ** power."""
    dens, _, _ = _demand()
    ny, land, _, C, ck = grid(n)
    _, landB, _, CB, _ = grid(NB)
    pB = pmax * np.minimum(1, dens / np.quantile(dens[landB], 0.9)) ** density_power
    lb = np.nonzero(landB)[0]
    host = _cell_of(CB[lb, 0], CB[lb, 1], n); ok = host >= 0
    sm = np.bincount(host[ok], weights=pB[lb][ok], minlength=n * ny)
    ct = np.bincount(host[ok], minlength=n * ny)
    L = np.nonzero(land)[0]
    p = np.zeros(n * ny)
    p[L] = sm[L] / np.maximum(ct[L], 1)
    empty = L[ct[L] == 0]
    if len(empty):
        p[empty] = pB[_snap(C[empty, 0], C[empty, 1], NB)]
    return np.minimum(1.0, p * ck / (BOX_W / TRAIN_N))      # pmax refers to 1 km of driving


def _build(n, pmax=0.3, cost_km=0.6, slip=0.1, fare_scale=1.0, density_power=1.0):
    """Uncentred MDP; returns (env, reward, expected elapsed-step weight per row)."""
    ny, land, cross, _, ck = grid(n)
    p_cell = pickup_probability(n, pmax, density_power)
    _, bi, trips = _demand()
    block = -np.ones(n * ny, int)
    L = np.nonzero(land)[0]
    C = grid(n)[3]
    block[L] = bi[_snap(C[L, 0], C[L, 1], NBLK)]
    ok = land | cross
    nC, nA = n * ny, len(MOVES)
    sink = nC; nS = nC + 1
    drop = [_snap(dx, dy, n) if len(dx) else np.array([], int) for dx, dy, _ in trips]
    R, Cc, V = [], [], []
    rew, dur = np.zeros(nS * nA), np.ones(nS * nA)
    er, ez, ep = [], [], []
    for s in range(nC):
        if not ok[s]:
            for a in range(nA):
                R.append(s * nA + a); Cc.append(s); V.append(1.0)
            continue
        i, j = divmod(s, n)
        for a, (di, dj) in enumerate(MOVES):
            row = s * nA + a
            i2, j2 = i + di, j + dj
            s2 = i2 * n + j2 if (0 <= i2 < ny and 0 <= j2 < n and ok[i2 * n + j2]) else s
            rew[row] = -cost_km * ck * (0.5 if a == 4 else 1.0)
            for z, pz in ([(s2, 1.0)] if a == 4 else [(s2, 1 - slip), (s, slip)]):
                er.append(row); ez.append(z); ep.append(pz)
    for a in range(nA):
        R.append(sink * nA + a); Cc.append(sink); V.append(1.0)
    er, ez, ep = np.array(er), np.array(ez), np.array(ep)
    eb = block[ez]
    has = np.array([b >= 0 and len(trips[b][0]) > 0 for b in eb])
    pm = np.where(has, p_cell[ez], 0.0)
    Rs, Cs, Vs = [np.array(R), er], [np.array(Cc), ez], [np.array(V), ep * (1 - pm)]
    for b in np.unique(eb[has]):
        _, _, fare = trips[b]
        e = np.nonzero((eb == b) & has)[0]
        d = drop[b]
        zi, zj = np.divmod(ez[e], n); di_, dj_ = np.divmod(d, n)
        tau = np.maximum(1, np.abs(zi[:, None] - di_[None]) + np.abs(zj[:, None] - dj_[None]))
        w = (ep[e] * pm[e])[:, None] / len(d) * np.ones((1, len(d)))
        g = GAMMA ** (tau - 1)
        rows = np.repeat(er[e], len(d))
        Rs += [rows, rows]; Cs += [np.tile(d, len(e)), np.full(rows.size, sink)]
        Vs += [(w * g).ravel(), (w * (1 - g)).ravel()]
        np.add.at(rew, er[e], (w * fare_scale * fare[None]).sum(1))
        np.add.at(dur, er[e], (w * GAMMA * (1 - g) / (1 - GAMMA)).sum(1))
    irr = set(np.nonzero(~ok)[0].tolist()) | {sink}
    env = TabularMDP(nS, nA, np.concatenate(Rs), np.concatenate(Cs), np.concatenate(Vs), rew, irr, f"nyc{n}")
    return env, rew, dur


def _centred_reward(env, rew, dur, n):
    from src.evaluation import robust_optimal_q
    v = robust_optimal_q(env, GAMMA).view(env.nS, env.nA).max(1).values.numpy()
    c = (1 - GAMMA) * v[np.nonzero(grid(n)[1])[0]].mean()
    r = rew - c * dur
    r[(env.nS - 1) * env.nA:] = 0
    return r


@lru_cache(maxsize=1)
def reward_range() -> float:
    """Reward range ($) of the centred 32 x 40 training grid, the normaliser of every grid."""
    env, rew, dur = _build(TRAIN_N)
    r = _centred_reward(env, rew, dur, TRAIN_N)
    return float(r.max() - r.min())


def nyc_taxi(n: int, fare_scale: float = 1.0, density_power: float = 1.0) -> TabularMDP:
    """The n x 1.25 n NYC taxi MDP with centred rewards in units of the training-grid range.
    Test variants (paper Figs. 5-6): every fare multiplied by ``fare_scale``; pickup density raised to
    ``density_power`` (see ``pickup_probability``). The reward unit stays the default grid's range."""
    env, rew, dur = _build(n, fare_scale=fare_scale, density_power=density_power)
    env.r = torch.as_tensor((_centred_reward(env, rew, dur, n) / reward_range()).astype(np.float32))
    return env
