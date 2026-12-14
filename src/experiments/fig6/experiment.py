"""NYC taxi maps: data and panels (see the package docstring)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src import plotting as P
from src.envs_nyc import BOX_H, BOX_W, GAMMA, MOVES, TRAIN_N, grid, nyc_taxi, origin, pickup_probability
from src.evaluation import robust_optimal_q
from src.experiments import RESULTS

TEST_N = 64
MAPS_NPZ = RESULTS / "fig6_maps.npz"
WATER, CROSSING, ARROW = "#e9eef3", "#5a5a5a", "#b8410c"
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]
YLIM = (2.5, 37.5)                                   # km, crop of the 32 x 40 km box
BORO = {"Manhattan": (297.2, 67.5, 62), "Brooklyn": (302.5, 52.5, 0), "Queens": (314.5, 63.5, 0)}  # State Plane km
SITES = {"LGA": (310.64, 67.67), "JFK": (318.77, 52.73)}
ARROW_EVERY = 2                                      # cells between policy arrows (1 km at 500 m)


def run(workers: Optional[int] = None) -> None:
    """Pickup probability on both grids and the optimal policy / value on the test grid."""
    out = {}
    for n in (TRAIN_N, TEST_N):
        ny, land, cross, _, _ = grid(n)
        out.update({f"p{n}": pickup_probability(n), f"land{n}": land, f"crossing{n}": cross, f"ny{n}": ny})
    env = nyc_taxi(TEST_N)
    Q = robust_optimal_q(env, GAMMA).view(env.nS, env.nA).numpy()[:-1]       # drop the sink
    out.update(v=Q.max(1), a=Q.argmax(1))
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MAPS_NPZ, **out)
    print(f"-> {MAPS_NPZ}")


def _base(ax, n, d):
    ny = int(d[f"ny{n}"])
    ext = (0, BOX_W, 0, BOX_H)
    ax.imshow(np.ones((ny, n)), cmap=ListedColormap([WATER]), origin="lower", extent=ext, zorder=0)
    cr = np.where(d[f"crossing{n}"], 1.0, np.nan).reshape(ny, n)
    ax.imshow(cr, cmap=ListedColormap([CROSSING]), origin="lower", extent=ext, zorder=3, interpolation="nearest")
    ax.set_xlim(0, BOX_W); ax.set_ylim(*YLIM)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5); s.set_color("0.4")


def _field(ax, n, d, vals, cmap, vmin, vmax):
    ny = int(d[f"ny{n}"])
    M = np.where(d[f"land{n}"], vals, np.nan).reshape(ny, n)
    return ax.imshow(M, cmap=cmap, origin="lower", extent=(0, BOX_W, 0, BOX_H), vmin=vmin, vmax=vmax, zorder=2,
                     interpolation="nearest")


def _labels(ax):
    x0, y0 = origin()
    for name, (x, y, rot) in BORO.items():
        ax.text(x - x0, y - y0, name, fontsize=6.5, style="italic", color="0.15", ha="center", va="center",
                rotation=rot, zorder=6, path_effects=HALO)
    for name, (x, y) in SITES.items():
        ax.plot(x - x0, y - y0, marker="^", ms=3, mfc="white", mec="0.15", mew=0.6, zorder=6)
        ax.text(x - x0 + 0.9, y - y0 - 0.1, name, fontsize=6, color="0.15", va="center", zorder=6,
                path_effects=HALO)


def _scalebar(ax, km=5):
    x, y = 1.2, YLIM[0] + 1.2
    ax.plot([x, x + km], [y, y], color="0.1", lw=1.2, solid_capstyle="butt", zorder=7)
    ax.text(x + km / 2, y + 0.5, f"{km} km", fontsize=6, ha="center", va="bottom", zorder=7)


def _colorbar(fig, im, cax, label):
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(label, fontsize=6.5, labelpad=2); cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)


def draw(fig, axs, caxs, data_csv: Path) -> None:
    """The three maps on ``axs`` (pickup probability on the 1 km and 500 m grids, optimal policy on the
    500 m grid) with one vertical colour bar each on ``caxs``; writes the plotted values to ``data_csv``."""
    d = dict(np.load(MAPS_NPZ))
    per_km = {n: d[f"p{n}"] / (BOX_W / n) for n in (TRAIN_N, TEST_N)}     # per-step -> per km driven
    vmax = float(np.quantile(per_km[TEST_N][d[f"land{TEST_N}"]], 0.99))
    titles = {TRAIN_N: "Pickup probability, 1 km", TEST_N: "Pickup probability, 500 m"}
    for ax, cax, n in zip(axs[:2], caxs[:2], (TRAIN_N, TEST_N)):
        _base(ax, n, d)
        im = _field(ax, n, d, per_km[n], "Blues", 0, vmax)
        _labels(ax)
        P.title(ax, titles[n])
        _colorbar(fig, im, cax, "Pickup probability per km")
    _scalebar(axs[0])

    ax, n = axs[2], TEST_N
    ny = int(d[f"ny{n}"])
    _base(ax, n, d)
    lv = d["v"][d[f"land{n}"]]
    grey = ListedColormap(plt.get_cmap("Greys")(np.linspace(0.04, 0.6, 256)))
    im2 = _field(ax, n, d, d["v"], grey, np.quantile(lv, 0.02), np.quantile(lv, 0.98))
    st = ARROW_EVERY
    ii, jj = np.mgrid[st // 2:ny:st, st // 2:n:st]
    ii, jj = ii.ravel(), jj.ravel()
    s = ii * n + jj
    keep = d[f"land{n}"][s]
    ii, jj, s = ii[keep], jj[keep], s[keep]
    a = d["a"][s]; mv = a < 4
    dx = np.array([MOVES[k][1] for k in a], float); dy = np.array([MOVES[k][0] for k in a], float)
    X, Y = (jj + 0.5) * BOX_W / n, (ii + 0.5) * BOX_W / n
    ax.quiver(X[mv], Y[mv], dx[mv], dy[mv], color=ARROW, scale=48, width=0.0040, headwidth=3.5, headlength=3.5,
              headaxislength=3.2, pivot="mid", zorder=5)
    ax.scatter(X[~mv], Y[~mv], s=0.9, color=ARROW, zorder=5, lw=0)
    _labels(ax)
    P.title(ax, "Optimal policy, 500 m")
    _colorbar(fig, im2, caxs[2], "Optimal value")
    _save_data(d, per_km, data_csv)


def _save_data(d, per_km, path) -> None:
    """Per grid and cell (row 0 = south): land / crossing flags, pickup probability per km driven and,
    on the test grid, the optimal value and action plotted in panel (c)."""
    names = ("up", "right", "down", "left", "stay")         # MOVES order; "up" = north on the map
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["grid", "row", "col", "x_km", "y_km", "land", "crossing", "pickup_per_km", "opt_value",
                    "opt_action"])
        for n in (TRAIN_N, TEST_N):
            ny, cell = int(d[f"ny{n}"]), BOX_W / n
            for s in range(ny * n):
                i, j = divmod(s, n)
                land, cross = bool(d[f"land{n}"][s]), bool(d[f"crossing{n}"][s])
                test = n == TEST_N and land
                w.writerow([n, i, j, round((j + 0.5) * cell, 4), round((i + 0.5) * cell, 4), int(land), int(cross),
                            float(per_km[n][s]) if land else "", float(d["v"][s]) if test else "",
                            names[d["a"][s]] if test else ""])
