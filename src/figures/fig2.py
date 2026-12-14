"""Fig. 2: the four grid-world test MDPs, page width.

One column per test MDP (mirrored, vertical, large, wind), on which the models trained on the original
grid are run without retraining. Top: policy map of the K = 10, U = 10 model; bottom: % optimal actions
vs the number of unrolls U for three fixed K (median and IQR over 100 training seeds; dashed: policy
iteration with the same K and U).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from src import plotting as P
from src.envs import ENVS, TRAIN_ENV
from src.experiments.fig1 import experiment as SWEEP
from src.experiments.fig3 import experiment as MAPS
from src.figures import (COL_GAP, FIGURES, LEFT, LEGEND_H, TITLE_H, XLABEL_H, Sheet,
                         write_csv)

EXPERIMENTS = ("fig1", "fig3")
TESTS = [e for e in SWEEP.FIXED if e != TRAIN_ENV]          # mirrored, vertical, large, wind
RIGHT = 0.45                         # inches right of the last column: the maps' colour bar
CBAR_W = 0.07
MAP_GAP = 0.12                       # between the maps and the panels
PANEL_H = 1.1                        # panels as wide as the maps: lower than in the column figures


def plot(out_dir: Path = FIGURES) -> None:
    res = SWEEP.load()
    model, q_star = MAPS.load()
    P.ieee_style()
    W = P.PAGE_WIDTH
    n = len(TESTS)
    cw = (W - LEFT - RIGHT - (n - 1) * COL_GAP) / n           # column width (map = panel width)
    mh = cw / 3                                               # every map is 3 cells wide per cell high
    t_map = LEGEND_H + TITLE_H
    t_panel = t_map + mh + MAP_GAP
    sheet = Sheet(W, t_panel + PANEL_H + XLABEL_H)
    rows = []
    for j, env in enumerate(TESTS):
        x = LEFT + j * (cw + COL_GAP)
        ax_map = sheet.axes(x, t_map, cw, mh)
        rows += MAPS.policy_panel(ax_map, env, model, q_star)
        P.title(ax_map, ENVS[env].title)
        ax = sheet.axes(x, t_panel, cw, PANEL_H)
        SWEEP.panel(ax, res, env, "U")
        if j == 0:
            ax.set_ylabel("Optimal actions (%)")
        else:
            ax.tick_params(labelleft=False)
    MAPS.value_colorbar(sheet.fig, sheet.axes(x + cw + 0.06, t_map, CBAR_W, mh), fontsize=6)
    P.style_legend(sheet.fig, x=(LEFT + (W - LEFT - RIGHT) / 2) / W)
    out_dir.mkdir(parents=True, exist_ok=True)
    P.save(sheet.fig, out_dir, "fig2")
    plt.close(sheet.fig)
    res[(res.env != TRAIN_ENV) & (res.x == "U")].to_csv(out_dir / "fig2_data.csv", index=False)
    write_csv(out_dir / "fig2_maps.csv", MAPS.MAP_HEADER, rows)
    print(f"-> {out_dir / 'fig2'}.pdf")
