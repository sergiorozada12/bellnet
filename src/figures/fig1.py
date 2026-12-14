"""Fig. 1: the grid-world training MDP (original 4x12 cliff walk), single column.

Top: policy map of the K = 10, U = 10 model on it. Middle: % optimal actions vs the filter order K for
three fixed U; bottom: vs the number of unrolls U for three fixed K (median and IQR over 100 training
seeds; dashed: policy iteration with the same K and U).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from src import plotting as P
from src.envs import ENVS, TRAIN_ENV
from src.experiments.fig1 import experiment as SWEEP
from src.experiments.fig3 import experiment as MAPS
from src.figures import (COLUMN_PANEL_W, FIGURES, LEFT, LEGEND_H, PANEL_H, TITLE_H, XLABEL_H, Sheet,
                         write_csv)

EXPERIMENTS = ("fig1", "fig3")
CBAR_ROOM, CBAR_W = 0.42, 0.07       # inches right of the map for the colour bar and its labels
MAP_GAP = 0.25                       # between the map and the first panel


def plot(out_dir: Path = FIGURES) -> None:
    res = SWEEP.load()
    model, q_star = MAPS.load()
    P.ieee_style()
    mw = COLUMN_PANEL_W - CBAR_ROOM
    mh = mw / 3                                            # the 4 x 12 map, square cells
    top = LEGEND_H + TITLE_H + mh + MAP_GAP
    sheet = Sheet(P.COLUMN_WIDTH, top + 2 * (PANEL_H + XLABEL_H))
    ax_map = sheet.axes(LEFT, LEGEND_H + TITLE_H, mw, mh)
    rows = MAPS.policy_panel(ax_map, TRAIN_ENV, model, q_star)
    P.title(ax_map, ENVS[TRAIN_ENV].title)
    MAPS.value_colorbar(sheet.fig, sheet.axes(LEFT + mw + 0.08, LEGEND_H + TITLE_H, CBAR_W, mh), fontsize=6)
    for i, x_name in enumerate(("K", "U")):
        ax = sheet.axes(LEFT, top + i * (PANEL_H + XLABEL_H), COLUMN_PANEL_W, PANEL_H)
        SWEEP.panel(ax, res, TRAIN_ENV, x_name)
        ax.set_ylabel("Optimal actions (%)")
    sheet.legend()
    out_dir.mkdir(parents=True, exist_ok=True)
    P.save(sheet.fig, out_dir, "fig1")
    plt.close(sheet.fig)
    res[res.env == TRAIN_ENV].to_csv(out_dir / "fig1_data.csv", index=False)
    write_csv(out_dir / "fig1_map.csv", MAPS.MAP_HEADER, rows)
    print(f"-> {out_dir / 'fig1'}.pdf")
