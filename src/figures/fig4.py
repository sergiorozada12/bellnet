"""Fig. 4: the NYC taxi MDP, page width; each map sits over the curve panel of its column.

Top: (a) pickup probability on the 1 km training grid, (b) on the 500 m grid, (c) optimal policy and
value on the 500 m grid. Bottom: the best-recipe models (K = 1, 5, 10, 15, trained on the 1 km grid)
run without retraining on the 1 km, 750 m and 500 m grids (median and IQR over the training seeds)
against policy iteration with the same K.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from src import plotting as P
from src.envs_nyc import BOX_W
from src.experiments.fig5 import experiment as GRIDS
from src.experiments.fig6 import experiment as MAPS
from src.figures import COL_GAP, FIGURES, LEFT, LEGEND_H, PANEL_H, TITLE_H, XLABEL_H, Sheet

EXPERIMENTS = ("fig6", "fig5")
CBAR_ROOM, CBAR_W = 0.5, 0.07          # inches the maps are narrower than the panels / colour-bar width
RIGHT_MAP = 0.35                        # right margin: the last colour bar's labels
MAP_GAP = 0.12                          # between the maps and the panel titles


def plot(out_dir: Path = FIGURES) -> None:
    data = GRIDS.load()
    P.ieee_style()
    W = P.PAGE_WIDTH
    cw = (W - LEFT - RIGHT_MAP - 2 * COL_GAP) / 3             # column width (= panel width)
    mw = cw - CBAR_ROOM                                       # map width; centred over its panel
    mh = mw * (MAPS.YLIM[1] - MAPS.YLIM[0]) / BOX_W          # map height (equal axis scales)
    x = [LEFT + i * (cw + COL_GAP) for i in range(3)]
    t_map = LEGEND_H + TITLE_H
    t_panel = t_map + mh + MAP_GAP + TITLE_H
    sheet = Sheet(W, t_panel + PANEL_H + XLABEL_H)
    xm = [xi + (cw - mw) / 2 for xi in x]                    # map centred on the column
    maps = [sheet.axes(xi, t_map, mw, mh) for xi in xm]
    caxs = [sheet.axes(xi + mw + 0.06, t_map, CBAR_W, mh) for xi in xm]
    out_dir.mkdir(parents=True, exist_ok=True)
    MAPS.draw(sheet.fig, maps, caxs, out_dir / "fig4_maps.csv")
    for i, (xi, n) in enumerate(zip(x, GRIDS.GRIDS)):
        ax = sheet.axes(xi, t_panel, cw, PANEL_H)
        GRIDS.panel(ax, data, n)
        P.title(ax, GRIDS.LABEL[n])
        if i == 0:
            ax.set_ylabel("Optimal actions (%)")
        else:
            ax.tick_params(labelleft=False)
    P.style_legend(sheet.fig, x=(LEFT + (W - LEFT - RIGHT_MAP) / 2) / W)   # centred over the panels
    P.save(sheet.fig, out_dir, "fig4")
    plt.close(sheet.fig)
    GRIDS.save_data(data, out_dir / "fig4_data.csv")
    print(f"-> {out_dir / 'fig4'}.pdf")
