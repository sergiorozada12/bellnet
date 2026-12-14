"""The paper's figures, drawn from the stored results of ``src.experiments``.

Each module ``figN`` exposes ``EXPERIMENTS`` (the experiment packages whose ``run`` computes its data)
and ``plot(out_dir)``, which writes ``figN.pdf``, ``figN.png`` and the plotted values as CSV.

    Fig. 1  grid world, training MDP: policy map, % optimal actions vs K and vs U   (experiments fig1, fig3)
    Fig. 2  grid world, the four test MDPs: policy maps and vs U                     (experiments fig1, fig3)
    Fig. 3  grid world, unrolls at test time on the 4x12 and 8x24 grids              (experiment fig2)
    Fig. 4  NYC taxi: maps, and the models on the 1 km / 750 m / 500 m grids         (experiments fig6, fig5)
    Fig. 5  NYC taxi: the models on the two test MDPs                                (experiment fig4)
    Fig. 6  NYC taxi: ablation tables                                                (experiment fig7)

Figures are laid out in inches so that panels have the same size across figures: every curve panel
of a single-column figure (Figs. 1, 3, 5) is COLUMN_PANEL_W x PANEL_H.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

from src import plotting as P
from src.experiments import FIGURES

__all__ = ["FIGURES", "write_csv", "Sheet", "column_panels"]

LEFT, RIGHT = 0.5, 0.1               # inches: room for the y tick labels and label / right margin
LEGEND_H = 0.3                       # top band of the line-style legend
TITLE_H = 0.22                       # panel title band
PANEL_H = 1.45                       # height of a curve panel
XLABEL_H = 0.42                      # x tick labels and label under a panel
COL_GAP = 0.2                        # between the columns of a page-width figure
COLUMN_PANEL_W = P.COLUMN_WIDTH - LEFT - RIGHT


def write_csv(path: Path, header, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


class Sheet:
    """A figure of fixed size whose axes are placed in inches, measured from the top-left corner."""

    def __init__(self, width: float, height: float):
        self.W, self.H = width, height
        self.fig = plt.figure(figsize=(width, height))

    def rect(self, x: float, top: float, w: float, h: float) -> list:
        return [x / self.W, (self.H - top - h) / self.H, w / self.W, h / self.H]

    def axes(self, x: float, top: float, w: float, h: float):
        return self.fig.add_axes(self.rect(x, top, w, h))

    def legend(self) -> None:
        """Line-style legend centred over the panels."""
        P.style_legend(self.fig, x=(LEFT + (self.W - LEFT - RIGHT) / 2) / self.W, y=1.0)


def column_panels(n: int, titled: bool = True):
    """Single-column figure with the line-style legend on top and ``n`` stacked curve panels."""
    band = (TITLE_H if titled else 0) + PANEL_H + XLABEL_H
    sheet = Sheet(P.COLUMN_WIDTH, LEGEND_H + n * band)
    axs = [sheet.axes(LEFT, LEGEND_H + i * band + (TITLE_H if titled else 0), COLUMN_PANEL_W, PANEL_H)
           for i in range(n)]
    sheet.legend()
    return sheet, axs
