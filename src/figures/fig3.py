"""Fig. 3: unrolls run at test time on the grid-world 4x12 training grid (top) and the 8x24 grid
(bottom), single column. BellNet K = 1, 5, 10, 15 trained with U = 10 (median and IQR over 100
training seeds) against policy iteration with the same K.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from src import plotting as P
from src.envs import ENVS
from src.experiments.fig2 import experiment as E
from src.figures import FIGURES, column_panels

EXPERIMENTS = ("fig2",)


def plot(out_dir: Path = FIGURES) -> None:
    data = E.load()
    P.ieee_style()
    sheet, axs = column_panels(len(E.GRIDS))
    for ax, name in zip(axs, E.GRIDS):
        E.panel(ax, data, name)
        P.title(ax, ENVS[name].title)
        ax.set_ylabel("Optimal actions (%)")
    out_dir.mkdir(parents=True, exist_ok=True)
    P.save(sheet.fig, out_dir, "fig3")
    plt.close(sheet.fig)
    E.save_data(data, out_dir / "fig3_data.csv")
    print(f"-> {out_dir / 'fig3'}.pdf")
