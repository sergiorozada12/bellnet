"""Fig. 5: the NYC taxi best-recipe models (trained on the 1 km training MDP) run without retraining
on the two test MDPs (fares x 3, top; pickup density squared, bottom), single column: % optimal
actions vs the number of unrolls (median and IQR over the training seeds) against policy iteration
with the same K.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from src import plotting as P
from src.experiments.fig4 import experiment as E
from src.figures import FIGURES, column_panels, write_csv

EXPERIMENTS = ("fig4",)
TESTS = list(E.TESTS)


def plot(out_dir: Path = FIGURES) -> None:
    net, pi = E.load()
    P.ieee_style()
    sheet, axs = column_panels(len(TESTS))
    rows, xmin = [], E.axis_start(net, pi, TESTS)        # same x axis in both panels
    for ax, t in zip(axs, TESTS):
        rows += E.panel(ax, net, pi, t, xmin)
        P.title(ax, E.TESTS[t]["label"])
        ax.set_ylabel("Optimal actions (%)")
    out_dir.mkdir(parents=True, exist_ok=True)
    P.save(sheet.fig, out_dir, "fig5")
    plt.close(sheet.fig)
    write_csv(out_dir / "fig5_data.csv", E.DATA_HEADER, rows)
    print(f"-> {out_dir / 'fig5'}.pdf")
