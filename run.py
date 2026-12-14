#!/usr/bin/env python
"""Entry point: reproduce the figures of the paper.

    python run.py fig1                # plot Fig. 1 from the shipped results
    python run.py fig1 --run          # recompute its experiments first (grid K/U sweep ~7 h on 7 cores)
    python run.py all  [--run]        # every figure

Figures (src.figures) and the experiments (src.experiments) that compute their data:

    fig1  grid world, training MDP: policy map, vs K and vs U    experiments fig1 (sweep), fig3 (map model)
    fig2  grid world, four test MDPs: policy maps, vs U          experiments fig1, fig3
    fig3  grid world, unrolls at test time, 4x12 and 8x24         experiment fig2 (~25 min)
    fig4  NYC taxi: maps, and the models on three grid sizes      experiments fig6 (~1 min), fig5
    fig5  NYC taxi: the models on the two test MDPs               experiment fig4
    fig6  NYC taxi: ablation tables                               experiment fig7 (~1.5 days on 7 cores;
                                                                  it trains the models of figs 4 and 5)

Figures are written to ``figures/``; processed results live in ``results/``
and raw training outputs in ``runs/``.
"""

from __future__ import annotations

import os

# One BLAS thread per process; must be set before torch is imported.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure", choices=[f"fig{i}" for i in range(1, 7)] + ["all"])
    parser.add_argument("--run", action="store_true",
                        help="recompute the experiments of the figure before plotting")
    parser.add_argument("--workers", type=int, default=None,
                        help="parallel training processes (default: CPUs - 1)")
    args = parser.parse_args()

    import importlib
    figures = [f"fig{i}" for i in range(1, 7)] if args.figure == "all" else [args.figure]
    mods = {f: importlib.import_module(f"src.figures.{f}") for f in figures}
    if args.run:
        # fig7 trains the models that fig4 and fig5 evaluate: run it before them
        order = ["fig1", "fig2", "fig3", "fig6", "fig7", "fig4", "fig5"]
        needed = {e for m in mods.values() for e in m.EXPERIMENTS}
        for e in [e for e in order if e in needed]:
            importlib.import_module(f"src.experiments.{e}.experiment").run(workers=args.workers)
    for m in mods.values():
        m.plot()


if __name__ == "__main__":
    main()
