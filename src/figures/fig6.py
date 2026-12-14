"""Fig. 6: ablation of BellNet's training recipe on the NYC taxi MDP, one table per test MDP (see
``src.experiments.fig7``). Also written as a LaTeX table for the paper (fig6_table.tex; needs booktabs).
"""

from __future__ import annotations

from pathlib import Path

from src.experiments.fig7 import experiment as E
from src.figures import FIGURES

EXPERIMENTS = ("fig7",)


def _tex_cell(cell: str, rank: int) -> str:
    """'33 ± 0' -> '33\\,{\\scriptsize$\\pm$0}' (the IQR small); median bold if ``rank`` is 0 (best of its
    column), underlined if 1 (second best)."""
    med, _, iqr = cell.partition(" ± ")
    med = {0: rf"\textbf{{{med}}}", 1: rf"\underline{{{med}}}"}.get(rank, med)
    return med + (rf"\,{{\scriptsize$\pm${iqr}}}" if iqr else "")


def latex(curves=None) -> str:
    """The three tables of Fig. 6 as one booktabs ``table*`` (columns K per MDP, rows grouped as in the figure).
    Per column (median unrolls, ties included): bold the fewest, underline the second fewest."""
    curves = curves or E.load_curves()
    tables = {t: E.table(t, curves) for t in E.TESTS}
    nK, nT = len(E.KS), len(E.TESTS)
    val = lambda cell: float(cell.split(" ")[0])
    ranks = {t: [sorted({val(r[1][c]) for r in rows})[:2] for c in range(nK)] for t, rows in tables.items()}
    rank = lambda t, k, c: ranks[t][k].index(val(c)) if val(c) in ranks[t][k] else None
    rules = set(sum(([sum(len(b) for b in E.BLOCKS[:i + 1])] for i in range(len(E.BLOCKS) - 1)), []))
    lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
             rf"\caption{{Unrolls $U'$ after which BellNet keeps at least {E.LEVEL:g}\,\% of optimal actions on the NYC "
             rf"taxi MDP (median and IQR over {len(E.SEEDS)} training seeds).}}",
             r"\label{tab:ablation}",
             r"\begin{tabular}{@{}p{3.0cm}" + ("@{\hspace{6pt}}" + "c" * nK) * nT + "@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{{nK}}}{{c}}{{{E.TESTS[t]['label']}}}" for t in E.TESTS) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + i * nK}-{1 + (i + 1) * nK}}}" for i in range(nT)),
             "Variant & " + " & ".join(f"$K={K}$" for _ in E.TESTS for K in E.KS) + r" \\", r"\midrule"]
    n = len(next(iter(tables.values())))
    for i in range(n):
        if i in rules:
            lines.append(r"\midrule")
        label = tables[next(iter(E.TESTS))][i][0]
        cells = [_tex_cell(c, rank(t, k, c)) for t, rows in tables.items() for k, c in enumerate(rows[i][1])]
        lines.append(r"\raggedright " + label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def plot(out_dir: Path = FIGURES) -> None:
    E.plot(out_dir, name="fig6")
    (out_dir / "fig6_table.tex").write_text(latex())
    print(f"-> {out_dir / 'fig6_table.tex'}")
