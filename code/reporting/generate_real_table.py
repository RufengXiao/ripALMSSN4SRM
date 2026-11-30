"""Generate the manuscript Real-data LaTeX table from Test2 rows."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiment_protocol as protocol
from reporting.common import number, read_csv, write_text
from reporting.validate_outputs import REAL_DATASETS, validate


DATASET_LABELS = {
    "dexter": ("Dexter", "300,20000"),
    "Liver_GSE50579": ("LiverC", "76,36547"),
    "Breast_GSE45827": ("BreastC", "151,54675"),
}
RISK_ORDER = ("esrm", "extremile", "superquantile")
RISK_LABELS = {"esrm": "ESRM", "extremile": "Extremile", "superquantile": "Superquantile"}
LOSS_LABELS = {
    "binary_cross_entropy": "Logistic Loss",
    "smoothed_hinge": "Smoothed-Hinge Loss",
    "hinge": "Hinge Loss",
}


def _fmt_pair(alm, admm, alm_digits=2, admm_digits=1):
    return f"{alm:.{alm_digits}f}/{admm:.{admm_digits}f}"


def _fmt_sci(value):
    return f"{value:.1e}"


def build_table(root):
    rows = read_csv(Path(root) / "results.csv")
    pairs = defaultdict(dict)
    for row in rows:
        key = (row["dataset"], row["loss"], row["weight_function"], float(row["factor"]))
        pairs[key][row["method"]] = row

    def pair(dataset, loss, risk, factor):
        group = pairs[(dataset, loss, risk, float(factor))]
        if set(group) != {"ALM", "ADMM"}:
            raise RuntimeError(f"incomplete pair for {dataset}/{loss}/{risk}/{factor}")
        return group["ALM"], group["ADMM"]

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Comparison results on real-world datasets. Entries $a/b$ denote ripALM--SSN/ADMM for Time, Iter, and KKT. KKT is $10^6\max\{\eta_p,\eta_d\}$; Diff is the signed relative objective difference and NNZ is the ripALM--SSN support size.}",
        r"\label{tab:real-data-comparison}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|ccc|ccc|ccc}",
        r"\toprule[1.5pt]",
        r"\textbf{Data} & \multicolumn{3}{c}{\shortstack{\textbf{Dexter} (300,20000)}} & \multicolumn{3}{c}{\shortstack{\textbf{LiverC} (76,36547)}} & \multicolumn{3}{c}{\shortstack{\textbf{BreastC} (151,54675)}} \\",
        r"\midrule[1.2pt]",
    ]
    for loss_index, loss in enumerate(protocol.LOSSES):
        if loss_index:
            lines.append(r"\midrule[1.2pt]")
        factors = protocol.REAL_FACTORS[loss]
        factor_text = " & ".join(f"{factor:.2f}" if factor >= .1 else f"{factor:.2f}" for factor in factors)
        lines += [
            r"$\tfrac{\lambda}{\lambda_{\rm scale}}$ & " + " & ".join([factor_text] * 3) + r" \\",
            r"\midrule[1.2pt]",
        ]
        for risk in RISK_ORDER:
            lines += [
                r"\multicolumn{1}{l}{} & \multicolumn{9}{l}{\textbf{" + LOSS_LABELS[loss] + r":} \textbf{" + RISK_LABELS[risk] + r"}} \\",
                r"\midrule[0.5pt]",
            ]
            for metric in ("Time", "Iter", "Diff", "KKT", "NNZ"):
                values = []
                for dataset in DATASET_LABELS:
                    for factor in factors:
                        alm, admm = pair(dataset, loss, risk, factor)
                        if metric == "Time":
                            values.append(_fmt_pair(number(alm["elapsed_seconds"]), number(admm["elapsed_seconds"])))
                        elif metric == "Iter":
                            values.append(f"{int(number(alm['outer_iterations']))}({int(number(alm['total_inner_iterations']))})/{int(number(admm['iterations']))}")
                        elif metric == "Diff":
                            f_alm, f_admm = number(alm["final_objective"]), number(admm["final_objective"])
                            values.append(f"{(f_admm - f_alm) / (1 + abs(f_admm)):.1e}")
                        elif metric == "KKT":
                            values.append(_fmt_pair(1e6 * number(alm["final_kkt"]), 1e6 * number(admm["final_kkt"]), 1, 1))
                        else:
                            values.append(str(int(number(alm["nnz"]))))
                lines.append("~ " + metric + " & " + " & ".join(values) + r" \\")
            lines.append(r"\midrule[0.75pt]")
    lines[-1] = r"\bottomrule[1.5pt]"
    lines += [r"\end{tabular}", r"}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        validate("real", args.input)
        write_text(args.output, build_table(args.input))
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"REAL_TABLE_FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"REAL_TABLE_WRITTEN: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
