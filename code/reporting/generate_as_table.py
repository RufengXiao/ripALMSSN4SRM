"""Generate the AS/Cold/Warm solution-path table from path_points.csv."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiment_protocol as protocol
from reporting.common import mean, number, read_csv, write_csv, write_text
from reporting.validate_outputs import AS_REAL_DATASETS, AS_SYNTHETIC_DATASETS, validate


DATASET_LABELS = {
    "Liver_GSE50579": "LiverC (76,36547)",
    "Breast_GSE45827": "BreastC (151,54675)",
    "Syn1": "Syn1 (200,25000)",
    "Syn2": "Syn2 (500,50000)",
}
DATASET_ORDER = ("Liver_GSE50579", "Breast_GSE45827", "Syn1", "Syn2")
RISK_ORDER = ("esrm", "extremile", "superquantile")
RISK_LABELS = {"esrm": "ESRM", "extremile": "Extremile", "superquantile": "Superquantile"}
LOSS_LABELS = {
    "binary_cross_entropy": "Logistic Loss",
    "hinge": "Hinge Loss",
    "smoothed_hinge": "Smoothed-Hinge Loss",
}


def summarize(root, datasets):
    rows = read_csv(Path(root) / "path_points.csv")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["loss"], row["weight_function"])].append(row)
    result = []
    for dataset in datasets:
        for loss in protocol.LOSSES:
            for risk in RISK_ORDER:
                group = groups[(dataset, loss, risk)]
                values = {method: mean(number(row[method + "_seconds"]) for row in group)
                          for method in ("AS", "Warm", "Cold")}
                result.append(dict(
                    dataset=dataset, loss=loss, weight_function=risk,
                    AS_mean_seconds=values["AS"], Warm_mean_seconds=values["Warm"],
                    Cold_mean_seconds=values["Cold"],
                    AS_speedup_vs_Cold=values["Cold"] / values["AS"],
                    path_rows=len(group),
                    path_points=protocol.AS_PATH_POINTS,
                ))
    return result


def build_table(summary):
    lookup = {(row["dataset"], row["loss"], row["weight_function"]): row for row in summary}
    lines = [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Adaptive sieving for solution paths. Each entry reports average seconds per parameter value as \texttt{AS}/\texttt{Warm}/\texttt{Cold}; the parenthesized factor attached to \texttt{AS} is its speedup relative to \texttt{Cold}.}",
        r"\label{tab:as-comparison}",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\renewcommand{\arraystretch}{0.86}\footnotesize",
        r"\begin{tabular}{@{}l@{\hspace{0.7em}}l@{\:/\:}l@{\:/\:}l@{\hspace{1.2em}}l@{\:/\:}l@{\:/\:}l@{\hspace{1.2em}}l@{\:/\:}l@{\:/\:}l@{}}",
        r"\toprule[1.5pt]",
        r"\textbf{Dataset} & \multicolumn{3}{l}{\textbf{ESRM}} & \multicolumn{3}{l}{\textbf{Extremile}} & \multicolumn{3}{l}{\textbf{Superquantile}} \\",
        r"\midrule[1.0pt]",
    ]
    for loss_index, loss in enumerate(("binary_cross_entropy", "hinge", "smoothed_hinge")):
        if loss_index:
            lines.append(r"\midrule[1.0pt]")
        lines += [r"\multicolumn{10}{c}{\textbf{" + LOSS_LABELS[loss] + r"}} \\", r"\midrule[0.5pt]"]
        for dataset in DATASET_ORDER:
            cells = []
            for risk in RISK_ORDER:
                row = lookup[(dataset, loss, risk)]
                cells.append(f"{row['AS_mean_seconds']:.2f}({row['AS_speedup_vs_Cold']:.0f}x)")
                cells.append(f"{row['Warm_mean_seconds']:.2f}")
                cells.append(f"{row['Cold_mean_seconds']:.2f}")
            lines.append(DATASET_LABELS[dataset] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule[1.5pt]", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-input", type=Path, required=True,
                        help="complete AS synthetic output (Syn1/Syn2)")
    parser.add_argument("--real-input", type=Path, required=True,
                        help="complete AS real output (LiverC/BreastC)")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        validate("as-synthetic", args.synthetic_input)
        validate("as-real", args.real_input)
        summary = (summarize(args.real_input, ("Liver_GSE50579", "Breast_GSE45827"))
                   + summarize(args.synthetic_input, ("Syn1", "Syn2")))
        write_csv(args.summary, summary)
        write_text(args.output, build_table(summary))
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"AS_TABLE_FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"AS_SUMMARY_WRITTEN: {args.summary}")
    print(f"AS_TABLE_WRITTEN: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
