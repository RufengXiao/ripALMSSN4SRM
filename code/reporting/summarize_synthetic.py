"""Build the Figure 1 data contract and optional PDF from formal Test1 rows."""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiment_protocol as protocol
from reporting.common import mean, number, read_csv, write_csv
from reporting.validate_outputs import validate


WEIGHT_ORDER = tuple(name for name, _ in protocol.RISKS)
LOSS_TITLES = {
    "binary_cross_entropy": "Logistic",
    "smoothed_hinge": "Smoothed Hinge",
    "hinge": "Hinge",
}
WEIGHT_LABELS = {"superquantile": "SQ", "esrm": "ESRM", "extremile": "EXT"}
WEIGHT_COLORS = {"superquantile": "tab:blue", "esrm": "tab:orange", "extremile": "tab:green"}


def build_summary(root):
    rows = read_csv(Path(root) / "results.csv")
    groups = defaultdict(list)
    for row in rows:
        groups[(int(row["case"]), row["loss"], row["weight_function"])].append(row)
    summary = []
    for case in protocol.SYNTHETIC_CASES:
        for loss in protocol.LOSSES:
            for risk in WEIGHT_ORDER:
                group = groups[(case, loss, risk)]
                by_seed = {int(row["seed"]): {} for row in group}
                for row in group:
                    by_seed.setdefault(int(row["seed"]), {})[row["method"]] = row
                alm_rows = [pair.get("ALM") for pair in by_seed.values() if pair.get("ALM", {}).get("status") == "finished"]
                admm_rows = [pair.get("ADMM") for pair in by_seed.values() if pair.get("ADMM", {}).get("status") == "finished"]
                alm_times = [number(row["elapsed_seconds"]) for row in alm_rows]
                # The manuscript omits an ADMM time point whenever any of the
                # five paired runs hits the time limit.
                admm_complete = len(admm_rows) == len(protocol.SYNTHETIC_SEEDS)
                admm_times = [number(row["elapsed_seconds"]) for row in admm_rows] if admm_complete else []
                pairs = []
                for pair in by_seed.values():
                    alm, admm = pair.get("ALM"), pair.get("ADMM")
                    if not alm or not admm or alm.get("status") != "finished" or admm.get("status") != "finished":
                        continue
                    f_alm, f_admm = number(alm["final_objective"]), number(admm["final_objective"])
                    pairs.append((f_admm - f_alm) / (1.0 + abs(f_admm)))
                summary.append(dict(
                    case=case, n=250 * case, d=5000 * case, loss=loss, weight_function=risk,
                    alm_time_mean=mean(alm_times),
                    admm_time_mean=mean(admm_times),
                    relative_objective_difference_mean=mean(pairs),
                    alm_completed=len(alm_rows), admm_completed=len(admm_rows),
                    paired_completed=len(pairs), expected_seeds=len(protocol.SYNTHETIC_SEEDS),
                    admm_time_omitted=not admm_complete,
                    admm_timeout_count=sum(row.get("status") == "timeout"
                                           for row in (pair.get("ADMM", {}) for pair in by_seed.values())),
                ))
    return summary


def make_figure(summary, output):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    lookup = {(row["case"], row["loss"], row["weight_function"]): row for row in summary}
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 7.0), sharex="col", sharey="col")
    x = np.arange(1, len(protocol.SYNTHETIC_CASES) + 1)
    for row_index, loss in enumerate(protocol.LOSSES):
        time_ax, gap_ax = axes[row_index, 0], axes[row_index, 1]
        for risk in WEIGHT_ORDER:
            points = [lookup[(case, loss, risk)] for case in protocol.SYNTHETIC_CASES]
            color = WEIGHT_COLORS[risk]
            alm = np.asarray([row["alm_time_mean"] if row["alm_time_mean"] is not None else np.nan
                              for row in points], dtype=float)
            admm = np.asarray([row["admm_time_mean"] if row["admm_time_mean"] is not None else np.nan
                               for row in points], dtype=float)
            gap = np.asarray([row["relative_objective_difference_mean"]
                              if row["relative_objective_difference_mean"] is not None else np.nan
                              for row in points], dtype=float)
            time_ax.plot(x, alm, color=color, linestyle="-", marker="o", linewidth=1.5, markersize=3.5)
            time_ax.plot(x, admm, color=color, linestyle="--", marker="s", linewidth=1.5, markersize=3.5)
            gap_ax.plot(x, gap, color=color, linestyle=":", marker="^", linewidth=1.4, markersize=3.5)
        time_ax.set_ylabel(LOSS_TITLES[loss] + "\nTime (s)")
        for ax in (time_ax, gap_ax):
            ax.set_xticks(x)
            ax.set_xticklabels([f"{5 * case}k" for case in protocol.SYNTHETIC_CASES], rotation=35, ha="right")
            ax.grid(True, axis="y", linestyle="--", linewidth=.6, alpha=.6)
            ax.set_xlim(.8, len(x) + .2)
        time_ax.set_yscale("log")
        if row_index == 0:
            time_ax.set_title("Average computation time", fontsize=11, pad=6)
        gap_ax.set_yscale("symlog", linthresh=1e-8)
        gap_ax.set_xlabel(r"Feature dimension $d$")
        gap_ax.set_ylabel("Rel. Diff.")
        if row_index == 0:
            gap_ax.set_title("Average signed relative objective difference", fontsize=11, pad=6)
    weight_handles = [Line2D([0], [0], color=WEIGHT_COLORS[r], linewidth=2, label=WEIGHT_LABELS[r]) for r in WEIGHT_ORDER]
    curve_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", label="ripALM-SSN"),
        Line2D([0], [0], color="black", linestyle="--", marker="s", label="ADMM"),
        Line2D([0], [0], color="black", linestyle=":", marker="^", label="Rel. Diff."),
    ]
    fig.legend(handles=weight_handles, title="Risk", ncol=3, frameon=False,
               loc="upper left", bbox_to_anchor=(.04, 1.01))
    fig.legend(handles=curve_handles, title="Series", ncol=3, frameon=False,
               loc="upper right", bbox_to_anchor=(.96, 1.01))
    fig.tight_layout(rect=(.02, .0, .98, .92), w_pad=.8, h_pad=.6)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    try:
        validate("synthetic", args.input)
        summary = build_summary(args.input)
        write_csv(args.summary, summary)
        if args.figure:
            make_figure(summary, args.figure)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"SYNTHETIC_REPORT_FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"SYNTHETIC_SUMMARY_WRITTEN: {args.summary}")
    if args.figure:
        print(f"SYNTHETIC_FIGURE_WRITTEN: {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
