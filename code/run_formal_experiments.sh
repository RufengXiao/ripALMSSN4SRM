#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  printf 'Usage: %s OUTPUT_ROOT REAL_DATA_ROOT [PYTHON]\n' "$0" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_ROOT="$1"
REAL_DATA_ROOT="$2"
PYTHON_BIN="${3:-python3.8}"

if [[ -e "$RESULTS_ROOT" ]]; then
  printf 'Output root already exists: %s\n' "$RESULTS_ROOT" >&2
  exit 2
fi
mkdir -p "$RESULTS_ROOT"
cd "$SCRIPT_DIR"

"$PYTHON_BIN" -B -u Test2_RealData.py \
  --out "$RESULTS_ROOT/real" --data-root "$REAL_DATA_ROOT" --threads 8
"$PYTHON_BIN" -B -m reporting.validate_outputs \
  --kind real --input "$RESULTS_ROOT/real"

"$PYTHON_BIN" -B -u Test3_AS_Warm.py \
  --out "$RESULTS_ROOT/as_real" --suite real \
  --real-reference "$RESULTS_ROOT/real" --threads 8
"$PYTHON_BIN" -B -m reporting.validate_outputs \
  --kind as-real --input "$RESULTS_ROOT/as_real"

"$PYTHON_BIN" -B -u Test1_SynData.py \
  --out "$RESULTS_ROOT/synthetic" --threads 8
"$PYTHON_BIN" -B -m reporting.validate_outputs \
  --kind synthetic --input "$RESULTS_ROOT/synthetic"

"$PYTHON_BIN" -B -u Test3_AS_Warm.py \
  --out "$RESULTS_ROOT/as_synthetic" --suite synthetic \
  --threads 8
"$PYTHON_BIN" -B -m reporting.validate_outputs \
  --kind as-synthetic --input "$RESULTS_ROOT/as_synthetic"

mkdir -p "$RESULTS_ROOT/reports"
"$PYTHON_BIN" -B -m reporting.summarize_synthetic \
  --input "$RESULTS_ROOT/synthetic" \
  --summary "$RESULTS_ROOT/reports/synthetic_figure_data.csv" \
  --figure "$RESULTS_ROOT/reports/time_by_loss_panel.pdf"
"$PYTHON_BIN" -B -m reporting.generate_real_table \
  --input "$RESULTS_ROOT/real" \
  --output "$RESULTS_ROOT/reports/real_data_comparison.tex"
"$PYTHON_BIN" -B -m reporting.generate_as_table \
  --synthetic-input "$RESULTS_ROOT/as_synthetic" \
  --real-input "$RESULTS_ROOT/as_real" \
  --summary "$RESULTS_ROOT/reports/as_table_data.csv" \
  --output "$RESULTS_ROOT/reports/as_comparison.tex"

printf 'All experiment stages and report generation completed. Outputs: %s\n' "$RESULTS_ROOT"
