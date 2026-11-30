# Formal experiments for the 12/01 manuscript

This package is the frozen starting point for the formal rerun. It is copied
from the frozen formal source and contains no archived numerical
results or manuscript tables. All three experiment entry points live under
`code/`:

```text
Test1_SynData.py       nine-scale synthetic ALM/ADMM grid (810 fits)
Test2_RealData.py      Dexter/LiverC/BreastC ALM/ADMM grid (162 fits)
Test3_AS_Warm.py       AS/Cold/Warm solution paths
```

The single numerical protocol is in `code/experiment_protocol.py`. The
reporting contract and code-to-text audit are in
`PLOT_DATA_CONTRACT.md` and `code/PROTOCOL_AUDIT.md`.

Run all commands from this package's `code` directory with Python 3.8. The
real input files are supplied separately as described by `code/data/README.txt`.
Every formal run must use a new output directory.

The complete sequence is available as `code/run_formal_experiments.sh`. It
runs the real ALM/ADMM comparison, real AS paths, the synthetic ALM/ADMM grid,
then synthetic AS paths, validating each stage before continuing. Synthetic AS
generates its own training data; a completed Test1 output may be supplied for
an optional alignment audit. Set the real-data root to a directory containing
the files listed in `code/data/README.txt`.

Before generating any report, validate the complete output:

```bash
cd /home/Code/response_code/formal_experiments_20261201/code
python3 -m reporting.validate_outputs --kind synthetic --input results/synthetic
python3 -m reporting.validate_outputs --kind real --input results/real
python3 -m reporting.validate_outputs --kind as-synthetic --input results/as_synthetic
python3 -m reporting.validate_outputs --kind as-real --input results/as_real
```

The report commands are:

```bash
python3 -m reporting.summarize_synthetic \
  --input results/synthetic \
  --summary reports/synthetic_figure_data.csv \
  --figure reports/time_by_loss_panel.pdf

python3 -m reporting.generate_real_table \
  --input results/real --output reports/real_data_comparison.tex

python3 -m reporting.generate_as_table \
  --synthetic-input results/as_synthetic --real-input results/as_real \
  --summary reports/as_table_data.csv --output reports/as_comparison.tex
```

The validators intentionally reject preliminary seed subsets, old objective
scales, incomplete paths, missing paired metrics, and path files without
per-point SSN work counters.
