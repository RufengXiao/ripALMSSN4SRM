# Experiment Results

Experiment outputs are generated at runtime and intentionally excluded from
the source-code package. Use a fresh, dated output directory:

    python3 -B -u run_all_experiments.py --out-root results/final_rerun_YYYYMMDD --data-root /path/to/real-data --threads 8

The output root contains synthetic/, real/, and as/ stage directories,
controller logs, run manifests, and per-task results. Each stage writes
checkpoints as it proceeds.
