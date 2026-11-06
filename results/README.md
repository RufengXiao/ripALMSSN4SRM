# Experiment Results

Experiment outputs are generated at runtime and intentionally excluded from
the source-code package. Use a fresh, dated output directory:

Run Test1_SynData.py, Test2_RealData.py, and Test3_AS_Warm.py separately,
passing each a fresh output directory.

The output root contains synthetic/, real/, and as/ stage directories,
controller logs, run manifests, and per-task results. Each stage writes
checkpoints as it proceeds.
