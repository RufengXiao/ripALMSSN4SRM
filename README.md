# ripALMSSN

Reproducible code for *A Semismooth Newton Augmented Lagrangian Method for
Sparse Spectral Risk Optimization*.

This repository contains the reproducible source package only. Experimental
results, logs, generated plots, real-data files, and temporary build outputs
are intentionally excluded.

The three public experiment entrypoints are deliberately kept at the package
root:

```text
Test1_SynData.py    Synthetic ALM/ADMM comparison (cases 1--9)
Test2_RealData.py   Real-data ALM/ADMM comparison
Test3_AS_Warm.py    AS/Cold/Warm solution paths
```

The small runtime modules are grouped under `scripts/common/`,
`scripts/synthetic/`, `scripts/real/`, and `scripts/as_path/`. They are called
by the three entry points and are not additional commands to run independently.

## Setup

The released binaries were built and checked with Python 3.8, PyTorch 1.13.1,
NumPy 1.24.2, SciPy 1.10.1, scikit-learn 1.2.2, pandas 2.0.0,
threadpoolctl 3.1.0 and g++ 9.4.0. Install a platform-matching PyTorch build,
then run:

```bash
python3.8 -m pip install -r requirements.txt
```

`src/util/*.so` and `backend/pava_safeguarded_pilot.so` are platform/ABI
specific. If they cannot be used on the target machine, rebuild the matching
extension with the setup scripts in `src/util/` and the C++ source in
`backend/`.

Real-data inputs are intentionally not included. Their expected paths and
shapes are listed in `data/README.txt`.

## Experiments

Use a new output directory for Test1 and Test2. Test3 can resume a partial
run with the same arguments:

```bash
python3.8 -B -u Test1_SynData.py --out results/synthetic --threads 8

python3.8 -B -u Test2_RealData.py --out results/real \
  --data-root /path/to/data --threads 8

python3.8 -B -u Test3_AS_Warm.py --out results/as_synthetic \
  --synthetic-reference results/synthetic --threads 8

python3.8 -B -u Test3_AS_Warm.py --suite real --out results/as_real \
  --real-reference results/real --threads 8
```

The frozen synthetic protocol is the `FORMAL_PROTOCOL` dictionary in
`Test1_SynData.py`: five seeds, nine cases, three losses, and SQ/ESRM/EXT with
parameters `.85/1/2`. Both real and synthetic
runs use the same `select_alm_settings` solver policy; real data only changes
the declared preprocessing and regularization path. Each task writes a
checkpoint and a result before the next task starts. The 1800-second process
limit is recorded as a timeout rather than a completed solve.

Each run records elapsed solver time, final objective, KKT residuals,
iterations, and its stopping status. Train and test classification accuracy
are calculated at each stored solver iteration and retained in the solver's
history arrays, but are not written to the formal result files. Solver times
include this accuracy-calculation cost. Zero-model risk diagnostics are not
computed.

The modules under `scripts/` contain the experiment loops, AS path adapters,
shared parameter selection, checkpointing, and result CSV writing.
Development probes, hash-based source auditing, alternative data generators,
result plotting, and LaTeX generation are excluded.

Run the package smoke tests without launching an experiment:

```bash
python3.8 -m unittest discover -s tests -v
```

## Citation

```bibtex
@misc{xiao2026semismoothnewtonaugmentedlagrangian,
  title        = {A Semismooth Newton Augmented Lagrangian Method for Sparse Spectral Risk Optimization},
  author       = {Rufeng Xiao and Rujun Jiang and Xudong Li and Defeng Sun},
  year         = {2026},
  eprint       = {2607.05991},
  archivePrefix = {arXiv},
  primaryClass = {math.OC},
  url          = {https://arxiv.org/abs/2607.05991}
}
```
