# ripALMSSN

This repository contains the code and experiments for:

> A Semismooth Newton Augmented Lagrangian Method for Sparse Spectral Risk Optimization

The implementation is based on PyTorch and supports synthetic and real-data experiments.

## Objective Scaling

The code uses the following objective:

```
F_code(w) = n * R_avg(w) + lambda * ||w||_1
```

Here, `R_avg(w)` is the sample-averaged empirical risk. The risk term is
multiplied by the sample size `n`; the L1 term is not. Equivalently, after
dividing the whole objective by `n`, the same minimizer is obtained from

```
R_avg(w) + (lambda / n) * ||w||_1
```

## Environment

The code was tested with Python 3.8 and the following packages:

| Package | Version |
| --- | --- |
| PyTorch | 1.13.1 |
| NumPy | 1.24.2 |
| SciPy | 1.10.1 |
| scikit-learn | 1.2.2 |
| pandas | 2.0.0 |
| threadpoolctl | 3.1.0 |

Install the dependencies with:

```bash
python3.8 -m pip install -r requirements.txt
```

The included `.so` files are platform and ABI specific. Rebuild them from the sources in `src/util/` and `backend/` when necessary.

## Run Experiments

The three public entrypoints are:

- `Test1_SynData.py`: synthetic-data ALM/ADMM experiments
- `Test2_RealData.py`: real-data ALM/ADMM experiments
- `Test3_AS_Warm.py`: AS/Cold/Warm solution paths

Synthetic experiments:

```bash
python3.8 -B -u Test1_SynData.py --out results/synthetic --threads 8
python3.8 -B -u Test3_AS_Warm.py --out results/as_synthetic \
  --suite synthetic --synthetic-reference results/synthetic --threads 8
```

Real-data experiments:

```bash
python3.8 -B -u Test2_RealData.py --out results/real \
  --data-root /path/to/data --threads 8
python3.8 -B -u Test3_AS_Warm.py --out results/as_real \
  --suite real --real-reference results/real --threads 8
```

Real-data files are not included. See [data/README.txt](data/README.txt) for the required files and dimensions.

Run the release tests with:

```bash
python3.8 -m unittest discover -s tests -v
```

## Citation

If you use this code in your research, please cite:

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
