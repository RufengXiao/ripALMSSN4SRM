# ripALMSSN

This repository contains the code and experiments for:

> A Semismooth Newton Augmented Lagrangian Method for Sparse Spectral Risk Optimization

The implementation is based on PyTorch and supports synthetic and real-data experiments.

## Objective Scaling

For ordered individual losses \(L_{[1]}(w) \leq \cdots \leq L_{[n]}(w)\), the spectral risk measure is

$$
F_{\mathrm{SRM}}(w) = \sum_{i=1}^{n} \sigma_i L_{[i]}(w),
\qquad 0 \leq \sigma_1 \leq \cdots \leq \sigma_n,
\qquad \sum_{i=1}^{n}\sigma_i = 1.
$$

The paper's sparsity-promoting objective is

$$
\mathcal{F}(w) = F_{\mathrm{SRM}}(w) + \lambda \lVert w \rVert_1,
\qquad \lambda > 0.
$$

In the code, the spectral weights are scaled to \(n\sigma_i\). Thus the implemented objective is

$$
\mathcal{F}_{\mathrm{code}}(w) = n F_{\mathrm{SRM}}(w) + \lambda \lVert w \rVert_1.
$$

Dividing the whole objective by \(n\) gives the equivalent form

$$
F_{\mathrm{SRM}}(w) + \frac{\lambda}{n}\lVert w \rVert_1.
$$

For the experiments, the regularization parameter is set by

$$
\lambda_{\mathrm{scale}} = \frac{a_\ell \lVert X^{\mathsf T}y \rVert_\infty}{n},
\qquad \lambda = c_\ell\lambda_{\mathrm{scale}},
$$

where \(a_\ell=1/2\) for binary cross-entropy and \(a_\ell=1\) for hinge and smoothed hinge losses; \(c_\ell=0.03\) for binary cross-entropy and smoothed hinge, and \(c_\ell=0.10\) for hinge.

This is a scaling of the spectral risk objective, not a replacement by an ordinary sample-averaged empirical risk.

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
