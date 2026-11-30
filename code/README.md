# ripALMSSN

Code for **A Semismooth Newton Augmented Lagrangian Method for Sparse
Spectral Risk Optimization**. The public entry points reproduce the three
experiment groups described in the manuscript:

- `Test1_SynData.py`: the nine-scale synthetic ALM/ADMM comparison;
- `Test2_RealData.py`: the Dexter, LiverC, and BreastC ALM/ADMM comparison;
- `Test3_AS_Warm.py`: the AS/Cold/Warm solution-path comparison.

All numerical choices used by these entry points are collected in
`experiment_protocol.py`. The source package contains no experiment output;
each run writes to the new directory supplied with `--out`.

## Numerical Protocol

The solver uses the normalized objective in the manuscript,

\[
  \mathcal F(w)=\sum_{i=1}^n \sigma_i\,\ell(w;x_i,y_i)+\lambda\|w\|_1,
  \qquad \sum_i\sigma_i=1.
\]

The experiment entry points optimize `n*F` internally to retain the established
ALM/ADMM parameter policy. Their objective evaluators and stopping checks use
`F`: dual variables are divided by `n`, and all five KKT residuals are
recomputed with normalized lambda and proximal maps. Parameter updates retain
the internal residuals. The recorded objective and lambda use the manuscript
scale. The regularization reference is shared by all three
spectral risks and all three experiment stages:

\[
  \lambda_{\rm scale}=a_\ell\|X^Ty\|_\infty/n,
\]

where `a_l=0.5` for binary cross-entropy and `a_l=1` for hinge and smoothed
hinge. The synthetic one-point factors are `0.03`, `0.03`, and `0.10` for
BCE, smoothed hinge, and hinge, respectively. The real-data table uses
`(0.20, 0.07, 0.03)` for BCE and `(0.10, 0.05, 0.01)` for each hinge loss.

The code uses `q=0.85` for the superquantile, which is the same upper-tail
choice as the manuscript's `nu=0.15` (`q=1-nu`). ESRM uses `varrho=1` and
Extremile uses `r=2`.

The stopping tolerances are `tol=1e-5` and `objtol=1e-7`; the objective-change
denominator is `1/n + abs(F)`, as in the manuscript. Formal ALM/ADMM workers
use 8 BLAS/PyTorch threads and a per-run timeout of 1800 seconds. The
synthetic comparison has five seeds and `(n,d)=(250*case,5000*case)`; the
runner therefore declares `2*9*5*3*3=810` solver fits. Its
feature design has support size `min(d,max(20,floor(n/10)))`, signal energy
20 before row normalization, and an approximately 70% exact-zero mask.

For ALM, formal runs use the internal `n*F` scale, so the implemented initial
values use `n*lambda`:

- hinge: `beta=max(50*n*lambda,5)`, `rho0=max(50*n*lambda,20)`;
- smoothed hinge and BCE: `beta=max(20*n*lambda,5)`,
  `rho0=max(20*n*lambda,20)`.

The 12/01 manuscript writes these initial formulas using the internal
`n*lambda` scale. The formal runs also use residual-triggered updates and recovery, and set
`fixed_penalty_schedule=False`, so rho does not follow a fixed geometric
schedule. For dimensions of at least 20,000, the adaptive beta/rho branch is
enabled for BCE and for smoothed hinge when normalized lambda is at least
`0.05`. These choices depend on dimension, loss, and lambda scale, not on case
or dataset. See [PROTOCOL_AUDIT.md](PROTOCOL_AUDIT.md) for the agreed manuscript
edits and the complete protocol audit.

The implementation uses `tau=0.05`, an initial line-search step of one, and
midpoint bracketing (`.5`), as stated in the 12/01 manuscript. Setting
`fixed_penalty_schedule=True` is retained only for an explicit fixed-schedule
diagnostic.
For BCE with at least 20,000 features and non-superquantile weights, the
established Newton safeguard activates after small Newton steps, with activation
parameter `0.5`. Superquantile stays undamped. Restricted AS solves select
this policy using the full feature dimension. The AS rules, lambda paths and
Cold/Warm initialization are unchanged; AS screens using normalized duals.

## Environment

The reference environment is Python 3.8 with the versions in
`requirements.txt`:

```bash
python3.8 -m pip install -r requirements.txt
```

The checked-in `.so` files are platform/ABI specific. Rebuild them from
`src/util/` and `backend/` when running on another Python or platform.

The real-data files are intentionally not included. Put them under a data
root as described in [data/README.txt](data/README.txt).

## Running

Use a fresh output directory for every protocol. Existing results are never
overwritten.

```bash
python3.8 -B -u Test2_RealData.py \
  --out results/real --data-root /path/to/data --threads 8

python3.8 -B -u Test3_AS_Warm.py \
  --out results/as_real --suite real \
  --real-reference results/real --threads 8

python3.8 -B -u Test1_SynData.py \
  --out results/synthetic --threads 8

python3.8 -B -u Test3_AS_Warm.py \
  --out results/as_synthetic --suite synthetic \
  --threads 8
```

Synthetic AS creates its own training data using the registered synthetic
generator. `--synthetic-reference` is optional and, when supplied, audits the
completed Test1 output against the shared synthetic protocol. The reporting
validator checks the AS data dimensions, seeds, generator metadata, and array
shapes directly.

The formal runners save each task below `runs/<task-id>/result.json` before
updating the aggregate `results.csv`. Timeout records are retained with
`status="timeout"` and have no fabricated objective, KKT, or completion time.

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

## Tests

Run the protocol, scaling, and reporting-contract tests from this directory:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```
