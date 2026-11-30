# Plot and Table Data Contract

The report scripts consume only structured output from the formal entry points.
They do not read old pickle summaries or values copied from the manuscript.
Each report command calls `reporting.validate_outputs` first; incomplete grids,
timeouts where a table requires completion, old objective scales, mismatched
lambda pairs, and incomplete AS paths are rejected.

## Figure 1

`results/synthetic/results.csv` must contain all 810 rows:

```text
case 1..9 x seed {217,42,2017,2021,2024}
x loss {binary_cross_entropy,smoothed_hinge,hinge}
x risk {superquantile,esrm,extremile}
x method {ALM,ADMM}
```

The corresponding `data/case{case}_seed{seed}/metadata.json` files must certify
the declared dimensions, support rule, signal energy, sparsity, objective scale,
and lambda scale. ALM and ADMM rows for one task must share the same data,
lambda scale, factor, normalized objective convention, and lambda value.

Every completed row records normalized `final_objective`, `final_kkt`, all five
residuals, `elapsed_seconds`, iteration counts, `nnz`, `lambda_scale`, `l1_reg`,
`n`, `d`, and objective-scale metadata. A timeout row contains no completion
time, objective, or KKT value. For each case/loss/risk group:

```text
ALM time = mean of completed ALM rows
ADMM time = omitted if any of the five ADMM rows timed out
Rel. Diff. = (F_ADMM - F_ALM) / (1 + abs(F_ADMM))
```

Relative difference is averaged over finite completed ALM/ADMM pairs only.
`reporting/summarize_synthetic.py` writes the exact CSV used by the PDF
generator. It does not invent values for missing runs.

## Real-Data Table

The Real table requires 162 completed rows: three datasets, three losses, three
risks, three factors per loss, and two methods. It reports:

```text
Time = elapsed_seconds
Iter = ALM outer_iterations(total_inner_iterations) / ADMM iterations
Diff = (F_ADMM - F_ALM) / (1 + abs(F_ADMM))
KKT = 10^6 * final_kkt
NNZ = ALM nnz
```

Both rows in every pair must use the same data, risk, factor, normalized lambda,
and objective convention. `reporting/generate_real_table.py` writes LaTeX only
after all 162 rows pass validation.

## AS Table

The AS output contains one summary row and exactly 40 rows in `path_points.csv`
for each task:

```text
synthetic: 2 datasets x 3 losses x 3 risks x 3 seeds = 54 tasks
real:      2 datasets x 3 losses x 3 risks       = 18 tasks
```

Each point retains seconds and normalized objective for AS/Cold/Warm, final
KKT, stop category, outer/SSN/line-search counts, solver-call count, NNZ, AS
restricted and full-space KKT, screening residual/flag, path factor, `l1_reg`,
`lambda_scale`, `lambda_basis`, and `objective_scale`. `solver_calls.jsonl`
must reconcile every point's call count and work totals. Warm point 1 is audited
against the Cold point 1 call because it intentionally reuses that solve. The
validator also checks that each task ID matches its dataset/loss/risk/seed
fields and that a dataset/loss path uses one `lambda_scale` across risks.

The AS table averages seconds over all 40 path points and declared repeats. Its
parenthesized factor is `Cold_mean_seconds / AS_mean_seconds`. The report does
not use a path point unless its restricted and full-space KKT values satisfy the
objective-gap bound and the screening residual is below `1e-6`.

## Scale and Manuscript Audit

The reported objective is normalized mean `F`; the solvers optimize `nF`
internally and record both scales. The common lambda basis is
`a_loss_max_abs_XTy_over_n`. The signed comparison uses the denominator
`1+abs(F_ADMM)`, exactly as in the text.

The 12/01 manuscript records the implementation's midpoint line-search
bracketing (`.5`) and summarizes the residual-triggered/adaptive beta-rho
updates under the internal `n*lambda` scale. The synthetic generator's
signal energy/row normalization and the exact 40-point AS path ranges are also
explicit in code and metadata. The agreed manuscript edits are documented in
`code/PROTOCOL_AUDIT.md`; final paper figures and tables must be regenerated
from complete outputs produced by this package.
