# Experiment Outputs

This checklist maps the numerical outputs to the experiments reported in
`revision_20261201.tex`. It is an output contract for a fresh formal rerun;
the existing preliminary directories are not overwritten. The executable
validators and report generators are under `reporting/`.

## Synthetic Figure 1

The formal grid is `case=1,...,9`, `(n,d)=(250*case,5000*case)`, five seeds,
three losses, and Superquantile/ESRM/Extremile: 810 solver rows total. The
existing seed-217 pilot is preliminary only; it is not enough to regenerate
the five-instance Figure 1. Each ALM and ADMM row in
`results.csv` must retain:

- `case`, `seed`, `loss`, `weight_function`, `l1_factor`/`eta`, and `method`;
- `elapsed_seconds`, `status`, `stop_reason`, `strict_converged`;
- `final_kkt`, the five residual components, `iterations`, and `final_objective`;
- `l1_reg`, `lambda_scale`, `lambda_basis`, `objective_scale`, and `n,d`.

All new stages optimize nF internally and stop/report on F. Each result records
`objective_multiplier`, `internal_l1_reg`, `internal_objective`, `native_kkt`,
normalized residual components, and `scale_protocol`. `stopping_history.json`
keeps the sampled normalized KKT, while `history.json` keeps the normalized
objective and per-iteration accuracy. `objtol_converged` is separate from
`kkt_converged`. An ADMM cap return has a separately recomputed final KKT and
retains `last_stopping_check_iteration` to distinguish its sparse checks.

For each case/loss/risk group, time is averaged over completed runs only.
An ADMM time point is omitted if any of its five runs timed out at 1800 s;
timeout rows have no completion time or objective. The signed paired objective
quantity is computed only for finite, completed matched pairs:

```text
(F_ADMM - F_ALM) / (1 + abs(F_ADMM))
```

and is averaged only over finite completed ALM/ADMM pairs.

## Real-data table

Use Dexter `(300,20000)`, LiverC `(76,36547)`, and BreastC `(151,54675)`;
all three losses, all three risks, and the loss-specific factors in
`experiment_protocol.py`: 81 paired targets or 162 solver rows. The table needs:

- `elapsed_seconds` for Time;
- `outer_iterations` and `total_inner_iterations` for ALM, and `iterations`
  for ADMM;
- `final_kkt` for both methods and the signed paired objective difference;
- `nnz` (and optionally `nnz_fraction`) for the ALM solution.

Each completed task also keeps `solver.log`, `iteration_trace.json` for ALM,
and the effective ALM settings in `result.json` for auditability.

## Adaptive sieving table

Use Syn1 `(200,25000)` and Syn2 `(500,50000)` with three seeds, plus LiverC
and BreastC with one real-data repeat: 54 synthetic and 18 real paths. The AS
synthetic sizes are the distinct sizes printed in the manuscript's AS table;
they use the same class-conditional Gaussian data law as Test1, not the Test1
case dimensions. For each loss/risk/data group, retain
the 40-point path output for `AS`, `Warm`, and `Cold`:

- per-point `seconds` and `objective`;
- per-point normalized KKT, stop category, outer and SSN iteration counts;
- path factors, `l1_reg`, `lambda_basis`, and `objective_scale`;
- path totals and means in `result.json`, with raw `path_audit.json`,
  `path_points.csv`, `solver_calls.jsonl`, and `result.pkl`.

The reported AS table is average seconds per path point and the parenthesized
AS speedup is relative to Cold. AS keeps the original screening, expansion,
Cold/Warm initialization, and no-ADMM-warm-start rules.
`AS_restricted_final_kkt` describes the last reduced solve; `AS_final_kkt`
audits the returned full model on F. The screening residual and its success
flag are retained separately. Full-dimensional dual model paths use u/n.

## Regeneration order

1. Complete a fresh Test1 synthetic run and run `reporting.validate_outputs`;
   regenerate Figure 1 plus its
   summary CSV from its complete five-seed output only.
2. Complete a fresh Test2 real-data run and run the Real validator; regenerate the real-data LaTeX
   table from its `results.csv` and paired summaries, including the explicitly
   recorded `nnz` values.
3. Complete Test3 synthetic and real AS runs and regenerate the AS LaTeX
   table from `path_points.csv`/`results.csv`.

Do not mix rows from earlier normalized-objective conventions or earlier AS
data-generation protocols.
