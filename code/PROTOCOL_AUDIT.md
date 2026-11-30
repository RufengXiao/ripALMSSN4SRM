# Protocol Audit

This audit compares the frozen release code with the current `/home/Code/response_code/revision_20261201.tex` draft. The explicit line-search and ALM-formula differences below are agreed manuscript edits; they do not mean the formal code should be changed. This file records protocol and reporting details, not experiment results.

| Current draft setting | Formal code | Status / manuscript action |
| --- | --- | --- |
| `nu=.15`, `varrho=1`, `r=2` | `q=.85`, `1`, `2` | Same upper-tail risk choices. |
| `lambda_scale = a_l ||X^T y||_inf/n` | `experiment_protocol.lambda_scale` | Same; logistic uses `a_l=.5`, hinge and smoothed hinge use `1`. |
| Synthetic one-point lambda factors `.03/.03/.10` | `FORMAL_ETA_BY_LOSS` | Same for logistic/smoothed-hinge/hinge. |
| Real-data lambda factors | `REAL_FACTORS` | Same: logistic `.20/.07/.03`; both hinge losses `.10/.05/.01`. |
| `tol=1e-5`, `objtol=1e-7` | `TOL`, `OBJ_TOL` | Same; objective-gap termination also requires KKT `<1e-4`. |
| Objective-change denominator `1/n+|F|` | normalized stopping monitor | Same. The code reports and checks normalized `F`. |
| `tau=.05`, `alpha=1`, midpoint bracket `.5` | `tau=.05`, initial step `1`, midpoint bracket `.5` | Aligned in `revision_20261201.tex`; the experimental line search remains fixed in code. |
| Hinge initial `beta=max(50 n lambda,5)`, `rho=max(50 n lambda,20)` | internal objective is `nF`; initial values use `n*lambda` | Aligned in `revision_20261201.tex`; subsequent updates are summarized as residual-triggered adaptive/recovery updates. |
| SC$^1$/logistic initial `beta=max(20 n lambda,5)`, `rho=max(20 n lambda,20)` | internal objective is `nF`; initial values use `n*lambda` | Aligned in `revision_20261201.tex`; the tested policy is retained. |
| Synthetic `(n,d)=(250i,5000i)`, support rule, about 70% zeros | `synthetic_dimensions`, `syn_data.py` | Stated settings match. Signal energy and row normalization are additional implementation details omitted from the draft, not conflicting statements. |
| Five synthetic datasets per scale | seeds `217,42,2017,2021,2024` | Same count; manuscript does not list seed values. |
| AS tolerance `1e-6`; three Syn1/Syn2 seeds | `AS_SCREENING_TOL`; seeds `217,42,2024` | Same count and tolerance; manuscript does not list seed values or the path endpoints. |

## Objective and Penalty Scale

The reported objective is

```text
F(w) = sum_i sigma_i * loss_i(w) + lambda * ||w||_1.
```

The entry points solve the internally scaled problem `nF`, multiplying both
the loss weights and lambda by `n`. They report `F`, divide dual variables by
`n` when checking all five KKT residuals, and use the normalized lambda in the
proximal maps. The residual-triggered beta/rho policy still uses internal-scale
solver quantities.

This scaling makes the implemented ALM starting values

```text
hinge:             beta0=max(50*n*lambda, 5), rho0=max(50*n*lambda, 20)
smoothed hinge/BCE: beta0=max(20*n*lambda, 5), rho0=max(20*n*lambda, 20)
```

The 12/01 manuscript states the initial formulas on the internal `n*lambda`
scale and summarizes the tested residual-triggered beta/rho changes and recovery logic;
the geometric factors in `select_alm_settings` are not a fixed schedule in the
formal runs (`fixed_penalty_schedule=False`). For `d>=20000`, the adaptive
beta/rho branch is enabled for BCE and for smoothed hinge when
`lambda/lambda_scale>=.05`. This branch depends on dimension, loss, and lambda
ratio, not case or dataset identity. The concise final text should avoid
asserting the old, unscaled formulas; the tuned implementation details remain
fixed by the formal package and are not an open algorithm choice.

The objective-change denominator and signed comparison match the text:

```text
obj_gap = abs(F_new-F_old)/(1/n+abs(F_old))
Rel. Diff. = (F_ADMM-F_ALM)/(1+abs(F_ADMM))
```

For BCE, labels are converted from `{-1,+1}` to `{0,1}` only inside its loss
implementation. The lambda-scale correlation uses the signed `y` vector, as in
the manuscript.

## Synthetic Data

The generator uses Gaussian class-conditional features and the stated support
rule `s=min(d,max(20,floor(n/10)))`. Its signal energy `20` is defined before
dropout and row normalization. It masks about 70% of entries to exact zero,
then normalizes every nonzero row to unit L2 norm. The manuscript specifies the
support rule and zero rate but does not state the energy or row normalization.
Test1 and AS share the same generator and keep data common across losses,
risks, and methods.

## Real Data and AS Paths

Real features are standardized columnwise and then each column is L2-normalized,
matching the text. The package expects the original Dexter, LiverC, and
BreastC inputs and checks their declared shapes.

The AS table covers Syn1 `(200,25000)`, Syn2 `(500,50000)`, LiverC, and
BreastC. The code uses 40 decreasing lambda factors: synthetic `.100` to
`.022` in `.002` steps; real logistic and smoothed hinge `.200` to `.044` in
`.004` steps; real hinge `.100` to `.022` in `.002` steps. The text does not
give these path ranges. The first Warm point reuses the Cold solve because no
previous lambda solution exists; later Warm points use the preceding solution.

AS retains the screening and active-set rules and tests the full-space KKT
residual. The formal code fixes a 350-iteration restricted-solve cap and
allows up to 100 active-set expansions; these limits are not stated in the
text. AS timings include the solver-call observer and final-lambda trace, while
separate audit-file writes are outside the per-call timer.

## Interpretation

Risk choices, lambda definitions/factors, dimensions, dataset shapes, stopping
tolerances, real preprocessing, and AS screening tolerance agree with the
current draft. The agreed line-search and ALM-initialization edits are present
in `revision_20261201.tex`; the tuned code settings remain frozen. Synthetic
signal energy/row normalization and exact AS path endpoints are additional
protocol details that the draft omits. Figure/table numbers and dependent
claims in the current draft are static and must be regenerated from complete
formal outputs; the report scripts write separate PDF/LaTeX artifacts and do
not edit the manuscript source.
