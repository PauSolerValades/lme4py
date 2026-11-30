# sleepstudy_accessors — R accessors of a genuine lmer() fit (Track E)

Generator: `tools/gen_fixture_accessors.R` (lme4 2.1-0, R 4.5.3, OpenBLAS 0.3.33).
Re-running it gives identical bytes. Before writing, each fit's fixef and theta
are checked `identical()` to `../sleepstudy_ml_opt[/singular]` (same model).

`lmer(Reaction ~ Days + (Days|Subject), sleepstudy, REML = FALSE)`, then, in
the same session:

- `ranef_<g>` (levels x terms) = `as.matrix(ranef(m, condVar = FALSE)[[g]])`;
- `VarCorr_sc` = `attr(VarCorr(m), "sc")`; `VarCorr_<g>_cov` = `VarCorr(m)[[g]]`,
  `_stddev` / `_correlation` = its attributes;
- `fitted` = `fitted(m)`, `residuals` = `residuals(m)` (default type "response").

`accessors.txt` (text facts, `key<TAB>value`, items space-separated; the
generator checks no name contains whitespace): list names, row/column names,
dimnames, `class`, `useSc`, and the names of `fitted` / `residuals`.

`singular/`: the same for `y ~ Days + (Days|Subject)` on the singular data of
`../sleepstudy_ml_opt/singular` (`y` checked identical to its `y.f8`).

`tcrossprod/`: `theta` (3 x 2000, `set.seed(1); rnorm`) and `tcrossprod`
(4 x 2000) = `c(tcrossprod(Li))` with `Li[lower.tri(Li, diag = TRUE)] <- theta[, k]`,
the product `mkVarCorr` computes. Evidence for the operation order R's OpenBLAS
`dsyrk` uses (an FMA; Track E notes E5); the two fits above cannot tell it apart
from a plain sum.
