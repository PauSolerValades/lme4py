# sleepstudy_accessors — R accessors of a genuine lmer() fit (Track E)

Generator: `tools/gen_fixture_accessors.R` (lme4 2.0-6, R 4.5.3, OpenBLAS 0.3.33).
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
