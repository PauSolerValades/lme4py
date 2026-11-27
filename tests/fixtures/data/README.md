# data/<case> (Track K, WP-DATA)

Generator: `tools/gen_fixture_data.R` (reproducible: two runs give identical
bytes). Each case is a genuine R call `lmer(form, data = D, REML = ., <args>)`
where `<args>` are R *expressions* (`subset = obs > 15`, `weights = w`,
`na.action = na.exclude`, `offset = off`, `control = lmerControl(check.* = ...)`),
recorded in `facts.txt` as `arg_<name>` / `control_<name>`. Data:
`tests/data/{sleepstudy_k,sleepstudy_na,sleepstudy_r,rz}.csv` (R's `NA` written
as `NA`; factor columns as labels, their levels in `factor_levels_<col>`).

- Full cases (`trace_deviance.f8` present): lFormula arrays, `model.weights` /
  `model.offset` of the frame, every devfun call (traced as in
  `tools/gen_fixture_random.R`), fit, `devcomp`, `logLik(REML = FALSE/TRUE)`,
  `weights()`, accessors; frame row names, `na.action` attribute (`na_action`,
  `na_action_names`, `na_action_class`).
- Every case: lFormula's warnings/messages in order (`lf_cond`, class TAB text)
  and its error (`lf_error`); newlines escaped as `\n`.
- `lmer()` error cases: `error`. lFormula-only cases: `X`, `X_colnames`,
  `fit_error` if `lmer()` then fails, `rankZ` (R's rankMatrix) for `rankZ_*`.
