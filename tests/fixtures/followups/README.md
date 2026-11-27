# followups/ (Track Q)

Generator: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_followups.R`
(re-running gives identical bytes). Format: DESIGN D8 (binary arrays + `manifest.txt`),
text facts in `facts.txt` (`key<TAB>item<TAB>item...`, `NA` = R's NA, newlines as `\n`).
Every case starts from a genuine `lmer()` on `tests/data/<data>` read with the column
classes in `facts.txt` (`col_class_*`), and records that fit's `fixef`, `theta`, `sigma`.

- `infl_<case>/`: `influence(m[, groups])` (lme4 2.0-6 influence.merMod): `fixed`,
  `fixed_sub` (rows = `deleted`), `vc` (+ `vc_names`), `vc_sub`, `vcov`, `vcov_sub`
  (p x p x n, column-major), `groups`, `deleted` (+ class), `converged`,
  `function_evals`; `dfbeta_fixed`, `dfbeta_varcov`, `dfbetas` (or R's
  `dfbetas_error`), `cooks` (cooks.distance of the influence object); messages R
  printed during influence(). `infl_ss_subject` also: `hat` (`influence(m,
  do.coef = FALSE)`); `infl_dyestuff`: mkLmerDevfun's theta after its devfun call
  with / without `start`.
- `start_ss/`: `lmer(start=)` (numeric; list(par, theta) and R's message; error messages).
- `pred_<case>/`: `predict(m, newdata, ...)` with NA (predict's default
  `na.action = na.pass`) and factor columns. Newdata sets: `ndclass_<set>_<col>`,
  `ndlevels_<set>_<col>` (factors), values `nd_<set>_<col>` (doubles binary, others
  in facts). Calls `call_<k>` (set, then `name=deparsed value`), result `pred_<k>` or
  `error_<k>`.
- `txt_<case>/`: `print.txt` = `capture.output(print(m))`, `summary.txt` =
  `capture.output(print(summary(m)))` for fits with weights / offset / subset /
  na.action and with fit warnings; `fit_conditions` = messages and warnings of the
  fit itself, in order.
