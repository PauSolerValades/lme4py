# matrix/<config> (Track T)

Combination matrix: post-fit functions (cells) x fit configurations, from genuine R
calls (lme4 2.1-0, R 4.5.3). Generator: `tools/gen_fixture_matrix.R` (~5 min;
identical bytes on re-run). Test: `tests/test_matrix.py` (profile cells: `-m slow`).

One directory per fit configuration (`lmer(<formula>, data = dat, REML, <args>)` on
`tests/data/<data>.csv` read with the `col_class_*` classes in `facts.txt`):

- `facts.txt` (key TAB values; newlines/tabs escaped as `\n`/`\t`): the call, data,
  classes, `arg_<name>` (deparsed lmer arguments); per cell `status_<cell>` (`ok` /
  `error`), `error_<cell>` (R's `conditionMessage`), `cond_<cell>` (every warning and
  message R signalled, in order: `warning: <text>` / `message: <text minus one
  trailing newline>`); names/dimnames of the arrays.
- arrays (format D8, `manifest.txt`): `fit_*` (fixef, theta, sigma, logLik), then per
  cell: `vcov`, `wald`, `profile`, `boot` (confint matrices), `update_*`, `anova_*`
  (one array per column), `refitML_*`, `refit_*`, `predict`, `predict_nd`,
  `predict_nd_fixed`, `simulate`, `ranef<i>` + `ranef<i>_postVar`, `influence_*`,
  `allFit<i>_*`, `allFit_*`.
- texts: `summary.txt`, `print.txt`, `anova.txt`, `allFit_print.txt` (capture.output).

Cells: `summary`/`print` (text), `vcov`, `wald` (`confint(m, method = "Wald")`),
`profile` (`confint(m)`), `boot` (`confint(m, method = "boot", nsim = 20, seed = 101)`),
`update` (`update(m, <red>)`), `anova` (`anova(m0, m)`), `refitML`, `refit`
(`refit(m, simulate(m, seed = 1))`), `predict` (`predict(m)`), `predict_nd`
(`newdata = dat[21:30, ]`), `predict_nd_fixed` (same, `re.form = NA`), `simulate`
(`nsim = 2, seed = 42`), `ranef` (`condVar = TRUE`), `influence` (`groups = <grp>`),
`allFit`, `allFit_summary`, `allFit_print` (6 configurations only).
