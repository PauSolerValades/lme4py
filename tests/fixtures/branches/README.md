# branches — lmer() driver branches vs genuine R runs (Track G)

Generator: `tools/gen_fixture_branches.R` (lme4 2.0-6, nloptr 2.2.1 linking
NLopt 2.11.0, R 4.5.3). Re-running it gives identical bytes (md5 of all files).
Test: `tests/test_branches.py`.

Every case is `lmer(y ~ Days + (Days|Subject), d, REML = FALSE, control = ...)`
where `d` is sleepstudy with response `y` (stored as `y.f8`; `Days`, `Subject`
from `tests/data/sleepstudy.csv`). The run is traced exactly like
`sleepstudy_ml_opt/` (same `trace()` points, same phase codes; see that
directory's README); the traced fit's fixef, theta, `optinfo` and conditions are
`identical()` to an untraced run (checked before writing).

Per case directory:

- `manifest.txt` + arrays (D8): `y`, `trace_theta` (3 x ncalls), `trace_deviance`,
  `trace_phase`; for a completed fit also `optinfo_feval`, `optinfo_conv_opt`,
  `optinfo_val`, `optinfo_derivs_gradient`/`_Hessian` (absent if R's `derivs` is
  NULL), `fixef`, `theta`, `sigma`, `logLik`, `deviance`.
- `facts.txt` (text facts, `key<TAB>value`; a newline inside a value is written
  as the two characters `\n`): `note`, `control` (the R `lmerControl()` call),
  then either `error` (R's `conditionMessage`, lmer() failed) or
  `optinfo_message`, `optinfo_warnings_count`, `lme4conv` (`NULL`/`list`),
  `lme4conv_code`, `lme4conv_messages_count`, `lme4conv_message_<k>`; always
  `conditions_count` and `condition_<k>` = `warning|message<TAB>text`, every
  warning/message lmer() signalled, in order.

`nloptr_error/facts.txt`: not an lmer() run — `nloptr()` with an objective that
`stop()`s at its 11th call: R's error unwinds out of nloptr (`error`, `eval_count`).

| case | data (`y`) | control | branch |
|---|---|---|---|
| check_boundary | slope-variance data, seed 1, s 0.3 | default | `check.boundary` moves theta[3]=3.2e-6 to 0 |
| check_boundary_reject | Reaction | `boundary.tol = 0.3` | `check.boundary` tries theta[3]=0, keeps theta |
| restart_edge | slope-variance data, seed 37, s 3 | default | theta[3] exactly 0, bgrad < 0: second `optwrap` |
| use_last_params | Reaction | `use.last.params = TRUE` | no reset; fit at last optimizer point |
| hess_relTol | Reaction | relTol 1e-3, hess tol 0.05 | code -2 then checkHess codes 2, 3 |
| hess_singular | Reaction | hess tol 100 | checkHess code -4 |
| hess_negative | Reaction | `maxeval = 5` | scaled gradient fails, checkHess code -3 |
| maxeval40 | Reaction | `maxeval = 40` | convergence code 5 warning, max\|grad\| warning |
| grad_stop | Reaction | grad "stop", `maxeval = 40` | lmer() error |
| grad_message | Reaction | grad "message", `maxeval = 40` | lmer() error "unknown check level" |
| force_derivs_singular | as check_boundary | `calc.derivs = TRUE` | deriv12 on a singular fit |
| roundoff | Reaction | xtol_rel = ftol_abs = xtol_abs = 0 | NLopt status -4 |
| roundoff_best | slope-variance data, seed 2, s 1 | as roundoff | status -4, NLopt's x != last evaluated point |

"slope-variance data, seed k, s": Reaction with each subject's OLS Days slope
replaced by the mean slope, plus `s * z[subject] * Days`, `set.seed(k); z <- rnorm(18)`.
