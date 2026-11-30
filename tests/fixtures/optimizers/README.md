# optimizers/ — Track P (WP-OPT)

Generator: `tools/gen_fixture_optimizers.R` (lme4 2.1-0, minqa 1.2.8, nloptr 2.2.1 /
NLopt 2.11.0, R 4.5.3). Re-running it gives identical bytes (md5sum over this
directory). Data: `tests/data/<csv>` with Track J's column classes
(`tests/fixtures/random/<src>/facts.txt`).

Per fit case (`bobyqa_*`, `nm_*`, `start_*`, `verbose_*`, `none_start`): a genuine
`lmer()` call, traced with `base::trace()` (inserted code only; the traced fit is
`identical()` to an untraced one: fixef, theta, devcomp, optinfo, conditions,
console output). Arrays: `trace_phase` (i4; 1 init, 2 nloptr x0 probes,
3 optimizer — set at optwrap's entry and nloptr's `num.evals <- 0` —, 4 deriv12,
5 reset, 6 restart_edge, 7 check.boundary), `trace_theta` (nth x calls),
`trace_deviance`, `fixef`, `theta`, `sigma`, `logLik`, `cmp`, `optinfo_val`,
`gradient`/`Hessian` (if computed), `y` (cases with a constructed response).
`facts.txt` (`key<TAB>v1<TAB>v2...`, doubles `%.17g`, `\n` escaped): call
(src, formula, REML, ctrl), devcomp names/dims, optinfo (optimizer, feval,
conv_opt, message, control as `name=value`, optimizer warnings, lme4 conv
messages/code), `conditions` (R's warnings/messages in order). `verbose.txt`:
the console output (`capture.output`) when there is any.

`start_errors/facts.txt`: getStart's `stop()` messages and the
`optimizer = "none"` error. `adj_<opt>/`: a genuine `lme4:::optwrap(..., adj =
TRUE)` call on an lmer devfun (every fn call, par, fval, control).
`allfit_<case>/`: `allFit(m)` — per fit `fitK_*` (fixef, theta, logLik, sigma,
sdcor; facts optCtrl, optinfo, control, lme4 messages), `summary(allFit)` arrays
(`fixef`, `theta`, `sdcor`, `llik`, `feval`) and names, `verbose.txt`,
`print.txt` and `print_without_nlminbwrap.txt` (R's print of its own fits minus
nlminbwrap).
