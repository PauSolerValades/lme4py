# sleepstudy_ml_opt — every devfun call of R's lmer() (Track C)

Generator: `tools/gen_fixture_opt_sleepstudy.R` (lme4 2.0-6, nloptr 2.2.1 linking
NLopt 2.11.0, R 4.5.3). `lmer(Reaction ~ Days + (Days|Subject), sleepstudy,
REML = FALSE)`, traced with `base::trace()` (inserted code only); the traced
fit's fixef, theta and whole `optinfo` are `identical()` to an untraced fit
(checked by the generator before writing). Re-running it gives identical bytes.

Arrays (format D8, `manifest.txt`):

- `trace_theta` (3 x ncalls, column k = call k): `pp$theta` after call k, i.e.
  the theta the C++ core evaluated. `trace_deviance`: the value devfun returned.
- `trace_phase` (i4) — where the call came from (lme4 2.0-6 / nloptr 2.2.1 lines):

  | code | label | source |
  |---|---|---|
  | 1 | init | `mkLmerDevfun`: `devfun(rho$mkPar(rho$pp$theta))` (R/modular.R:704) |
  | 2 | nloptr_x0 | nloptr probes `eval_f(x0)` twice: `is.list(eval_f(x0, ...))` (R/nloptr.R:380) and `is.nloptr()` `f0 <- x$eval_f(x$x0)` (R/is.nloptr.R:93) |
  | 3 | optimizer | NLopt BOBYQA evaluations inside `.Call(NLoptR_Optimize)` (= `feval`) |
  | 4 | derivs | `deriv12(fn, opt$par, fx = opt$value)` in `optwrap`; `opt$value` is NULL for nloptwrap (it returns `fval`) so deriv12 also evaluates `fun(x)` (R/deriv.R) |
  | 5 | reset | `optwrap`: `if (!use.last.params) fn(opt$par)` |
  | 6 | restart_edge | `optimizeLmer` `if (restart_edge)` block (not reached for sleepstudy: no theta on a bound) |
  | 7 | check_boundary | `check.boundary()` (not reached: no theta within 1e-5 of a bound) |

- `optinfo_feval`, `optinfo_conv_opt`, `optinfo_val`, `optinfo_derivs_gradient`,
  `optinfo_derivs_Hessian` = `m@optinfo` fields; `fixef`, `theta`, `sigma`,
  `logLik`, `deviance` of the fit.

`optinfo.txt`: text facts, `key<TAB>value` (doubles `%.17g`): optinfo message,
optimizer, lme4 convergence messages, warning count, nloptr/NLopt versions, and
`nloptr_opt_*` = the full option list nloptr passed to `NLoptR_Optimize` (after
`nloptr.add.default.options`).

## `singular/` — same generator, a fit that ends on a bound

Data: sleepstudy with each subject's own OLS `Days` slope replaced by the mean
slope (`y` stored as `y.f8`; `Days`, `Subject` from `tests/data/sleepstudy.csv`),
`lmer(y ~ Days + (Days|Subject), REML = FALSE)`. `theta[3]` ends exactly at its
lower bound 0, so `optimizeLmer`'s `restart_edge` block runs (3 calls: `d0`, one
boundary gradient, reset; gradient >= 0, so no restart) and `deriv12` is skipped
(singular). 57 calls, `feval` 50, `NLOPT_XTOL_REACHED`, lme4 message
"boundary (singular) fit". No `optinfo_derivs_*` arrays (R's `derivs` is NULL).
