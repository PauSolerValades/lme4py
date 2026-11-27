# Track G notes — lmer driver branches verified against R

> Integrated into DESIGN D10 (Track G update), pitfalls 33-35 after merge. Kept as the track's original record;
> the DESIGN entries are authoritative.

Brief: `docs/tracks/TRACK_G.md`. Upstream read: lme4 2.0-6 and nloptr 2.2.1
(CRAN tarballs), NLopt 2.11.0 (GitHub tag `v2.11.0`, the version both R's
nloptr and PyPI `nlopt==2.11.0` use). Line numbers below refer to those
tarballs.

## Result

Every branch in the brief that R can reach on purpose now has an R fixture
(`tests/fixtures/branches/<case>/`, generator `tools/gen_fixture_branches.R`).
Ours matches each one bit for bit (`tests/test_branches.py::test_branch_as_R`):
the devfun-call trace (phase, theta, deviance), `optinfo` (feval, conv, message,
val, gradient, Hessian, lme4 code and messages), fixef/theta/sigma/logLik/deviance,
and every R warning/message, in order, with R's text, or R's error text.
There were **2 bugs**. Both are fixed, and each has a test that failed before the fix.
Items 6 (status < 0) and 7 (MAXTIME loop): see below.

| # | branch | R inputs (data `y`, `lmerControl`) | calls | status | evidence |
|---|---|---|---|---|---|
| 1 | `check.boundary` adjust (phase 7) | slope-variance data seed 1, s 0.3; default | 67 | bitwise | `check_boundary`: theta[3] = 3.2e-6 -> 0 (2 phase-7 calls) |
| 1 | `check.boundary` reject | sleepstudy; `boundary.tol = 0.3` | 78 | bitwise | `check_boundary_reject`: theta kept, fval re-evaluated |
| 2 | `restart_edge` restart (`bgrad < 0`) | slope-variance data seed 37, s 3; default | 141 | bitwise | `restart_edge`: 71 BOBYQA calls end on theta[3] = 0 (singular, no derivs), 3 phase-6 calls, second optwrap (2 probes, 41 BOBYQA = feval, 19 derivs, reset), ends interior |
| 3 | `use.last.params = TRUE` | sleepstudy; `use.last.params = TRUE` | 76 | bitwise | `use_last_params`: no reset; reported theta = last optimizer point != `optinfo$val` |
| 4 | checkHess codes 2+3, `relTol` (-2) | sleepstudy; relTol 1e-3, hess tol 0.05 | 76 | bitwise | `hess_relTol` (2 warnings, 3 lme4 messages) |
| 4 | checkHess code -4 | sleepstudy; hess tol 100 | 76 | bitwise | `hess_singular` |
| 4 | checkHess code -3 + "unable to evaluate scaled gradient" | sleepstudy; `maxeval = 5` | 28 | bitwise | `hess_negative` (3 warnings) |
| 4 | max\|grad\| warning + optwrap convergence warning | sleepstudy; `maxeval = 40` | 63 | bitwise | `maxeval40` |
| 5 | check level "stop" | sleepstudy; grad "stop", `maxeval = 40` | 63 | bitwise, same error text | `grad_stop` |
| 5 | check level "message" for grad | sleepstudy; grad "message", `maxeval = 40` | 63 | **bug 1 fixed** | `grad_message`: R errors "unknown check level for 'check.conv.grad'" |
| — | `calc.derivs = TRUE` forced on a singular fit | as check_boundary; `calc.derivs = TRUE` | 86 | bitwise | `force_derivs_singular` |
| 6 | NLopt status < 0 (ROUNDOFF_LIMITED) | sleepstudy; xtol_rel = ftol_abs = xtol_abs = 0 | 352 | bitwise | `roundoff` (feval 329) |
| 6 | status -4 where NLopt's x != its last point | slope-variance data seed 2, s 1; as above | 341 | bitwise | `roundoff_best` (C7 shortcut gives R's x) |
| 6 | error raised in the objective | `nloptr()` alone, objective `stop()`s at call 11 | 11 | **bug 2 fixed** | `nloptr_error`: R's error unwinds out of nloptr |
| 7 | nloptr MAXTIME retry loop | — | — | unreachable | analysis below |

"Slope-variance data, seed k, s": Reaction with each subject's OLS Days slope
replaced by the mean slope, plus `s * z[subject] * Days`, with `set.seed(k); z <- rnorm(18)`
(fixture README). I found the cases by searching seeds in R. The restart case
was the only one with default control in 1600 fits (seeds 1–400, s in 3, 4, 6, 8).
`check.boundary` adjustments are common (~1/6 of fits at s ≤ 2).

### Bugs (failed before, pass after)

1. **checkConv: action "message" for `check.conv.grad`/`check.conv.hess`.** In
   R's `switch(cc, ...)`, only the singular check has a `"message"` arm
   (checkConv.R:43). The grad, relTol and Hessian switches (97, 113, 130, 141)
   fall through to `stop("unknown check level for 'check.conv.grad'")`, even
   though `checkCtrlLevels` accepts "message". We logged the message and returned
   the fit. Fix: `_signal(..., message_ok=True)` only for the singular check.
   The error is a `ValueError`, Track C's C4 mapping for an invalid control value.
2. **nloptr swallowed an error raised by the objective.** If devfun raises inside
   NLopt (e.g. a C core `RuntimeError`), PyPI nlopt stops with `NLOPT_FORCED_STOP`
   (-5) and re-raises. The C7 handler caught `RuntimeError`, saw status < 0, and
   returned the best x with status -5. R's error unwinds out of
   `.Call(NLoptR_Optimize)`; nloptr never calls `nlopt_force_stop`. Fix: re-raise
   when status is `FORCED_STOP`.

Before the fixes (driver.py from `fbc700c`, new tests):
```
FAILED tests/test_branches.py::test_branch_as_R[grad_message] - AssertionError (extra ('message', 'Model failed to converge ...'), no error)
FAILED tests/test_branches.py::test_nloptr_objective_error_propagates_as_R - Failed: DID NOT RAISE RuntimeError
2 failed, 24 passed
```
After: `26 passed`.

### Controls (each check can fail)

`test_control_branch_off_fails`: the same case with the branch switched off must
fail the named check. Trace: `boundary_tol=0`, default `boundary_tol`,
`restart_edge=False`, `use_last_params=False`, `calc_derivs` default. Conditions:
relTol off, hess tol default, hess "ignore", grad "ignore". Error: grad
"warning". `test_control_roundoff_last_point_instead_of_best`: if the C7
shortcut returned NLopt's last evaluated point, `roundoff_best` would fail
(val, and the trace at call #337: theta[3] 2.9e-91 instead of R's 0). In
`roundoff` the two points coincide, which is why I added `roundoff_best`. The
generator is reproducible: two runs give identical md5 for all 185 files.

## Items 6–7: analysis

### 6. Status < 0 (DESIGN C7 shortcut)

- **What differs.** R's nloptr gets NLopt's `x` back for every status. PyPI nlopt
  raises for status < 0 and drops `x` (it keeps `last_optimum_value()`). We
  return the first evaluated point with the lowest f.
- **Why that is NLopt's x for BOBYQA (source, NLopt 2.11.0
  `src/algs/bobyqa/bobyqa.c`).** Every exit with a negative status goes through
  `L720` (3026–3052). There `x = clamp(xbase + xopt)` and `minf = fval[kopt]`.
  `kopt` changes only on a strict decrease, `f < fval[kopt]` (680, 1884, 2783).
  So it is the *first* point with the lowest f, as in ours. The prelim swap
  (1909–1916) moves `kopt` together with its coordinates. A shift of origin
  (`xbase += xopt; xopt = 0`, 299–302 and 2308–2313) repeats the same
  floating-point addition that produced the evaluated x, and clamps it the same
  way. NLopt's rescaling multiplies by `s` the same way in the callback and at
  return. So the bits match. Two R fits confirm it (`roundoff`, `roundoff_best`).
- **Where it could still differ.** (a) A NaN at the first NLopt evaluation:
  BOBYQA keeps `kopt = 1` (1881–1883), while ours picks the lowest finite f.
  This cannot happen in lmer: `is.nloptr` rejects a NaN at x0, and BOBYQA's
  first point is x0. (b) Exits before any evaluation (`INVALID_ARGS` for bad
  scaling or too-narrow bounds, `OUT_OF_MEMORY`: 3096–3113, 3178, 3224):
  NLopt's x is `x0/s*s`, ours is x0. That could differ in the last bit, but
  lmer cannot reach it (bounds `[0, Inf)`/`(-Inf, Inf)`, x0 = theta0).
  BOBYQA never returns `NLOPT_FAILURE`. (c) Other NLopt algorithms (user
  `optCtrl$algorithm`): not analysed. The shortcut comment says so.
- `NLOPT_FORCED_STOP` (-5): in R only `nlopt_force_stop` produces it, and nloptr
  does not expose that. nloptr's message switch falls through from FORCED_STOP to
  "Return status not recognized." (nloptr.c:816–821, missing `break`). Ours gives
  the same text, but after bug 2 we never return -5.

### 7. nloptr's MAXTIME retry loop — unreachable

nloptr.R:560–595 calls `NLoptR_Optimize` again only while
`!(opts$maxtime > 0 || status != 6)`, i.e. `maxtime <= 0` **and** status 6.
NLopt 2.11.0 returns `NLOPT_MAXTIME_REACHED` only via `nlopt_stop_time`, which is
`maxtime > 0 && elapsed >= maxtime` (src/util/stop.c:141–143; BOBYQA checks:
bobyqa.c:598, 686, 1945, 2577). The two conditions exclude each other, so the
body always runs exactly once. The nloptr comment ("sometimes the solver exits
with this code even if maxtime is set to 0") does not apply to NLopt 2.11.0.
Ours ports the same condition (`driver.nloptr`), so it also runs once. With a
user `maxtime > 0`, status 6 depends on timing (not reproducible); R and ours
both stop after one pass and return status 6 (positive, no exception in Python).

## Findings (not bugs fixed here)

1. **`lmerControl(check_conv_grad="stop")` (string) does not work in Python.**
   In R, `chk.cconv` turns a bare string into the default list with that action
   (lmerControl.R:52–60). Our `LmerControl` needs a dict
   (`_makeCC("stop", 2e-3, relTol=None)`); a string fails with `TypeError` in
   `checkConv`. `LmerControl` is outside my lane. Proposed: convert strings in
   `LmerControl.__post_init__` with R's defaults.
2. **checkHess eigenvalues:** R `eigen(symmetric=TRUE)` uses LAPACK `dsyevr`,
   numpy `eigvalsh` uses `dsyevd`. The values can differ in the last bits. That
   only matters when an eigenvalue sits on a tolerance threshold (`cond.H` is not
   kept in the result). Same for the scaled gradient: R uses
   `solve(chol(H), g)` with `dpotrf('U')` + `dgesv`; ours uses numpy
   `cholesky(H).T` + `solve`. It only enters the `%g` message and the `tol`
   comparison. Both matched in all cases here.
3. **`checkCtrlLevels` quoting:** R uses `sQuote()`, which gives curly quotes
   ‘ ’ in a UTF-8 locale. Ours uses straight quotes. Not run (it needs an
   invalid level, e.g. `"foo"`). Locale-dependent like D9/B2.
4. nloptr's `getOptions` only prints when an `nlopt_set_*` call returns
   `INVALID_ARGS` (nloptr.c:681–750); PyPI nlopt's setters raise. Only invalid
   `optCtrl` values reach this. Not run.
5. The restart is rare with default control. BOBYQA has to stop exactly on the
   bound while the deviance still falls into the interior. A loose `xtol_rel`
   (0.1) or `ftol_abs` (≥ 0.1) makes it more common: 6 restarts in 800 fits
   (seeds 1–40, s in 0.3, 1, 2, 4; seeds 6, 15, 34, 37 at s 4).

## DESIGN decisions taken

- **G1 fixture layout.** One directory per case (`branches/<case>/`), D8 arrays
  plus `facts.txt` (D8 text facts). A newline in a value is escaped as `\n` so
  each fact stays on one line (R messages contain newlines). Options: separate
  file per message; hex encoding; escaping (chosen: readable and minimal).
- **G2 conditions recorded in order, muffled after recording**
  (`withCallingHandlers` + `muffleWarning`/`muffleMessage`). Muffling happens
  after lme4's own handlers and changes nothing computed. The genuineness check
  compares traced vs untraced conditions too.
- **G3 error types.** The level-"stop" error -> `RuntimeError` and
  "unknown check level" -> `ValueError`, keeping Track C's C4 mapping. Texts are
  R's `conditionMessage`.
- **G4 the Python control for each case is written in the test** (`CONTROLS`),
  next to R's source text in `facts.txt` `control`. There is no parser for R
  control strings.

## Not verified

- checkHess code -6 (non-finite Hessian), "Gradient contains NAs" (-5), and the
  `restart_edge` warning "some gradient components are NA near boundaries". All
  need devfun to return NaN/Inf near the optimum. The ML deviance is finite for
  every finite theta (`LamtUt LamtUt' + I` is positive definite), so I found no
  reproducible input.
- Hessian/grad action "stop" for `check.conv.hess` and "stop"/"warning" for
  `check.conv.singular` (same `_signal` code as the grad "stop" case, not run
  separately). The `verbose > 0` paths (not ported).
- Status < 0 for NLopt algorithms other than BOBYQA. `INVALID_ARGS` /
  `OUT_OF_MEMORY` before any evaluation (not reachable from lmer).
- `deriv12` with bounds (lme4 never passes them on this path).

## Proposed doc changes (files read-only for this track)

- `docs/DESIGN.md` D10: in "Not run against R yet", strike the 7 items and point
  here. C7: "verified on two ROUNDOFF_LIMITED fits; equals NLopt's x for BOBYQA by
  source analysis; objective errors propagate (FORCED_STOP re-raised)". Add
  G1–G4.
- `tests/fixtures/README.md`: add a `branches/` entry (details in its own README).
- `docs/TRANSLATION_R_TO_PYTHON.md`, new pitfalls:
  - *An R `switch()` without a matching arm falls to its default.* checkConv
    accepts "message" for every check but only the singular switch handles it;
    for the others R errors. Check: for every value a validator accepts, follow
    each `switch` that uses it.
  - *Catching a broad exception to read a status can swallow the user's
    error.* PyPI nlopt reports an exception in the objective as status -5 before
    re-raising. Check: an objective that raises must propagate, as R's `stop()`
    does.
  - *A retry loop can be dead code.* nloptr's MAXTIME loop never repeats with
    NLopt 2.11.0. Check the library's source before trying to reproduce a branch.
