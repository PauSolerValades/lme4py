# Track C notes — lmer() driver: optimizer, result object

> Integrated into DESIGN D8/D10, pitfalls 17-22, AGENTS.md and the fixtures README
> after merge. Kept as the track's original record; DESIGN entries are authoritative.

Brief: `docs/tracks/TRACK_C.md`. Upstream read: lme4 **2.0-6** and nloptr
**2.2.1** tarballs (`src/contrib/nloptr_2.2.1.tar.gz`; the `Archive/` URL is 404
because 2.2.1 is the current release). PyPI `nlopt==2.11.0` in `/tmp/lme4venv`
reports `nlopt.version_major/minor/bugfix() = 2 11 0`; R's nloptr reports NLopt
`2.11.0` (fixture `optinfo.txt`).

## Result

`lme4python.lmer("Reaction ~ Days + (Days|Subject)", data, REML=False)` runs R's
code path (`lme4python/driver.py`) and makes the **same 76 devfun calls as R, in
the same phases, every theta and deviance bitwise equal**; `feval` 53,
`NLOPT_SUCCESS`, conv 0, derivatives (gradient, Hessian) bitwise equal; fixef,
theta, sigma, logLik, deviance **0 ulps** from R. A second R fixture where theta
ends on its bound (`singular/`) also matches bitwise (57 calls) and exercises the
`restart_edge` block and the singular branches of `optwrap`/`checkConv`.

**No need to vendor NLopt for this model (D10):** PyPI NLopt 2.11.0 takes R's
BOBYQA path exactly. The test is sensitive: changing `xtol_rel` by one ulp
changes call #32 (control test).

## Files

- `lme4python/driver.py` — the port (module docstring lists source line ranges).
  Named `driver.py`, not `lmer.py`: `__init__` exports the function `lmer`, which
  would shadow a submodule `lme4python.lmer` (`import lme4python.lmer as m` gives
  the function).
- `lme4python/__init__.py` — exports `lmer`, `lmerControl`, `LmerControl`,
  `LmerMod`, `OptInfo`, `mkLmerDevfun`.
- `tools/gen_fixture_opt_sleepstudy.R` -> `tests/fixtures/sleepstudy_ml_opt/`
  (+ `singular/`); format and phase codes in that directory's `README.md`.
- `tests/test_lmer_sleepstudy.py`.
- `modular.py`, `_capi.py`: unchanged.

## nloptr options R passes to NLopt (lme4 2.0-6 nloptwrap -> nloptr 2.2.1)

Chain: `optwrap` sets `control$print_level <- min(verbose, 3)` (lmer.R:2552);
`nloptwrap` fills `algorithm="NLOPT_LN_BOBYQA", xtol_abs=1e-8, ftol_abs=1e-8,
maxeval=1e5` (utilities.R:838-839, 842-843); `nloptr.add.default.options` fills every
other option from `nloptr.get.default.options` (R/nloptr.add.default.options.R);
`getOptions` in `src/nloptr.c` makes these calls, in this order (all reproduced
in `driver.NLoptR_Optimize`; the R values are in `optinfo.txt`, checked by
`test_nlopt_options_as_R`):

| # | NLopt call (src/nloptr.c line) | value | source of value |
|---|---|---|---|
| 1 | `nlopt_create(NLOPT_LN_BOBYQA, n)` (675) | n = 3 | nloptwrap default |
| 2 | `nlopt_set_stopval` (681) | `-Inf` | nloptr default (get.default.options.R:101) |
| 3 | `nlopt_set_ftol_rel` (689) | `0` | nloptr default (:109) |
| 4 | `nlopt_set_ftol_abs` (697) | `1e-8` | lme4 nloptwrap |
| 5 | `nlopt_set_xtol_rel` (705) | **`1e-4`** | nloptr default (:131) — lme4 does not set it |
| 6 | `nlopt_set_xtol_abs` (716) | `1e-8` for every x | lme4; **only the first element** of the R vector is used, replicated (`asReal`, 711-715) |
| 7 | `nlopt_set_maxeval` (724) | `100000` | lme4 `1e5`, `AS_INTEGER` |
| 8 | `nlopt_set_maxtime` (732) | `-1` | nloptr default (:164) |
| 9 | `nlopt_set_population` (740) | `0` | nloptr default (:256) |
| 10 | `nlopt_set_vector_storage` (748) | `20` | nloptr default (:269) |
| 11 | `nlopt_srand` (759) | not called (`ranseed = 0`) | nloptr default (:276) |
| 12 | `nlopt_set_lower_bounds` (887) | `(0, -Inf, 0)` | `rho$lower` |
| 13 | `nlopt_set_upper_bounds` (892) | `(Inf, Inf, Inf)` | `rho$upper` |
| 14 | `nlopt_set_min_objective` (922) | devfun via `func_objective` | |
| 15 | `nlopt_optimize` (988) | x0 = `theta0` = (1, 0, 1) | `getStart` |

Not set by nloptr (NLopt defaults in both R and Python): initial step
(`nlopt_set_initial_step` never called -> NLopt's default from bounds/x0), no
local optimizer, no constraints. `print_level = 0` only controls R printing;
`check_derivatives = FALSE`. nloptr loops `NLoptR_Optimize` while status is 6
(MAXTIME) up to 11 times unless `maxtime > 0` (ported).

## Findings

1. **nloptr evaluates devfun twice at x0 before NLopt starts** (phase
   `nloptr_x0`): `is.list(eval_f(x0, ...))` (R/nloptr.R:380) and `is.nloptr()`'s
   `f0 <- x$eval_f(x$x0)` (R/is.nloptr.R:93). Not counted in `feval`. R's total
   is 1 (init) + 2 + 53 + 19 (derivs) + 1 (reset) = 76 calls.
2. **deriv12 makes one more call than needed:** `optwrap` passes
   `fx = opt$value`, but nloptwrap returns `fval`, so `fx` is NULL and deriv12
   calls `fun(x)` again (1 + 2*3 + 4*3 = 19 calls for 3 parameters).
3. **The convergence warning never reaches `optinfo$warnings`.** optwrap does
   `curWarnings <<- append(...)` from its own frame, which assigns outside it.
   Checked in R with `optCtrl=list(maxeval=40)`: warning "convergence code 5 from
   nloptwrap: ..." is raised but `m@optinfo$warnings` is `list()`. Mirrored. Our
   output for that run matches R's by hand (conv 5, feval 40, lme4 code -1 and
   the max|grad| message, theta to 17 digits); not a fixture.
4. **`xtol_rel = 1e-4` (nloptr's default) shapes BOBYQA's path, not only its
   stop:** with `xtol_rel = 0` or `1e-4*(1+2^-52)` the trace first differs at call
   #32. `ftol_abs = 1e-9` and `xtol_abs = 1e-7 / 1e-9` do not change the
   sleepstudy trace at all (not binding: BOBYQA stops on its trust-region radius,
   `NLOPT_SUCCESS`), so the trace test alone does not prove those two values;
   `test_nlopt_options_as_R` checks them by value.
5. The optimizer's last evaluated point is not the returned one: NLopt returns
   its best point (call #52 of 76), then deriv12 and the reset evaluate there.
6. The traced R run is genuine: fixef, theta and the whole `optinfo` are
   `identical()` to an untraced `lmer()` (checked in the generator), and a
   re-run regenerates identical bytes (md5 of all files).

## DESIGN choices (brief did not cover; closest to R)

- **C1 result shape (D3/D10).** `LmerMod` dataclass: `fixef` (dict, X column
  name -> value), `theta`, `sigma`, `logLik` (float, no `df`/`nobs`
  attributes), `deviance`, `optinfo`, `REML`. Optimizer info stays where R keeps
  it: `m.optinfo.feval`, `m.optinfo.conv.opt`, `m.optinfo.message`,
  `m.optinfo.derivs.gradient/Hessian`, `m.optinfo.conv.lme4.messages/code`,
  `m.optinfo.warnings`, `m.optinfo.val` (nested dataclasses `OptInfo`,
  `OptConv`, `Lme4Conv`, `Derivs`, R's names). R's empty `list()` for
  `conv$lme4` = `Lme4Conv(messages=[], code=None)`; R's NULL = `None`.
- **C2 control.** `lmerControl(...)` = dataclass `LmerControl` with the fields
  the lmer path reads, R defaults; dotted R names use `_` (`boundary.tol` ->
  `boundary_tol`, `check.conv.grad` -> `check_conv_grad`), `optCtrl` keeps R's
  name and is the dict passed to nloptr. Only `optimizer="nloptwrap"`;
  others, `verbose > 0`, `start != None`, `optimizer=None` raise
  `NotImplementedError`. The `checkControl` fields are not in it (lFormula uses
  R's defaults, Track B).
- **C3 unknown `optCtrl` names are silently dropped,** as nloptr does
  (`nloptr.add.default.options` only copies known names). A typo has no effect,
  as in R. Revisit if users trip on it (a Python warning would deviate from R).
- **C4 R conditions.** `warning()` -> `warnings.warn` (UserWarning);
  `message()` -> one line on `sys.stderr` (no Python equivalent that is not a
  warning; consistent with Track A's `Rcout`/`cerr` mapping); `stop()` ->
  `RuntimeError` (check level "stop") or `ValueError`/`NotImplementedError`
  (argument errors). optwrap's `withCallingHandlers` = record with
  `catch_warnings` then re-emit.
- **C5 trace instrumentation.** `driver.TRACE` (None = off) and a module-level
  phase label set at the same points the R generator's `trace()` calls mark.
  Test-only; one `if` per devfun call.
- **C6 fixture text facts.** D8 has only f8/i4; strings (optinfo message,
  nloptr options) go in `optinfo.txt` (`key<TAB>value`, doubles `%.17g`) next to
  the manifest. Proposed for D8 below.
- **C7 status < 0 (shortcut).** Python's nlopt raises on negative status and
  drops x; R returns NLopt's x. We return the first evaluated point with the
  lowest objective (BOBYQA's best point). Never run; verify against R when a
  model ends with status < 0 (code comment `shortcut:`).
- **C8 eager `initializePtr`.** R initialises the C++ objects lazily at the
  first `pp$ptr()` / `resp$ptr()` (inside the first devfun call); we do it in
  `mkLmerDevfun` just before that call, same order, nothing in between
  (same bits: trace call #0 matches).

## Not verified (branches ported but never run against R)

- `check_boundary` with a parameter within `boundary.tol` of a bound
  (phase 7); a `restart_edge` restart (`bgrad < 0` -> second `optwrap`); the
  "gradient NA near boundaries" warning.
- `use_last_params=True`, `calc_derivs=True` forced on a singular fit,
  `checkHess` warning branches, `relTol`, gradient containing NA, check level
  "stop", nloptr's MAXTIME retry loop, any status < 0 (C7).
- `deriv12` with lower/upper bounds (lme4 never passes them on this path; not
  ported).

## Proposed doc changes (not made: files are read-only for this track)

- `tests/fixtures/README.md`: add `sleepstudy_ml_opt/` (+ `singular/`) — the
  devfun-call trace of a genuine `lmer()`; details in its own README.
- `docs/DESIGN.md` D8: allow a `optinfo.txt`-style text file for string/scalar
  facts (C6). D10: status — PyPI NLopt 2.11.0 reproduces R's 53-evaluation BOBYQA
  path bitwise, vendoring not needed so far; record C1 (`optinfo` nesting).
- `AGENTS.md` build/test: `pip install pytest numpy nlopt==2.11.0`.
- `docs/TRANSLATION_R_TO_PYTHON.md`, new pitfalls:
  - *A wrapper may call your function more often than the optimizer does.*
    nloptr evaluates `eval_f(x0)` twice before NLopt (Finding 1). Check: count
    calls of the objective in R vs Python, not only `feval`.
  - *A missing list field is NULL, silently.* `opt$value` on a list with `fval`
    is NULL and changes deriv12's call count (Finding 2). Check: when porting
    `x$name`, confirm the producer sets that name.
  - *`<<-` inside a function body does not update that function's local.*
    (Finding 3.) Check: trace the variable in R before porting the assignment.
  - *Library defaults the caller never wrote still apply.* nloptr's
    `xtol_rel = 1e-4` changes the optimizer path (Finding 4). Check: dump the
    options at the C boundary in R.
  - *Python bindings raise where the C API returns a status.* PyPI nlopt
    raises on status < 0 and loses x (C7).
  - *A package that exports a function named like a submodule shadows it.*
    `from .lmer import lmer` in `__init__` makes `lme4python.lmer` the function.

## Acceptance commands (run on this branch)

```
make test                                   # rc 0, all PASS
/tmp/lme4venv/bin/python -m pytest -q       # 50 passed
/tmp/lme4venv/bin/python -m pytest -q tests/test_lmer_sleepstudy.py -s
PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_opt_sleepstudy.R
```
