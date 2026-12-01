Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_nlmer.py` (78 tests; full suite: `/tmp/lme4venv/bin/python -m pytest -q`)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `LOGDIR=$(mktemp -d) tools/regen_fixtures.sh gen_fixture_nlmer.R` (needs R; byte-identical on re-run)

# Track N1 — nlmer(): callback C API, nlsResp / nlmerLaplace, selfStart models

Upstream lme4 2.1-0 (`/home/psoler/.local/src/lme4-2.1-0`), R 4.5.3 `stats` models.
Escalations: none.

## Results (evidence)

| what | evidence |
|---|---|
| C++: `nlsResp` (`Laplace`, `updateMu` through a C callback), external.cpp's `pwrss`/`nstepFac`/`prssUpdate`/`nlmerLaplace`, CALLDEF `nls_Create`/`nls_Laplace`/`nls_updateMu`, C API v11 | every fit below runs through it; `zig build test` (7 C tests) green in debug/safe/fast |
| R's ten selfStart models (value + gradient), operation for operation | `test_model_grid_bitwise[*]`: 10 x 200 points + edge rows (x = 0 in SSweibull: log(0); exp overflow; b3 = 1), **0 ulps**, NaN bits included; control: numpy's `exp` instead of libm changes SSlogis |
| 19 genuine `nlmer()` fits: every devfun call, in order, bitwise | `test_trace_bitwise[*]`: orange_Asym (326 calls, = lme4 tests/nlmer.R nm1), orange_Asym_xmid (778), orange_nAGQ0 (99), orange_bobyqa (465), orange_startlist (326), orange_deriv (326, Python callable), orange_na_subset, theoph_nm2..nm5 (1554 / 586 / 548 / 413), theoph_conv_nm2 (2423, tests/nlmer-conv.R), loblolly_SSasymp (398), puromycin_SSmicmen (183), co2_SSasympOff (10234; stage 1 hits Nelder_Mead's maxfun), co2_SSasympOrig (209), indometh_SSbiexp (4004), dnase_SSfpl (10301, `SSfpl(log(conc), ...)`), chickweight_SSlogis (487) |
| the fit | `test_fit_bitwise[*]`: fixef (names), beta, theta, u, b, sigma, logLik, deviance, devcomp cmp + dims (values and R's names), resp pnames / mu / wrss, optinfo (feval, val, conv, message, warnings, derivs gradient + Hessian), R's warnings in order, isNLMM — all 0 ulps / equal |
| construction state | `test_construction_bitwise[*]` (6 cases): X, Zt, Ut (the stacked `Zt %*% sparseMatrix(gl(n, 1, N))`), LamtUt, Lambdat, Lind, RZX, V, VtV, Xwts, beta0 (`qr.coef`), u0, theta; resp y, weights, offset, mu, sqrtXwt, sqrtrwt, wtres, gam |
| R's errors | `test_R_errors` (8 messages: missing / unnamed / list-without-nlpars / extra-parameter / non-scalar start, `1` in the random part, no gradient, offset of the frame's length) and `test_R_errors_traced`: nAGQ = 2 (R's "nAGQ > 1  not yet implemented ..." after the whole first stage, same calls), nAGQ = 2 with a vector term (R's "only available for ..." message), prior weights (the C++ `runtime_error` "step factor reduced below 0.001 without reducing pwrss" in R's first call) |
| verbose = 4 | `test_verbose4_text`: the core's PRSS lines byte-equal to R's (failed before the per-line flush) |
| controls | 1 ulp in a start value (diverges at call 2), a model one rounding away (`1/scal/scal` for `1/scal^2`), nAGQ 0 vs R's 1, a copied instead of aliased `rho$u0` (all four fail the trace) |
| callback errors | `test_callback_error_propagates[1, 2, 40]`: an exception in the model at its 1st (nlformula), 2nd (`nls_Create`'s updateMu, in C) and 40th (inside `nlmerLaplace`'s PRSS loop) call reaches the caller as the same Python exception; the next fit works; bad shapes -> R's "length(val) == n is not TRUE" / "dimension mismatch"; C level: a nonzero callback status -> `LME4_ERR_RUNTIME` "nonlinear model evaluation failed" |
| build modes | debug, safe, fast (final commit): `zig build test` 21/21 steps, exit 0; full pytest 2386 passed, 22 skipped in each; pyflakes: no undefined names (4 older unused-variable notes, not N1's); every module imports |

## Findings

1. **`rho$u0` is `pp$u0` itself** (and `rho$beta0` is `pp$beta0` in stage 1): R's
   `rho$u0 <- rho$pp$u0` binds the same vector that the core maps and updates in place, so
   `nlmerLaplace`'s `setU0(u0)` copies the core's current u0 onto itself: every devfun call
   starts its PRSS from the previous call's solution (a warm start), not from a fixed u0.
   Ported by passing the predictor's own buffer; control `test_control_u0_alias`.
2. `merPredD$new(Xwts = resp$sqrtXwt)`: `as.numeric()` does not copy, so pp's `Xwts` and the
   response's `sqrtXwt` are one vector. No numeric effect (only `updateXwts` reads Xwts, after
   copying into it); ported as R (same buffer).
3. `nlmer`'s "coarse" `tolPwrss = 0.001` for its first evaluation is dead: `mkdevfun`
   overwrites `rho$tolPwrss` with `control$tolPwrss` before that call.
4. nlmer's `devcomp$dims` has no `compDev` (`rho$compDev` is NULL and `c(..., compDev = NULL)`
   drops the entry); logLik = -fval/2 and deviance = fval (devCrit, not REML).
5. nlmer never calls a selfStart model's `initial` (no `getInitial` in lme4): `start` is
   required. Only the model functions are ported.
6. R's nlmer cannot use `offset`: an offset of the frame's length fails mkRespMod's
   `length(offset) == N` (N = n x s), any other length fails model.frame. `contrasts` is
   accepted and ignored (nlformula does not pass it). Prior weights make the Orange fit fail
   in R ("step factor reduced ..."): all reproduced.
7. The stage-1 Nelder_Mead of CO2/SSasympOff and DNase/SSfpl stops at maxfun 10000 (R's two
   warnings, reproduced); stage 2 converges.
8. lme4's `merPredDCreate` validation (ours, D6 A2) assumed n == N and rejected R's nlmer
   shapes (N = n s rows of X, Ut/LamtUt q x n): fixed (see Shared-structure changes).
9. Generator notes: R's nlmer reads its formula through `match.call()`, so it must be called
   with values (`do.call`), not variables (D39); a second `trace()` of the same function
   replaces the first (optwrap's entry and reset tracers are one `trace(at = c(2, k))` with a
   frame-local flag).

## DESIGN decisions taken (options + choice)

- **N1-1 Model API (D39 left the exact signature open).** The formula's middle part is a call
  `f(arg, ...)`, as in R. `f` is looked up in `models=` (a mapping name -> Python callable),
  then among R's ten selfStart models; anything else raises NotImplementedError naming both
  ways. A callable is `f(params, data) -> (value, gradient)`: `params` = dict parameter name ->
  ndarray (n), in `start`'s order; `data` = dict of the model-frame columns (the formula's
  variables other than the parameters, the frame's rows); `value` (n,), `gradient` (n, s)
  with columns in `params` order (R: the gradient's column names). Options: (a) this;
  (b) positional arguments like R's call (`f(input, Asym, ...)`); (c) the callable instead of
  the formula's middle part. Chosen (a): D39's signature, and the call in the formula still
  decides the frame's variables (NA handling) as in R.
- **N1-2 selfStart calls**: arguments matched as R's `match.call` (exact names, then
  positions; shortcut: partial names not ported), evaluated with rformula's evaluator
  (expressions such as `log(conc)` work); a gradient only when every parameter argument is a
  name, columns named by those names (R's `.actualArgs`).
- **N1-3 `nlmer(formula, data, control, start, verbose, nAGQ, subset, weights, na_action,
  offset, contrasts, devFunOnly, models)`**: R's argument order (the brief wrote
  `nlmer(formula, data, start, ...)`; keywords work either way). `start`: a dict of numbers =
  R's named vector; `{"nlpars": {...}}` = R's list; an unnamed sequence gives R's error.
- **N1-4 Errors**: R's `stopifnot`/`stop` -> ValueError with R's text; the core's
  `runtime_error` -> RuntimeError; nAGQ > 1 -> NotImplementedError("nAGQ > 1  not yet
  implemented for nlmer models") (R's text, two spaces) after R's first stage.
- **N1-5 Callback errors**: the ctypes callback never unwinds into C; it stores the Python
  exception and returns 1; the core throws `runtime_error("nonlinear model evaluation
  failed")`, the C API returns LME4_ERR_RUNTIME, and the binding re-raises the stored
  exception (the user sees their own error). R: the evaluation's error.
- **N1-6 Result**: `LmerMod` with devcomp dims NLMM = 1 (isNLMM), `beta` stored (pars[-npar]
  for nAGQ = 1), `m.u` (R's `m@u = pp$u(0)`), `m.b = pp.b(0)` (= R's getME "b", bitwise on
  every case), `m.resp` an `NlsResp` (R's fields + `pnames`; `ptr()` the core object).
- **N1-7 Module name `nlmm`** (not `nlmer`: pitfall 22).
- **N1-8 Shortcuts** (commented in code): `rankMatrix(X)` by numpy SVD with R's tolerance (as
  checkZrank); the model frame via `rformula.fixed_part` (it also builds a discarded
  model.matrix: a one-level factor variable would fail here, not in R).

## Shared-structure changes

- C API v10 -> **v11**: + `lme4_nls_Create` (callback `lme4_nlmod_fn`), `lme4_nlsResp_free`,
  `lme4_nls_Laplace`, `lme4_nls_updateMu`, `lme4_nls_wrss` (R: `lm_wrss` on the nls pointer,
  as `lme4_glm_wrss`), `lme4_nlmerLaplace`. `_capi.CAPI_VERSION = 11`.
- `lme4_merPredDCreate` validation: N = nrow(X) must be a multiple of n = nrow(V) (was:
  n == N); Ut/LamtUt are q x n; Xwts must have length N (was: unchecked). Every lmer/glmer
  input still passes (full suite); R's nlmer inputs now do too.
- `src/core/respModule.{h,cpp}`: `nlsResp` restored (callback in place of R's environment).
- `lme4python/__init__.py`: exports `nlmer`, `nlmerControl`, `NlmerControl`, `nlmodels`.
- No change to `Formula`, `ReTrms`, `LFormula`, `LmerMod`'s fields, `driver`, `modular`.
  `LmerMod` instances of nlmer fits carry an extra attribute `u` (not a field).

## Not verified

- Post-fit functions on nlmer fits (summary/print text, vcov, ranef, fitted, predict,
  simulate, profile, bootMer and R's errors for the unimplemented ones, D39 #3): Track N2.
- `nloptwrap` / `nlminbwrap` as nlmer optimizers, `optCtrl` lower/upper, `devFunOnly` with
  nAGQ = 1 (ported, not run against R); `SSgompertz`/`SSweibull` only on the grid (no fit).
- `na_action = "na.exclude"` for nlmer, partial matching of model argument names, a
  `start` with names in another order than the gradient's columns (R then mislabels: X uses
  `start`'s order, the core the gradient's; ported as R, not run).
- R's "NaNs produced" warnings from `log`/`^` inside a model (numpy is silenced; R would warn).

## Proposed doc changes

- AGENTS.md "Current slice": mention nlmer (D40).
- ROADMAP: WP-NLMM `nlmer` ✅ fit (Track N1); post-fit -> N2.

## DESIGN entry

## D40 — `DESIGN` Track N1: nlmer `DECIDED`

`nlmer(formula, data, control, start, verbose, nAGQ, subset, weights, na_action, offset,
contrasts, devFunOnly, models)` ports lme4 2.1-0 `nlmer`, `nlformula`, `mkRespMod`'s nlmer
branch, `chck1`, `mkdevfun`'s nlsResp branch, `nlmerControl` and mkMerMod's nlsResp case
(`lme4python/nlmm.py`); the C++ `nlsResp` + external.cpp `nlmerLaplace`/`prssUpdate`/
`nstepFac` are ported with R's model evaluation replaced by a callback (C API v11:
`nls_Create(..., model, env, npar)`, `nls_Laplace`, `nls_updateMu`, `nls_wrss`,
`nlmerLaplace`). R 4.5.3's ten selfStart models are ported operation for operation
(`lme4python/nlmodels.py`). Bitwise vs genuine R (tests/test_nlmer.py, fixtures nlmer/):
the ten models on a grid, 19 fits (every devfun call, fit, devcomp, optinfo, warnings;
Orange, Theoph = lme4's own nlmer tests, Loblolly, Puromycin, CO2, Indometh, DNase,
ChickWeight, a deriv() model, NA + subset), construction state, 11 R errors, verbose text.
- **N1-1** model = the formula's call `f(...)`: an R selfStart model, or `models={"f": fn}`
  with `fn(params, data) -> (value, gradient)` (params: name -> ndarray in `start` order;
  data: the model frame's columns; gradient (n, s) in params order).
- **N1-2** selfStart arguments matched by exact name then position (no partial matching);
  gradient only for name arguments, columns named by them (R's `.actualArgs`).
- **N1-3** R's argument order; `start` dict of numbers = named vector, `{"nlpars": ...}` = list.
- **N1-4** stopifnot/stop -> ValueError (R's text), core runtime_error -> RuntimeError,
  nAGQ > 1 -> NotImplementedError (R's text) after R's first stage.
- **N1-5** callback errors: the callback stores the exception and returns 1; the core throws,
  the C API returns LME4_ERR_RUNTIME, the binding re-raises the stored exception.
- **N1-6** result: LmerMod (dims NLMM = 1), `beta`, `u` (= m@u), `b` = pp.b(0), `resp` an
  `NlsResp`. **N1-7** module `nlmm` (pitfall 22). **N1-8** shortcuts: rankMatrix by numpy
  SVD; model frame via rformula.fixed_part.
- `rho$u0` is the predictor's own u0 (R aliases it): every devfun call warm-starts PRSS.
- merPredDCreate's validation accepts N = n s (nlmer's stacked X).

## Pitfalls

143. **A `.Call` argument can be the callee's own buffer.** nlmer's `rho$u0 <- rho$pp$u0`
     binds the vector the C++ maps and updates; `nlmerLaplace`'s `setU0(u0)` is then a copy
     onto itself, so each devfun call starts from the previous call's u (a warm start).
     **Check:** copy the vector in the port; the devfun trace must diverge (it does).
144. **A setting for a "first, coarse" pass can be overwritten before the pass.** nlmer
     sets `tolPwrss = 0.001` for its initial evaluation, but `mkdevfun` resets it to
     `control$tolPwrss` first. **Check:** read the callee for assignments to the same field.
145. **`c(name = NULL)` drops the entry.** nlmer's `devcomp$dims` has no `compDev`.
     **Check:** compare `names()` of R's vectors, not only values.
146. **A selfStart gradient is named by the actual arguments, and exists only for names.**
     `SSlogis(age, A, B, C)` has gradient columns `A B C`; `SSlogis(age, Asym, xmid, 2*scal)`
     has no gradient (nlmer then stops). **Check:** `colnames(attr(f(...), "gradient"))`.
147. **One ulp of input can vanish for a few calls.** A 1-ulp start perturbation first shows
     at nlmer's 3rd devfun call (PRSS converges to the same point twice). Controls must ask
     "does some call differ", not "does call 0 differ".
148. **`trace()` on a function twice replaces the first tracer.** Put both positions in one
     `trace(at = c(i, j))` and tell them apart with a frame-local flag.
149. **printf output to a pipe is block-buffered.** R's Rprintf is visible at once; a port's
     printf captured on fd 1 lost its tail until flushed per line.

## ROADMAP status

- WP-NLMM `nlmer` (fit): ✅ Track N1 — nlmer/nlformula/nlmerControl, nAGQ 0/1, nAGQ > 1 R's
  error, Nelder_Mead/bobyqa, ten selfStart models + Python callables, bitwise vs R.
- WP-NLMM nlmer post-fit (summary/print, vcov, ranef, predict, simulate, R's errors for
  unimplemented features): ⬜ Track N2.
