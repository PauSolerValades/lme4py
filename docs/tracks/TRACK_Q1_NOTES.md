Tests: `zig build && zig build test && /tmp/lme4venv/bin/python -m pytest -q tests/test_q1_links.py tests/test_p1_predict.py` (full suite: `/tmp/lme4venv/bin/python -m pytest -q`)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_q1.R && Rscript --vanilla tools/gen_fixture_q1_links.R` (byte-identical on re-run)

# Track Q1 notes — E10 = A: family/link callbacks (cloglog, sqrt, 1/mu^2 fit)

## E11 (owner decision on ESCALATION_Q1): R's error taxonomy, implemented

Inventory (grep of lme4 2.1-0 `src/*.{cpp,h}` vs ours, external.cpp sites in `src/capi`):
upstream has 1 `Rcpp::stop`, 23 `throw ... invalid_argument`, 12 `throw ... runtime_error`, no
`Rf_error`. Every upstream `invalid_argument` and `runtime_error` site already had the same class
here (the only upstream `invalid_argument` without a counterpart is predModule.cpp:37, an R SEXP
type check; E11's "6 vs 4" count did not match the grep, and no flattened `invalid_argument` was
found). The flattened sites were the fatal ones:
- `Rcpp::stop("Downdated VtV is not positive definite")` (predModule) -> `lme4::RcppStopped`;
- R-level errors that longjmp in R, ported as `runtime_error`: Matrix's CHOLMOD handler
  (`chm_check`), a NULL `cholmod_solve` result (upstream dereferences it), the nlmer model call,
  and (Track Q1) a failing / missing family closure, base `glmDist::aic`/`hasFreeDispersion`
  -> `lme4::RError`.
Both types live in `src/core/errors.h` and derive from `std::exception`, not `runtime_error`, so
`profilePhi`'s `catch (std::runtime_error&)` retries exactly what R retries. `guard()` unchanged.
The "changes from upstream" header of predModule.cpp, respModule.cpp, lme4CholmodDecomposition.h,
glmFamily.{h,cpp} and lme4_capi.cpp now say so.

Tests (tests/test_q1_links.py), each with a control run by editing the source, rebuilding, running,
restoring from a copy:
- (a) `test_R_errors[dyestuff_invgauss_error]`: `type(e) is RuntimeError`, message R's "Downdated
  VtV is not positive definite" (was an xfail). Control: that throw retyped `std::runtime_error`
  -> profilePhi swallows it and the fit fails later with `ValueError: all(x0 >= lower) is not
  TRUE` (test fails).
- (b) `test_retryable_pirls_failure_still_retries`: cake / inverse.gaussian, R retries 18 PIRLS
  runs (fact `pirls_retried`, from R's verbose text), 9 devfun calls return 1e10, the fit
  succeeds; ours: same counts, devfun trace and fixef bitwise. Control: pwrssUpdate's three
  `runtime_error`s retyped `RcppStopped` -> `RuntimeError: PIRLS loop resulted in NaN value`.
- (c) `test_status_classes_at_the_C_boundary`: direct C calls; `glmFamily_theta` on binomial and
  `glm_setOffset` with a wrong length -> -1 / `ValueError`; `pwrssUpdate` with maxit 0
  (`runtime_error`), `updateDecomp` after zero weights (`RcppStopped`), a missing link closure
  (`RError`) -> -2 / `RuntimeError`; exact messages. Control: the theta accessor's
  `invalid_argument` retyped `runtime_error` -> status -2, test fails.
- Closure side, as before: a closure failing inside the dispersion loop stops after 40 calls
  (control: 43 when retyped `runtime_error`).

## Results (evidence)

All acceptance commands, in **debug, safe and fast** (`zig build -Doptimize=<m> && zig build test
-Doptimize=<m> && pytest -q`): `zig build test` exit 0 (all 7 C tests), pytest
**2642 passed, 22 skipped** each (after E11; baseline before Q1: 2562 passed, 22 skipped).
`pyflakes lme4python/`: no undefined names; every module imports.

1. **Fits** (`tests/test_q1_links.py`, fixtures `tests/fixtures/q1/<case>`, generator
   `tools/gen_fixture_q1.R`, genuine `glmer()` calls typed as a user types them, traced with
   gen_fixture_glmer.R's recorder; traced fit `identical()` to an untraced one). For each of the
   8 cases, bitwise: every devfun call (phase, par, value), fixef, theta, beta, u, mu, logLik,
   deviance, sigma, resDev, aic, phi, pwrss, vcov, devcomp dims, optinfo (feval, val, optimizer,
   message), AIC, fitted, residuals (deviance/pearson/response), ranef; `summary` and `print`
   text byte-exact (minus H6's Data/Weights/Offset lines); R's warnings (list, in order) and
   messages; the whole `verbose = 3` text (optimizer + PIRLS lines; md5 + line count) and the
   number of PIRLS step-halvings:

   | case | link closures used by the C++ | devfun calls | step-halvings | R warnings |
   |---|---|---|---|---|
   | cbpp_cloglog_nAGQ0 / _nAGQ1 / _nAGQ2 | cloglog: linkfun | 21 / 273 / 274 | 0 | 0 |
   | grouseticks_sqrt_wt (offset + weights) | sqrt: all three | 201 | 0 | 0 |
   | sleepstudy_invgauss `(Days|Subject)` | 1/mu^2: all three | 343 | 0 | 0 (1 message: singular) |
   | sleepstudy_cloglog_halving (`Reaction > 300`) | cloglog | 538 | 1 | 0 |
   | cbpp_sqrt_halving (`incidence`, `offset(log(size))`) | sqrt | 244 | 994 | 0 |
   | cake_invgauss_halving | 1/mu^2 | 271 | 18 | 160 x "NaNs produced" |

   Step-halving cases were found by scanning `verbose = 3` output of 30 candidate fits in R.
   R errors: `cbpp ... + offset(log(size))`, cloglog: "(maxstephalfit) PIRLS step-halvings failed
   to reduce deviance in pwrssUpdate"; Dyestuff / inverse.gaussian: "Downdated VtV is not
   positive definite" — ours raises `RuntimeError` with the same text (E11).
   The three P1 fits (`tests/fixtures/p1/errors`): fixef/theta bitwise
   (`test_p1_predict.py::test_closure_links_fit_as_R`).
2. **The five callbacks on grids** (`tests/fixtures/q1/links`, `tools/gen_fixture_q1_links.R`:
   R's own closures of genuine family objects; 12k–16k points per link op incl. edges and
   off-domain values; 6k for dev.resids): 0 differing bits for linkfun/linkinv/mu.eta of
   cloglog, sqrt, 1/mu^2 and variance/dev.resids of binomial, poisson, inverse.gaussian, in
   Python and through the C entry points (`glmFamily_link/linkInv/muEta`; variance/devResid via
   a family with no C++ class). No Python-only warnings.
3. **Controls**: algebraic variants differ on the grid (`log1p` form of cloglog's linkfun: 1313
   points; `eta*sqrt(eta)` for `eta^1.5`: 2474; `mu*mu*mu`: 2986; numpy exp in cloglog mu.eta:
   893). One ulp in sqrt's mu.eta, or in cloglog's linkfun, breaks the devfun trace; 1/mu^2
   linkinv without the NaN path breaks cake. A link R's `make.link` does not know raises R's
   "‘foo’ link not recognised"; the C core still refuses an unknown link without callbacks
   ("link 'loglog' not supported").
4. **Callback errors**: an exception in a closure (linkinv, mu.eta) is re-raised with its type and
   message, and the next fit is bitwise again; a failure on the 40th mu.eta call, inside the
   initial `glmerLaplace`'s dispersion loop, stops the fit after exactly 40 calls (control: with
   the core's closure error as a `std::runtime_error`, profilePhi swallowed it: 43 calls); a
   wrong-shape result is an error.

## Findings

- **R closure errors are not C++ exceptions.** In R an error in a family closure longjmps past
  every C++ `catch`; `profilePhi` (external.cpp) catches `std::runtime_error` around PIRLS. So
  the core's callback failure is `lme4::RError` (not `runtime_error`). The same reasoning
  exposed ESCALATION_Q1 -> E11 (above).
- **NaN signs are observable.** cake's step-halvings evaluate `1/sqrt(eta)` at `eta < 0`; the
  verbose text prints `pdev=-nan`, so the sign bit of the closure's NaN shows. R: `sqrt(-1)`,
  `(-2)^1.5` give `0xfff8...` (x86 default NaN from C), `log(-1)` gives `R_NaN` = `0x7ff8...`.
- **R's `^` is `R_pow`**: `x^2` is `x*x`, other finite powers libm `pow` (checked on the grid: not
  `powl`), with R's own non-finite rules (`(-Inf)^1.5` is NaN; Python's `math.pow` gives `inf`,
  and raises on overflow where `pow` returns ±Inf).
- **R 4.5.3's cloglog linkfun is `log(-log(1 - mu))`**, not the `log1p` form (1313 grid points
  differ).
- **`glmResp$ptr()` calls `glm_updateMu(Ptr, eta - offset)`** right after `glm_Create`
  (AllClass.R). Unobservable with C++ links (the next updateMu overwrites it), but it is one
  closure call (and can warn) with closure links; now ported (`_mk_glm_resp`).
- **Y1's port had dropped `pwrssUpdate`'s verbose prints** (verbose > 2 / > 10). Restored in
  `lme4_capi.cpp` (`std::cout`, same ostream formatting as `Rcpp::Rcout`); the whole verbose = 3
  text is now byte-equal to R's for all 8 cases.
- `aic` is reachable from the fitting path (`glmResp::Laplace` -> `aic()`), but through the
  closure only for families with no C++ class; glmer accepts only C++ families, so no aic
  callback (DESIGN Q1-3).
- Cost: the 1/mu^2 fits call mu.eta ~200k times (dispersion loop); with libm `pow` mapped over
  the vector they take ~11 s here (16 s with a per-element R_pow).

## DESIGN decisions taken (options + choice)

- **Q1-1 C API shape.** (a) one callback with an op code; (b) a struct of five typed function
  pointers + `env`, passed by pointer to both `*_Create` (NULL = none). Chose (b): mirrors R's
  family list (one closure per operation), and `lme4_glm_Create` needs it too because
  `glmResp` builds its own `glmFamily` (R: `glmResp(List fam, ...)`).
- **Q1-2 respModule pass-through (outside the brief's file grant).** `glmResp`'s constructor
  gained `const glm::closures& cl = glm::closures()`, passed to `d_fam` — R passes the family
  list there; the alternatives (a thread-local "pending closures", or swapping `d_fam` after
  construction from the C API) were hidden state. Plumbing only; no core logic changed.
- **Q1-3 No aic / dispersion callback**; base `glmDist::aic()`/`hasFreeDispersion()` throw
  `RError` (where R would evaluate R code).
- **Q1-7 E11 types.** Two fatal types, not one: `RcppStopped` (upstream `Rcpp::stop`, as the
  owner named it) and `RError` (an R-level error: CHOLMOD handler, closures, nlmer model, NULL
  solve). Same propagation; the name says which upstream mechanism the site mirrors.
- **Q1-4 Accepting names.** A link/family name with no C++ class is accepted only when callbacks
  are given (R: always, from the list); without, construction fails as before.
- **Q1-5 Where the closures live.** `glmer.LINK_CLOSURES` / `DIST_CLOSURES` /
  `family_closures(family, link)`; `_capi` looks them up by name (lazy import) so every
  `glmRespPtr`/`glmFamilyPtr` gets R's closures, like R's family object; `glmFamilyPtr(...,
  closures=)` overrides (a user's family list). A stored closure exception is re-raised even
  when the C call returned 0 (R: a closure error always stops).
- **Q1-6** `as_family`: a link `make.link` does not know -> R's "‘foo’ link not recognised".
  R's `family()` also accepts any other make.link link (e.g. `poisson("logit")`); those stay
  refused by D31's okLinks gate (shortcut, comment in code).

## Not verified

- `glmer.nb(..., link = "sqrt")` (MASS's negative.binomial with the sqrt link now gets the
  closure, untested against R); `predict`/`simulate`/`profile`/`bootMer` on closure-link fits
  (they reuse P1's `glmer.linkinv`, tested by P1, but not on these fits); the installed wheel
  (`tools/test_installed.sh`) was not run.
- `NA_real_` payloads through the closures (dropped from the grid; PIRLS never produces one).

## Changed outside new files

- E11 (owner-approved): new `src/core/errors.h`; `src/core/predModule.cpp`,
  `src/core/respModule.cpp`, `src/core/lme4CholmodDecomposition.h` (exception types + headers).
- `src/core/glmFamily.{h,cpp}` (granted), `src/lme4_capi.h`, `src/capi/lme4_capi.cpp`,
  `lme4python/_capi.py` (granted), **`src/core/respModule.{h,cpp}`** (Q1-2, 3 lines),
  `lme4python/glmer.py` (closures, `_rexp` in P1's `linkinv` — math.exp raised OverflowError for
  eta > 709 where R gives Inf —, ptr() updateMu, make.link message).
- `tests/test_p1_predict.py::test_closure_links_escalated` (asserted the refusal) replaced by
  `test_closure_links_fit_as_R` (asserts R's fixef/theta bitwise): the brief makes these fit.

## Shared-structure changes

- C API v12: `lme4_glm_Create(family, link, theta, fns, ...)`, `lme4_glmFamily_Create(family,
  link, theta, fns, out)`; new `lme4_link_fn`, `lme4_dist_fn`, `lme4_family_fns`. Readers:
  `_capi.py` only.
- C++: `glm::glmLink`/`glmDist` and every subclass take `const closures&`; `glmFamily(family,
  link, theta, closures = {})`; `glmResp(..., n, closures = {})`. Readers: the C API.
- `_capi.glmRespPtr` / `glmFamilyPtr` carry `_fns` and route every C call through `_run`
  (re-raising closure exceptions); `glmFamilyPtr` gained `closures=` and `devResid(y, mu, wt)`;
  `glmerLaplace`/`glmerAGQ` call `resp._run` (`resp` must be a `glmRespPtr`, as it always was).
  Readers: glmer.py, glmernb.py, tests.
- `glmer._mk_glm_resp` makes one more core call (`updateMu(eta - offset)`), as R.
- E11: CHOLMOD errors, closure failures and the nlmer model failure are no longer
  `std::runtime_error` in C++ (still `LME4_ERR_RUNTIME` / Python `RuntimeError`); any C++ code
  catching `std::runtime_error` (today only profilePhi) no longer sees them.

## Proposed doc changes

- `docs/C_API_ABI.md`: §2 "as of `LME4_CAPI_VERSION` 12"; §3 row "12 | `lme4_family_fns` on
  `glm_Create`/`glmFamily_Create` (`lme4_link_fn`, `lme4_dist_fn`) | E10 = A: R's family closures";
  §4.2: the callback-failure exception must not be a `std::runtime_error` (profilePhi).
- `docs/ROADMAP.md` row 19: "E10 open" -> "E10 done (Track Q1)"; ESCALATION_P1 item 1 resolved;
  E11 done (Track Q1).
- `docs/ESCALATIONS.md` E11: the "6 / 4 invalid_argument" count does not match the source
  (23 upstream, all kept; see the E11 section of these notes).
- AGENTS.md "Current slice"/status: glmer links now include sqrt and 1/mu^2 (R closures).

## DESIGN entry

## D43 — `DESIGN` Track Q1: family/link callbacks (E10 = A) `DECIDED`

lme4's C++ calls the family list's R closures for every operation it has no C++ class for
(`glmFamily.cpp` base `glmLink`/`glmDist`: cloglog's linkfun, the sqrt and 1/mu^2 links). C API
v12 passes them as callbacks: `lme4_family_fns {linkfun, linkinv, mu_eta, variance (lme4_link_fn),
dev_resids (lme4_dist_fn), env}` on `lme4_glm_Create`/`lme4_glmFamily_Create` (NULL = none); the
C++ classes keep their methods, the base methods call the callbacks. Python supplies ports of R
4.5.3's `make.link()`/`family()` closures (`glmer.LINK_CLOSURES`, `DIST_CLOSURES`; libm per
element where R calls log/exp/pow, R_pow's rules, R's NaN signs). Bitwise vs genuine R 2.1-0
(tests/test_q1_links.py; fixtures q1/: 8 fits incl. nAGQ 0/1/2, offset + weights, one PIRLS
step-halving case per link; every devfun call, fit, summary/print, warnings, verbose = 3 text;
grids of the five closures).
- **Q1-1** one struct of five typed callbacks + env (R's list), on both `*_Create` (`glmResp`
  builds its own `glmFamily`; `glmResp`'s constructor passes the closures through, as R's list).
- **Q1-2** a name with no C++ class needs callbacks; no aic/dispersion callback (reachable only
  for non-C++ families, which glmer does not accept).
- **Q1-3** a callback failure is `lme4::RError` (a `std::exception`), not a `runtime_error`: R's
  closure error longjmps past `profilePhi`'s `catch (std::runtime_error&)`; Python re-raises the
  closure's own exception (N1-5), also if the C call returned 0.
- **Q1-4** `glmResp$ptr()`'s `glm_updateMu(eta - offset)` is ported; `pwrssUpdate`'s verbose
  prints are restored.
- **Q1-5** an unknown link raises R's "‘foo’ link not recognised"; other make.link links outside a
  family's okLinks stay refused (D31).
- **Q1-6 (E11)** lme4's error classes are kept: upstream `invalid_argument` / `runtime_error`
  sites unchanged; `Rcpp::stop` -> `lme4::RcppStopped`, R-level errors (CHOLMOD handler, family
  closures, nlmer model, NULL solve) -> `lme4::RError` (src/core/errors.h; `std::exception`,
  not `runtime_error`), so only R's retryable class is retried by profilePhi. C boundary:
  invalid_argument -> -1 (ValueError), everything else -> -2 (RuntimeError), pinned by a test.

## Pitfalls

163. **An R error is not a C++ exception.** `Rcpp::stop` throws `Rcpp::exception` (a
     `std::exception`, not a `std::runtime_error`), and an error inside an R closure longjmps past
     every C++ `catch`. Porting either as `std::runtime_error` lets lme4's `profilePhi`
     (`catch (std::runtime_error&)`) swallow it (Dyestuff / inverse.gaussian went on to NaN).
     Keep the upstream exception class per site (E11). **Check:** a callback failing inside the
     dispersion loop must stop the fit after the failing call (Q1: 40 calls, not 43); the
     fatal case raises R's message; a retryable PIRLS failure is still retried.
164. **NaN's sign bit is printed.** C's `sqrt(-1)` and `pow(-2, 1.5)` give `0xfff8...` ("-nan" in
     an ostream), R's `log(-1)` gives `R_NaN` `0x7ff8...` ("nan"); Python's `math.nan` is
     `0x7ff8...`. A verbose trace through a NaN step then differs. **Check:** off-domain inputs on
     the closure grid, compared bitwise.
165. **R's `x^y` is `R_pow`, not `math.pow`.** `x^2` is `x*x`; other finite cases are libm `pow`;
     `(-Inf)^1.5` is NaN (Python: inf); overflow is ±Inf (Python raises). **Check:** a grid with
     ±Inf, huge and negative bases.
166. **A paraphrase of an R formula is not the formula.** cloglog's linkfun in R 4.5.3 is
     `log(-log(1 - mu))`, not `log(-log1p(-mu))` (1313 of 12007 grid points differ). Print the
     closure (`binomial("cloglog")$linkfun`) before porting it.
167. **`capture.output(f())` also prints f's value.** It auto-prints a visible result (15 extra
     lines of `print(m)`); assign inside: `capture.output(m <- f())`.
168. **A reference class's lazy `ptr()` can make a hidden core call.** `glmResp$ptr()` runs
     `glm_updateMu(Ptr, eta - offset)` after `glm_Create`: invisible with C++ links, one closure
     call (and possible warning) with R-closure links.

## ROADMAP status

- E10 = A (closure links) **done**: cloglog, sqrt, 1/mu^2 fit bitwise vs R 2.1-0 (C API v12);
  ESCALATION_P1 item 1 resolved.
- E11 (error taxonomy = R's) **done**: errors.h, fatal / retryable / argument classes tested at
  the fit level and at the C boundary, each with a control.
