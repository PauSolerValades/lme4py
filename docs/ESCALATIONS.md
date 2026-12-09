# ESCALATIONS — decisions waiting for the owner

Workers stop on items that need a human (docs/tracks/COMMON.md, "Escalation") and
file them here via the orchestrator. Each entry: status, the worker's full file,
and the orchestrator's recommendation. Nothing here blocks other work unless noted.

## E1 — p = 0 models (`y ~ 0 + (1|g)`): uninitialized `ldRX2` in R's own lme4 `DECIDED: fixed + report upstream`

- **Owner: fix in our core and report upstream.** `predModule.h`: default member
  initializers `d_CcNumer = 0., d_ldL2 = 0., d_ldRX2 = 0.` (change log entry); p = 0 models
  now fit (trace/fit bitwise R; ldRX2 = 0, REMLcrit = ML deviance). Issue ready to file:
  `docs/upstream/lme4-issue-ldRX2-uninitialized.md` (R repro: REMLcrit = -8.4e+298).

- **Confirmed by the orchestrator** (owner asked): `d_ldRX2` (predModule.h:39) is never
  initialized; its only assignment (predModule.cpp:322) is inside `if (d_p > 0)` (:308).
  Reading it is undefined behaviour. Five fits of `lmer(Reaction ~ 0 + (1|Subject),
  sleepstudy, REML=FALSE)` in one R session gave ldRX2 = 4.6e-246, 3.4e-313, 6.98e+300,
  2.5e-265, 4.2e-309 (deviance identical): heap leftovers. Fresh processes repeat
  4.6e-246 (same heap layout).

- From: Track I (WP-FIX), full text `docs/tracks/ESCALATION_I.md`.
- Finding: lme4 2.0-6 never initializes `merPredD::d_ldRX2` when there are no fixed
  effects; R reports memory garbage (`5.4e-312`, `5.2e-310` in two runs), and so would
  our port. Fit, trace, theta, sigma, logLik are unaffected and match R bitwise.
- Current state: p = 0 raises `NotImplementedError` (safe).
- Options: (1) keep raising; (2) initialize `d_ldRX2 = 0` in the C++ core (one line,
  deviates from upstream source, removes undefined behaviour); (3) set 0 in the
  Python glue only.
- Worker's recommendation: (2), and report the bug upstream.
- Orchestrator: agree with (2). It is the mathematically right value
  (log det of a 0x0 matrix) and equals R whenever R's garbage is negligible, as
  observed. Needs your OK because it changes the C core.

## E2 — `subset=` with integer indices: R (1-based) or Python (0-based)? `DECIDED: Python 0-based`

- **Owner: Python 0-based, numpy semantics** (order and repeats kept, negative = from
  the end; index k behaves as R's row k + 1, names `1.1` for repeats). Implemented,
  `tests/test_subset_indices.py` (bitwise vs R's equivalent 1-based calls + control).
  R expression strings giving numbers stay unsupported (they would be R's 1-based).

- From: Track K (WP-DATA), full text `docs/tracks/ESCALATION_K.md` §1.
- Either convention silently fits different rows for someone (R scripts ported
  verbatim vs Python users).
- Current state (safe): only boolean masks or an R expression string (`"Days > 0"`)
  are accepted; integer arrays raise with a message showing how to build a mask.
- Options: (A) numpy semantics; (B) R semantics; (C) masks only (current).
- Worker and orchestrator: keep (C); add (A) later only if users ask, documented
  as a deviation from R.

## E3 — names on `fitted()`/`residuals()` (would reverse D11 E2) `DECIDED: keep ndarray`

- **Owner: keep (A)**: plain `ndarray`, names on the model (`m.row_names`, `na_action(m)`).

- From: Track K, `docs/tracks/ESCALATION_K.md` §2.
- R returns named vectors (frame row names; with `na.exclude`, omitted rows
  inserted). We return a plain `ndarray` (D11 E2); names are on the model
  (`m.row_names`, `na_action(m)`), tested against R on 12 fits.
- Options: (A) keep ndarray + names on the model (current); (B) dict name -> value
  for all accessors; (C) ndarray subclass with `.names`; (D) `names=True` keyword.
- Worker and orchestrator: (A), optionally a `rownames(m)` helper. Only choose (B)
  if you want R's named vectors everywhere (then all accessors in one wave).

## E4 — make the unused R-RNG shim abort if ever called? `DECIDED: tripwire`

- **Owner: error out** (a Python RNG would match neither R nor anything else). The shim
  now aborts with a message; `make test-metis-rng` checks it fires (child process) and
  fails if it does not (control run).

- From: Track R, `docs/tracks/ESCALATION_R.md`. Its main question is **resolved**:
  the premise (R's METIS reads R's RNG) was false; METIS uses GKlib's own seeded
  MT, our METIS orderings equal R's bitwise; D4 and the shim comment corrected (A).
- Remaining option C: make `src/compat/R_ext/Random.h`'s `unif_rand` abort, so a
  future SuiteSparse that starts calling it crashes loudly instead of silently
  differing from R. Changes build behaviour; bits today unchanged.
- Orchestrator: optional; `make test-metis-rng` already catches an ordering change.

## E5 — CHOLMOD error handler (R installs one; we don't) `DONE (Track V)`

- Implemented: handler with R's text (`CHOLMOD warning '...' at file 'Cholesky/...', line n`),
  C API v7 warning channel -> `warnings.warn`, CHOLMOD failures -> `LME4_ERR_RUNTIME`
  (exception, no crash); `make test-cholmod-handler`; strict-xfail parity test now passes.

- From: Track U, full text `docs/tracks/ESCALATION_U.md`.
- Numbers are identical either way. Differences: (1) at numerically degenerate
  theta R emits `CHOLMOD warning 'not positive definite' ...` twice per devfun
  call, we are silent (test kept as strict xfail); (2) on CHOLMOD out-of-memory R
  raises an R error, our core would **segfault** the Python process (not reproduced).
- Options: (A) leave and document; (B) install a handler in the core + a C API
  warning channel (`lme4_last_warning()`, version bump) so warnings reach Python
  with R's text and errors become exceptions.
- Worker and orchestrator: (B). It is a C core / C API change, hence yours.

## E6 — BLAS for distributed wheels: bit-for-bit only with this machine's OpenBLAS binary `DECIDED: A`

- **Owner: (A)**, as numpy/scipy do. The cause is known and demonstrable (different
  compiled builds of the same OpenBLAS kernels, FMA vs not; per-CPU kernel dispatch).
  Rules: dev builds (conda OpenBLAS) stay bitwise vs R; installed-wheel tests use a
  tolerance **only** for BLAS-dependent results (large models, nlminb), set from Track X's
  measured per-test differences with a stated margin, documented next to the tests;
  everything else stays bitwise in wheels too.

- From: Track X (packaging). scipy-openblas32 (any 0.3.33/0.3.34 build) changes last bits of
  large models (supernodal CHOLMOD) and of nlminb (PORT calls BLAS ddot): different builds of
  the same SkylakeX kernels (FMA vs not); OpenBLAS also selects kernels per CPU at run time,
  so R itself differs across CPUs.
- Options: (A) scipy-openblas32 in wheels + documented tight tolerance for BLAS-dependent
  results when testing installed wheels; dev builds keep conda OpenBLAS and stay bitwise vs R.
  (B) bundle conda-forge's OpenBLAS 0.3.33 binary (+ gfortran runtime): bitwise only on CPUs
  choosing the same kernels. (C) reference BLAS compiled by Zig: identical on all CPUs, never
  R's bits, slower.
- Orchestrator: (A).


## E7 — GLMM profile/confint overwrite the fit's Lambdat in R (Track Z1) `DECIDED: A` (owner, 2026-11-30)

R's `devfun2()` GLMM branch builds the profile's merPredD on the fit's own
`Lambdat` (`getME(object, "Lambdat")` is not copied), so after `profile(m)` /
`confint(m)` / `getME(m, "devfun")` the fit's live `pp` holds the last theta tried
(`ranef(m)` returns zeros). **A: keep the copy** (as D9): every value profile/
confint/bootMer return is R's bitwise; later calls on `m` stay correct, unlike R.
Reported upstream: `docs/upstream/lme4-issue-glmm-profile-lambdat.md`.

## E8 — Ship lme4's `GQN` table for `GQdk` (Track Z2) `DECIDED: A` (owner, 2026-11-30)

Ship it (~0.6 MB compressed), full `GQdk` parity. Preferred, if stable: generate
the table at build time (Zig comptime/build step) instead of shipping data —
only if the generated table is **bitwise** R's `GQN`; otherwise ship the data file.

## E9 — lmList on wheels (scipy-openblas32) (Track Z2) `DECIDED: A` (owner, 2026-11-30)

Extend E6 A: measured tolerances (>= 10x the observed maxima) for the
BLAS-dependent lmList tests on wheels only; dev builds stay bitwise.

## E10 — glmer with R-closure links: cloglog, sqrt, 1/mu^2 (Track P1) `DECIDED: A` (owner, 2026-12-02)

R 2.1-0 fits `binomial("cloglog")`, `poisson("sqrt")` and `inverse.gaussian`
(`1/mu^2`); lme4 evaluates those links through **R closures** in the family object,
which our C core refuses ("link not supported", D30).
**A: family/link callbacks in the C API**, the same mechanism as D39's nlmer
callback (chosen by the owner). The long-run alternative (templates over the model,
callbacks only for user-supplied families) is written up in `docs/C_API_ABI.md` §5.
Rejected now: B (extra C++ link classes: smaller, but not R's path and only the
named links), C (keep refusing). Evidence:
`tools/gen_fixture_p1.R` section 2, `tests/test_p1_predict.py::test_closure_links_escalated`.
Post-fit `predict(type="response")`/`simulate` for those links already work (P1).

## E11 — Error taxonomy: our port flattened lme4's three error classes (Track Q1) `DECIDED: mirror R` (owner, 2026-12-02)

lme4 2.1-0 `src/*.cpp` signals errors with `Rcpp::stop` (1 site, `Rcpp::exception`),
`throw std::invalid_argument` (6) and `throw std::runtime_error` (6); it has no
`Rf_error`. Only the `std::runtime_error` class is *retryable*: `profilePhi`'s two
`catch (std::runtime_error&)` (external.cpp:432, 457) rely on exactly that split, and
`vcov`/optimizer paths rely on `invalid_argument` reaching the caller as an argument
error. Our port converted all of them to `std::runtime_error` (17 sites; the change is
stated at the top of `src/core/predModule.cpp`), so fatal errors are swallowed by
`profilePhi` and the fit continues to NaN where R stops (Dyestuff / inverse.gaussian).
**Decision: mirror R's taxonomy** — a distinct `RcppStopped : std::exception` for the
`Rcpp::stop` site, `std::invalid_argument` kept where upstream uses it,
`std::runtime_error` only where upstream's retryable cases are. `guard()` keeps mapping
`invalid_argument -> LME4_ERR_ARGUMENT` (Python `ValueError`) and every other
`std::exception -> LME4_ERR_RUNTIME` (Python `RuntimeError`), so callers see the
documented classes; only the propagation changes, to match R. Tests required: the fatal
case raises the right Python class with R's message (no swallowing), the retryable case
still retries, and the status-class map is asserted at the C boundary.

Corollary (owner, 2026-12-02, pre-release): **user-input** refusals ("link/family
not supported", unknown family in `glmer()`) raise `ValueError` (`std::invalid_argument`
in the core, `LME4_ERR_ARGUMENT` at the C boundary) — they are the caller's mistake,
not a runtime failure. Only a failing *user callback* (`family callback 'x' failed`,
`nonlinear model evaluation failed`) stays `RError` -> `RuntimeError`.
