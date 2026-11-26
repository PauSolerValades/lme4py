# Track A notes — lme4 2.0-6 C++ core behind the C interface

> Integrated into DESIGN D6 after merge. Kept as the track's original record;
> the DESIGN entries are authoritative.

Status (2026-11-26, branch `track-a`): **acceptance holds.** All quantities match R
at **0 ulps** (bit-identical); see A1. Entries marked `DESIGN` are decisions the
brief did not cover, taken as close to R as possible; owner may revisit.

## A1 — Result and evidence

Ported: `src/core/predModule.{h,cpp}` (`merPredD`), `src/core/respModule.{h,cpp}`
(`lmResp`, `lmerResp`), `lmer_dev` + the C API in `src/capi/lme4_capi.cpp`.
Each ported file starts with its change log vs upstream; `diff` against the
2.0-6 tarball shows only those changes. `make core` -> `build/liblme4core.a`
(core + capi; link with `build/libsuitesparse.a` and `$(BLAS_LIBS)`).

`make test-sleepstudy-deviance` (also in `make test`), C API only, own copies of
`init_pp_*`/`init_resp_*`, call order `merPredDCreate`, `lmer_Create`,
`lmer_setREML` (AllClass.R), then `lmer_Deviance(theta_t0)`, `(theta_hat)`:

| quantity | t0 | hat |
|---|---|---|
| deviance | 1784.6422961924472, 0 ulps | 1751.9393444889909, 0 ulps |
| ldL2 | 126.3955756152989, 0 ulps | 73.902051292746648, 0 ulps |
| LamtUt buffer (x bitwise, i, p) | identical | identical |
| fixef = beta(1) | — | 251.40510484848565 / 10.467285959595767, 0 ulps both |

So no tolerance question arises: the port is bit-identical to R on this slice.
Control: `build/tests/test_sleepstudy_deviance tests/fixtures/sleepstudy_ml perturb`
(y[0] and Zt.x[0] times 1+1e-9) -> every graded check FAILs (deviance 13969 /
13552 ulps, ldL2 35906 / 30291 ulps, 1/342 LamtUt values, fixef 174455 / 418423
ulps), exit 1.

Getters with no R fixture (`lm_wrss`, `merPredDsqrL`, `u`, `b`, `linPred`,
`ldRX2`) are checked only for internal consistency: the ML deviance rebuilt from
`ldL2, wrss, sqrL` is 0 ulps from `lmer_Deviance`; `mu == linPred(1)` bitwise;
`sqrL == sum(u^2)`. `ldRX2` and `b` are printed, **not verified against R**
(ldRX2 only enters REML; a fixture of `pp$ldRX2()` / `getME(m,"b")` would close
this — proposal for whoever owns fixtures).

## A2 — `DESIGN` Validation at the C boundary (added; R has none here)

R builds every array in its own code (`merPredD$initialize`, AllClass.R), so
the C++ only checks `Zt` columns vs `X` rows, `Lind` size and theta size. A C
caller can pass anything, and with `-DNDEBUG` Eigen does not check sizes, so a
mismatch reads/writes out of bounds.
Options: (a) no checks, as R; (b) check sizes and CSC well-formedness in the
C API, before constructing. **Choice: (b)**, as `LME4_ERR_ARGUMENT` with a
message: dims of X, Zt, Ut, LamtUt (q x n), Lambdat (q x q), RZX, V, VtV, the
vectors (Xwts length left free: `updateXwts` handles length != n for nlmer and
checks it), CSC `colptr`/`rowind` monotone and in range, `Lind` in
`1..length(theta)` (R checks this in R code, AllClass.R). Valid R inputs are
never rejected; the core code is unchanged. Not checked: that `Ut` has `Zt`'s
pattern (R does not; the lockstep loop in `updateXwts` stays in bounds anyway).

## A3 — `DESIGN` R console output and warnings

- `Rcpp::Rcout` -> `std::cout`. Only live use: `setTheta` prints `(2!=3)` before
  throwing "theta size mismatch", exactly as R prints it on the console. The
  other uses are behind `int debug=0`.
- `::Rf_warning("dimension mismatch in updateDecomp()")` -> `std::cerr`. The
  C API has no warning channel. Proposal if the Python glue needs R's warnings
  (e.g. to surface them as `warnings.warn`): add `lme4_last_warning()` and bump
  `LME4_CAPI_VERSION`. Not done: unreachable for lmer (LamtUt cols == V rows).
- `Rcpp::stop(msg)` -> `throw std::runtime_error(msg)` (Rcpp::exception is a
  std::exception; R shows the message either way).

## A4 — `DESIGN` Exception -> status mapping

R turns every C++ exception into an R error with its message (BEGIN/END_RCPP).
Mapping: `std::invalid_argument` -> `LME4_ERR_ARGUMENT`; any other
`std::exception` -> `LME4_ERR_RUNTIME`; anything else -> `LME4_ERR_INTERNAL`.
Message in `lme4_last_error()` (thread_local; cleared on success). Verified:
theta length 2 -> -1 "theta size mismatch"; bad Lind / RZX dims / Zt colptr ->
-1. **Not run:** a `runtime_error` from the core (-2), e.g. "logic error in
updateLamtUt" or "Downdated VtV is not positive definite".

## A5 — Finding: R's `initializePtr` calls entries the C API v2 does not have

`merPredD$initializePtr` (AllClass.R) runs `merPredDCreate`, then
`merPredDsetTheta`, `merPredDupdateXwts`, `merPredDupdateDecomp(NULL)`;
`lmerResp$initializePtr` runs `lmer_Create`, `lm_updateMu(mu - offset)`,
`lmer_setREML`. v2 has only Create and setREML. For the deviance this does not
matter: `lmer_dev` itself calls setTheta, updateXwts, updateDecomp and
updateMu, overwriting everything those init calls set (evidence: 0 ulps without
them). But the glue cannot port `initializePtr` verbatim, and getters called
before the first deviance (e.g. `ldL2`) would differ from R (0 instead of R's
value). **Proposal (not done, header unchanged, still v2):** add
`lme4_merPredDsetTheta`, `lme4_merPredDupdateXwts`, `lme4_merPredDupdateDecomp`,
`lme4_lm_updateMu` from the CALLDEF table when Track B needs them (additive;
bump to v3). Left out because the brief's acceptance does not need them and
Track B builds against v2 in parallel.

## A6 — Finding: `M_chm_factor_ldetL2` name

Upstream calls `::M_chm_factor_ldetL2`; `src/compat/lme4_rmath_support.h`
exports the same function as `M_cholmod_factor_ldetL2` (and
`M_cholmod_factor_ldetA`). I changed the call (logged in predModule.cpp)
instead of editing `src/compat` (not owned by Track A). Proposal: add a
`M_chm_factor_ldetL2` alias there and revert that line to verbatim.

## A7 — Open question (not investigated): CHOLMOD error handler

Upstream `factorize_p` sets `m_info = Success` unconditionally; a CHOLMOD
failure is reported only through `cholmod_common.status`. In R, the common is
started via Matrix (`M_cholmod_start`), which may install an R error/warning
handler; ours is plain `cholmod_start` (no handler, NPRINT). For `LamtUt
LamtUt' + I` (always positive definite) this cannot trigger. Check Matrix
1.7-5 `cholmod-common.c` before a model where it could (e.g. out of memory).

## A8 — Shortcuts in the test

- `tests/c/test_sleepstudy_deviance.cpp` reads fixef from the YAML by searching
  for the two keys `"(Intercept)":` and `Days:` (shortcut: fine for this one
  fixture; use a real YAML reader or a binary fixef fixture when a second model
  is added). Path is relative to the repo root (make runs there).
- The `perturb` control is run by hand, not by `make test` (it must fail).

## Doc change proposals (files read-only for Track A)

- `docs/DESIGN.md` D6: record that the port is bit-identical to R for the
  sleepstudy deviance at t0 and hat (A1), and the A2/A4 choices.
- `AGENTS.md` Build and test: add `make core` (`build/liblme4core.a`) and
  `make test-sleepstudy-deviance`.
