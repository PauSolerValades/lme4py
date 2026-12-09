# ESCALATION Q1 — Track Q1 (family/link callbacks)

**Status: decided (E11, mirror R's taxonomy) and implemented by Track Q1** — see
`docs/tracks/TRACK_Q1_NOTES.md`, section E11.

## 1. `merPredD::updateDecomp`'s error is caught by `profilePhi` here, not in R

**Question.** Our port of lme4's `merPredD::updateDecomp` throws `std::runtime_error("Downdated
VtV is not positive definite")` where lme4 2.1-0 calls `Rcpp::stop(...)`. lme4's `profilePhi`
(external.cpp, the Gamma / inverse.gaussian dispersion loop, ported in `src/capi/lme4_capi.cpp`)
wraps PIRLS in `catch (std::runtime_error&)`. `Rcpp::exception` derives from `std::exception`, not
from `std::runtime_error` (Rcpp/exceptions.h:38), so in R that error escapes `profilePhi` and
stops `glmer()`; in our port `profilePhi` catches it, retries, and falls back to a deviance of
1e10, and the fit goes on with NaN. Should `src/core/predModule.cpp` throw a type that is not a
`std::runtime_error` there (as R's does)?

**Why a human is needed.** It changes `src/core/predModule.cpp` (read-only; my brief grants only
`glmFamily.{cpp,h}` and the C API files) and the exception taxonomy of the core.

**Options.**
- **A. A non-`runtime_error` type for the one `Rcpp::stop`** (e.g. `struct rcppStop :
  std::exception` in predModule.h, thrown at predModule.cpp's `updateDecomp`). The C API's
  `guard()` maps any `std::exception` to `LME4_ERR_RUNTIME`, so callers see the same status and
  text; only `profilePhi`'s catch stops matching, as in R. Smallest change; R-faithful. Same idea
  as Track Q1's `closureError` (glmFamily.cpp) for R closure errors.
- **B. Leave it.** Fits where R stops with "Downdated VtV is not positive definite" inside the
  dispersion loop continue here and end with NaN / 1e10 deviances or another error.

**Recommendation.** A (one type, one throw; the test below then passes: remove its xfail).

**Evidence.** `tests/fixtures/q1/dyestuff_invgauss_error` (`tools/gen_fixture_q1.R`):
`glmer(Yield ~ 1 + (1 | Batch), Dyestuff, inverse.gaussian)` stops in R with "Downdated VtV is not
positive definite" inside `mkGlmerDevfun`'s first `glmerLaplace`. Ours: the verbose = 3 text equals
R's for its first 115 lines (all PIRLS steps up to the error), and all 231 R closure calls before
R's error (link inverse / mu.eta, recorded in R and in Python) are bitwise equal; at R's error
line ours prints `pdev=-nan` and continues (profilePhi's retry), then fails later in
`Nelder_Mead` with `all(x0 >= lower) is not TRUE`. Test: `tests/test_q1_links.py::test_R_errors
[dyestuff_invgauss_error]`, marked `xfail(strict=True)` with this reason, so a fix makes it XPASS
and fail until the mark is removed. The control for the same mechanism on the closure side
(`test_callback_error_inside_profilePhi_is_not_swallowed`): with the closure error made a
`runtime_error` again, profilePhi swallows it (43 closure calls instead of 40).

Related, same mechanism: R's CHOLMOD error handler `Rf_error`s (a longjmp, also past
`profilePhi`'s catch); ours throws `std::runtime_error` from `chm_check()` right after the CHOLMOD
call (`src/core/lme4CholmodDecomposition.h`, Track V), which `profilePhi` would catch and retry.
Option A should cover it too (the same non-`runtime_error` type in `chm_check`).
