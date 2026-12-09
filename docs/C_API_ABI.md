# The C ABI of `liblme4core.so`: what it is, what we had to change, and how to "fix" it later

Written 2026-12-02 (after DESIGN D6, D30, D39, E7, E10). Read with
`src/lme4_capi.h` (the contract) and `src/capi/lme4_capi.cpp` (the implementation).

## 1. Why an ABI at all

We do not link Python to R. R's `lme4` exposes its C++ core to R code through
`.Call` entries in `src/external.cpp`; we mirror that layer as a **C ABI**
(DESIGN D6): the optimiser runs in Python, `lme4python` calls
`liblme4core.so` through `ctypes`, and the library exports only `lme4_*`
symbols (`src/capi/exports.map`). The rule of the port is: **the C entry points
do what R's `.Call` entries do**, argument for argument, mutation for mutation.

## 2. The contract (as of `LME4_CAPI_VERSION` 12)

- **Types.** R's `SEXP`/`Rcpp::NumericMatrix`/`as<Map>(...)` become plain structs
  over *caller-owned* memory: `lme4_dvec {double *x; int len}`,
  `lme4_ivec`, `lme4_dmat {double *x; int nrow, ncol}` (column-major), a CSC
  matrix struct for `dgCMatrix`, and **opaque handles**
  (`lme4_merPredD *`, `lme4_glmResp *`, `lme4_nlsResp *`, …) that wrap the
  ported C++ classes. Buffers are mapped, never copied, and mutated in place
  exactly where R mutates (e.g. `theta`, `Lambdat@x`).
- **Validation.** R builds its arrays coherently; a C caller can pass anything,
  so every entry validates sizes and indices and returns `LME4_ERR_ARGUMENT`
  instead of reading out of bounds (`-DNDEBUG` is on: Eigen's asserts are gone).
- **Errors.** C++ exceptions must not cross the boundary. Each entry is wrapped
  in `guard()`: `std::invalid_argument` → `LME4_ERR_ARGUMENT`,
  `std::runtime_error` → `LME4_ERR_RUNTIME`, anything else → `LME4_ERR_INTERNAL`,
  and the message is available via `lme4_last_error()` (thread-local). R's
  `Rf_error` unwinds the R stack; we return a code and let Python raise.
- **Warnings.** R's `Rf_warning` prints and continues; we count and store the
  text (`lme4_last_warning_count`, `lme4_last_warning`) so Python can re-emit
  them as Python warnings with R's text (D-E5, Track V).
- **Printing.** R's `Rprintf` → a flushed `std::cout` (`rprintf`), so
  `verbose = 4` traces are byte-identical to R's.
- **Versioning.** `LME4_CAPI_VERSION` is an integer; `_capi.py` refuses a
  mismatch at import. Bump it for **any** signature, struct or semantic change;
  the header carries the changelog (below).

## 3. History: every ABI change and why

| v | Change | Why |
|---|---|---|
| 1 | withdrawn `lme4_fit_lmer_ml()` | early all-in-C fit; dropped (D6: the optimiser lives in Python) |
| 2 | first faithful `.Call` mirror: `merPredDCreate`, `updateDecomp`, `updateXwts`, `linPred`, `sqrL`, `beta`, `ldL2`, … | lmer ML path |
| 3 | `setTheta`, `updateXwts`, `updateDecomp`, `lm_updateMu` | devfun needs theta mutation, as R |
| 4 | `merPredDRX`, `merPredDunsc` | diagnostics/accessors |
| 5N / 5P | `merPredDcondVar`, `merPredDL`; `NelderMead_*` | conditional variances; R's Nelder-Mead optimiser |
| 6 | merge of 5N and 5P | two tracks bumped 5 in parallel |
| 7 | warning counters; CHOLMOD error handler → `LME4_ERR_RUNTIME` | E5: R installs an error handler, we did not |
| 8 | `glm_*`, `glmFamily_*`, `pwrssUpdate`, `glmerLaplace`, `glmerAGQ` | glmer core (Track Y1) |
| 9 | `lme4_glm_wrss` | GLMM `sigma` must use the core's `d_wrss` (Eigen order), not a numpy sum |
| 10 | `lme4_glm_phi`; 9/10-arg Laplace/AGQ; `dispProfile`, `maxPhiIter`, `qEff` | lme4 2.1-0: dispersion estimate, PIRLS refresh |
| 11 | `nls_Create` (with a **model callback**), `nls_Laplace`, `nls_updateMu`, `nls_wrss`, `nlmerLaplace` | nlmer (D39) |
| 12 | family constructor takes the five model callbacks (`linkfun`, `linkinv`, `mu.eta`, `variance`, `dev.resids`) | E10 = A (D42): R's closure links (`cloglog`, `sqrt`, `1/mu^2`) |

## 4. Where the ABI forced a compromise

These are deliberate, documented divergences from R — not omissions:

1. **R closures cannot be called** (D30). lme4's C++ reaches back into R for
   anything it has no C++ class for: `glmLink::linkFun/linkInv/muEta` and
   `glmDist::variance/devResids/aic` call `Rf_eval` on the family's R closures
   (`glmFamily.cpp:435`+, `:389`). Our port threw `"family/link not supported"`.
   Two ways out, both used: **callbacks** (v11 model evaluation; v12 family/link,
   E10 = A) and, in the long run, **native C++ types** (§5).
2. **Callbacks replace `Rf_eval`** (`lme4_nlmod_fn`, and `lme4_link_fn` /
   `lme4_dist_fn` for v12). Contract: the callback writes its result into
   caller-provided buffers and returns 0; a nonzero return fails the running
   call with `LME4_ERR_RUNTIME`; it **must not** unwind (no `longjmp`, no C++
   exception) and must keep its own error detail in `void *env`. Rationale: a
   C++ exception thrown through a C frame is undefined behaviour, and R's
   `longjmp` equivalent does not exist here.
3. **R's error taxonomy is preserved exactly** (E11). lme4 signals errors in three
   classes: `Rcpp::stop` -> `Rcpp::exception` (fatal, 1 site), `std::invalid_argument`
   (fatal, caller's fault), and `std::runtime_error` (**retryable**: only
   `profilePhi`'s two catches read it, and only the PIRLS/step-halving failures are
   meant to be). A flattened port — everything as `std::runtime_error` — makes
   `profilePhi` retry what R refuses to retry (the Dyestuff / inverse.gaussian fit
   then ran on to NaN instead of stopping). Hence `src/core/errors.h`'s
   `lme4::RcppStopped` for the `Rcpp::stop` sites, `std::invalid_argument` where
   upstream uses it, `std::runtime_error` only where upstream's are retryable;
   `guard()` maps `invalid_argument` -> `LME4_ERR_ARGUMENT` (Python `ValueError`) and
   every other `std::exception` -> `LME4_ERR_RUNTIME` (Python `RuntimeError`).
   Corollary for future ports: **check the upstream error class at every site**
   (`throw runtime_error(...)` without `std::` is easy to miss).
4. **No aliasing side effects where R has them.** R's `Lambdat` is passed by
   reference into the profile's `merPredD`, so `profile(m)` silently mutates the
   fit (E7). We copy (D9, E7 = A): the *values* are R's, the object stays sane.
5. **Buffers copied on construct, mutated after.** R's `merPredD$new` and
   `glmResp$initializePtr` share the caller's `SEXP`; we map the same memory
   (D9 keeps the copy only where the side effect is a bug, cf. 3).
6. **R object machinery is out of scope** (`mark`/`protect`/`gc`, `isNewMerMod`,
   `forceNewMerMod`): Python owns lifetimes; each `*_Create` is paired with a
   `*_free` and the Python wrapper keeps the numpy buffers alive.

## 5. The "proper fix": templates instead of the callback hot path

The owner's instinct (2026-12-02): the long-run shape should be **compile-time
polymorphism over the model**, with callbacks only where genericity is really
needed. That is: R's closures → C++ *types*, not C function pointers.

Sketch (nothing here is implemented yet):

```
// No R, no callbacks, no virtual dispatch in the kernel:
template <class Link, class Dist>            // static interface, Eigen arrays
ArrayXd pirls_kernel(NlPD& pp, Resp& rp, ...);
```

- `Link` provides `linkFun/linkInv/muEta`, `Dist` provides
  `variance/devResids/aic` — the same five operations the callbacks expose,
  but as classes (`logitLink`, `cloglogLink`, `sqrtLink`, `inverseSquareLink`,
  `binomialDist`, `poissonDist`, `gammaDist`, …).
- A build-time **dispatch table** maps R's `(family, link)` name strings to
  instantiations: `{"binomial","cloglog"} -> &pirls_kernel<cloglogLink, binomialDist>`.
  Adding a shipped link = adding a type and a table row; **no ABI change, no
  callback**.
- Code bloat is bounded: the 7 links × 5 families that lme4's C++ already names,
  and instantiate only the combinations `glmFamily.cpp` can construct.
- The callback **stays** for cases no shipped type covers (user-supplied
  families; anything R accepts through its own closures). So the end state is
  hybrid: templates for the closed set, callbacks for the open set.

Why this is not done now: it rewrites the PIRLS/Laplace kernels (the best-tested
code we have) for performance and tidiness, not correctness — and the current
cost is a few thousand boundary crossings per fit, order tens of milliseconds,
on three rare links. The bitwise suite is the guardrail for such a refactor: every
fit in `tests/` must stay bitwise, in all three build modes.

Suggested order if it is ever done:
1. Add the C++ types (`Link`/`Dist`) with unit tests against R's closures
   (`zig build test-nmath`-style grid tests), no kernel changes yet.
2. Switch families one at a time to the templated kernel, keeping the ABI entry
   points and their signatures; the callback path remains as the fallback and as
   the reference implementation in tests.
3. Delete the callback dispatch for shipped combinations only after both paths
   agree bitwise on the whole suite (`lme4python._capi.blas_kind()`-style
   introspection can tell which path ran).
4. Keep `LME4_CAPI_VERSION` unchanged throughout: this is an internal refactor.
