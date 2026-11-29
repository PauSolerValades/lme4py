# Track Y1 notes — glmer C++ core

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.

Tests: `zig build test && /tmp/lme4venv/bin/python -m pytest -q`
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_glmer_core.R`

## Result

Ported lme4 2.0-6's glmer C++ core so the C core evaluates glmer deviance
exactly as R, with no runtime R dependency.

- `src/core/glmFamily.{h,cpp}`: C++ families/links only (binomial, poisson,
  Gamma, gaussian, inverse.gaussian; logit, probit, cauchit, cloglog, identity,
  log, sqrt, inverse, 1/mu^2). R-callback paths throw
  `"family/link not supported"`; the C API returns `LME4_ERR_ARGUMENT` and
  `lme4_last_error()` carries the message.
- `src/core/respModule.{h,cpp}`: `glmResp` restored (Track A had removed it).
- `src/capi/lme4_capi.cpp` + `src/lme4_capi.h`: `glm_Create`, `glm_*`/
  `glmFamily_*` methods, `pwrssUpdate`, `glmerLaplace`, `glmerAGQ`.
  `LME4_CAPI_VERSION` 7 -> 8; `lme4python/_capi.py` mirrors it.
- `src/compat/{Rmath.h,lme4_nmath.c}`: standalone C port of the R nmath subset
  the families need (`dbinom`, `dpois`, `dgamma`, `dnorm`, `pnorm`, `plogis`,
  `dlogis`, `qlogis`, `ppois`, ...), so there is no `libRmath`/R dependency.

## Evidence

`tools/gen_fixture_glmer_core.R` dumps, per (model, stage, par), the pp/resp
state immediately before R's `.Call(glmerLaplace, ...)`, the returned deviance,
and the post-PIRLS `mu`/`u(1)`/`beta(1)`. Models: `cbpp_binomial` (binomial
logit) and `grouseticks_poisson` (poisson log), stage `s0` (nAGQ=0) and `s1`
(nAGQ=1). `tests/test_glmer_core.py` rebuilds the core objects from those arrays
and calls the same C entry.

- `tests/test_glmer_core.py` — 6 passed; deviance and post-PIRLS state are
  `==` (bitwise) for both models, both stages, all three par points.
- `zig build test` — all C/C++ tests pass.
- `pytest -q` — 1867 passed, 22 skipped.
- pyflakes and the import check (COMMON.md command) clean.

### The cbpp PIRLS drift, and its root cause

Earlier this branch had a residual drift on cbpp only (deviance <= 6e-14,
PIRLS state <= 3 ulps); grouseticks was bitwise. Traced it with R's own PIRLS
pieces (`lme4:::RglmerWrkIter`, which calls the same `.Call` methods), logging
per iteration `linPred`, `eta`, `mu`, `muEta`, `variance`, `sqrtWrkWt`,
`wtWrkResp`, `devResid`, `sqrL`, `pdev`, and replaying the same sequence
through the C API (diagnostic `merPredDupdateRes/solve/solveU` entries, added
and removed again — not part of the deliverable).

First differing quantity: **iteration 1 `mu`**, 28/56 entries off by 1 ulp,
while iteration 1 `eta` was exact. `mu = linkInv(eta)` = `Rf_plogis(...)`
(`logitinv` functor, lme4 2.0-6 `glmFamily.cpp`). The vendored `Rf_plogis` was
an older R implementation (piecewise `x>=0` / `x<0`, using `exp(x)/(1+exp(x))`
for negative `x`). R 4.5.3 uses the `log1pexp` form:
`1/(1+exp(-x))` for all `x` (and `-log1pexp(+-x)` in log space). The two are
mathematically equal but round differently for negative `eta`, which is exactly
where cbpp's working `eta` lands mid-PIRLS. Ported `plogis` verbatim from R
4.5.3 `src/nmath/plogis.c` (with `log1pexp` and the tail-aware
`R_P_bounds_Inf_01` returns); after that the replay matched bitwise through all
15 iterations, and the fixture test is bitwise. `Rf_plogis` was then compared
to R `plogis(x,0,1,lt,lp)` over 60001 points (random + `linspace(-40,40)`) for
`(lt,lp) in {(1,0),(1,1),(0,0)}`: 0 differing bits.

**Orchestrator review follow-up (2026-11-29):** that comparison was not in the
repo, so it could not be rerun. Now it is, for every ported function:
`tools/gen_fixture_nmath.R` writes R's values (`tests/fixtures/nmath/nmath.txt`,
4493 lines) and `tests/c/test_nmath.c` (`zig build test-nmath`, part of
`zig build test`) compares them bitwise: **4487 values, 0 differing bits**
(plogis for all 4 `(lower_tail, log_p)` combos on a dense grid incl. tails,
pnorm, dnorm, dbinom, dpois, dgamma; 6 NA/Inf lines are not comparable).
Control: widening `log1pexp`'s threshold in our `plogis` makes it fail.

## Findings

- `binomialDist::aic` uses `Rf_dbinom`; on the fixture inputs our `dbinom`
  matched R bitwise, so dbinom was not the cause.
- `glmFamily` outputs at the pre-call state were already bitwise, so all
  remaining suspects were mid-PIRLS-only inputs — that pointer (logit link on
  negative eta) is what the trace isolated.
- The other family/link combos are compiled and callable but only binomial
  logit and poisson log are exercised by fixtures (scope of the slice).

## Did not verify

- Families/links other than binomial-logit and poisson-log against R
  (Gamma, gaussian, inverse.gaussian, probit, cauchit, cloglog, identity, log,
  sqrt, inverse, 1/mu^2 are ported but not fixture-tested).
- `glmerAGQ` end to end: it is ported and compiles, but the fixtures cover the
  Laplace path (nAGQ 0/1). AGQ needs the driver and a `nAGQ >= 2` fixture.
- The Track Y2 driver / formula interface; the test drives the C API directly
  from recorded pre-call state.

## DESIGN entry

```markdown
## D30 — Track Y1: glmer C++ core and its nmath subset `DECIDED`

lme4 2.0-6's glmer C++ core is ported verbatim (R-API removal only):
`glmFamily.{h,cpp}` (C++ families/links; R-callback paths throw "family/link
not supported"), `glmResp` restored in `respModule.{h,cpp}`, and the
`external.cpp` entries `pwrssUpdate`/`glmerLaplace`/`glmerAGQ` plus the
`glm_*`/`glmFamily_*` methods, as C API v8 (arrays owned by the caller, column
major, 32-bit ints, return codes + `lme4_last_error()`). The nmath functions
the families need are a standalone C port in `src/compat/lme4_nmath.c` under
`Rf_*` names — no `libRmath`, no R at runtime. Families/links are selected by
`family`/`link` strings, not R's `family` object; anything else fails cleanly.
Fixtures (`tests/fixtures/glmer_core`, generator
`tools/gen_fixture_glmer_core.R`) record the pp/resp state before R's
`.Call(glmerLaplace, ...)` and the post-PIRLS state, so tests can rebuild the
objects and call the same entry. Both binomial-logit (nAGQ 0/1) and
poisson-log (nAGQ 0/1) are bitwise. Port nmath functions verbatim from the R
4.5.3 sources: a mathematically equivalent but differently-rounded form
(e.g. `plogis`) shows up as a 1-ulp PIRLS drift.
```

## Pitfalls

112. Port nmath functions from the pinned R source, not from memory: an
    algebraically equal rewrite rounds differently.
    `plogis` before R 4.0 used `exp(x)/(1+exp(x))` for `x<0`; R 4.5.3 uses
    `1/(1+exp(-x))` via `log1pexp`. Feeding mid-PIRLS `eta` (negative for
    binomial-logit) exposed a 1-ulp difference that then drifted the whole
    PIRLS iteration. **Check:** compare the function bitwise against R over a
    grid covering both tails, log and non-log.

## ROADMAP status

- glmer C++ core ported and bitwise against R fixtures (Laplace, nAGQ 0/1).
- Not started: the glmer Python driver / formula interface (Track Y2), AGQ
  fixture coverage, non-logit/non-log-link family fixtures.