# Track Y2 notes — the `glmer()` R glue (driver), bitwise vs R

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN blocks are authoritative.

Tests: `zig build && zig build test && /tmp/lme4venv/bin/python -m pytest -q`
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_glmer.R`
       `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_ghrule.R`

## Result

`lme4python.glmer(formula, data, family=..., nAGQ=..., control=...)` reproduces
genuine lme4 2.0-6 `glmer()`, bit for bit, for the models in the fixture set:

- `lme4python/glmer.py` (new): `as_family` (R name/`c(name,link)`/mapping/object
  → `GlmerFamily`, exact R errors for quasi/invalid link/unknown family),
  `GlmResp`, `GHrule`, `_family_initialize` (binomial 0/1 and `cbind`, poisson,
  gaussian, Gamma, inverse.gaussian), `_mkdevfun`, `updateGlmerDevfun`,
  `mkGlmerDevfun`, `optimizeGlmer`, `_mkGlmerMod`, `glmer`.
- `driver.py`: `LmerMod` gained `GLMM`, `family`, `beta`; `deviance` is
  `sum(residuals(type="deviance")^2)` for a GLMM (R lmer.R:697); `glmerControl`;
  `check_boundary` handles the glmer nAGQ>0 `dpars` subset; `getStart` supports
  `start$fixef`/`start$beta`.
- `_capi.py`: `glmerAGQ` (user-ordered GQmat) and `glmRespPtr.sqrtWrkWt`.
- `rformula.py`/`modular.py`: two-column `cbind(y, n-y)` response
  (`allow_matrix`), `factor`/`as.factor`/`ordered` in expressions.
- `inference.py`: `family(m)` returns the `GlmerFamily`; `getME("beta")` reads
  `m@beta` when present (pp$beta(1) is not the fitted beta for nAGQ>0).

No R at runtime; no C-core change (Track Y1's C API v8 was sufficient).

## Evidence

- `tests/fixtures/glmer_opt/` (generator `tools/gen_fixture_glmer.R`; genuine
  R `glmer()`, traced with `base::trace()`; the traced fit is `identical()` to
  an untraced one). Four models: `cbpp_binomial_nAGQ0` (21 calls, bobyqa),
  `cbpp_binomial_nAGQ1` (358, NM), `cbpp_binomial_nAGQ2` (296, NM),
  `grouseticks_poisson_wt` (229, NM; offset `log(HEIGHT)`, weights `wts`).
  Each fixture records every devfun call (phase code, par, deviance), the
  construction arrays, `optinfo`, fit quantities and the raw data columns.
- `tests/test_glmer.py` — **23 passed**:
  - devfun trace bitwise (phase, par, deviance) for all four models;
  - `fixef`, `theta`, `getME("beta")`, `getME("u")`, `logLik`, `deviance`,
    `sigma`, `resDev`, `nAGQ`, `GLMM`, `useSc`, `optinfo$feval`/`$val` bitwise;
  - `GHrule` orders 1..20 bitwise vs `tests/fixtures/glmer_ghrule` (from
    `tools/gen_fixture_ghrule.R`);
  - controls that can fail: perturbed response breaks fixef; a wrong stage-1
    optimizer breaks the trace; `nAGQ=0` vs the `nAGQ=1` fixture breaks the
    trace; unsupported family/link/quasi raise R's messages;
  - `family=gaussian` redirects to `lmer` and agrees bitwise.
- Reproducibility: regenerating `glmer_opt` and `glmer_ghrule` gives identical
  md5sums (checked after the final generator change).
- `zig build` and `zig build test` pass; full pytest 1890 passed, 22 skipped;
  package pyflakes has no undefined names and every module imports.

## Findings

- R's `optimizeGlmer` wraps a *fresh* `devfun` per stage, so stage 1 records
  `nAGQ=0` and stage 2 `nAGQ>=1`; our trace tuple carries `nAGQ`, which is what
  distinguishes `opt1` from `opt2` (R sets it from its own `tr$stage` counter).
- R's phase markers are sticky (`base::trace` fires at entry only). To make the
  fixture well-defined we traced optwrap's `if (!use.last.params) fn(opt$par)`
  reset step (`setPhase("reset")`), so stage-1/stage-2 resets are code 4 exactly
  where ours are.
- `getME("beta")` in Python read `pp$beta(1)`, which for `nAGQ>0` is not the
  fitted beta (the last internal evaluation leaves a perturbed `delb`). R's
  `mkMerMod` stores `@beta`; we now store `LmerMod.beta` in `_mkGlmerMod`.
- `deviance(glmerMod)` is `sum(residuals(type="deviance")^2)` =
  `sum((sign(y-mu)*sqrt(pmax(0,devResid)))^2)`, which is **not** bit-identical
  to the C core's `resp$resDev()`; the fixture's `deviance` and `resDev` differ
  in the last bits and both are now reproduced separately.

## Shared-structure changes

- `LmerMod` (+ fields `GLMM`, `family`, `beta`; `deviance` property branch) —
  read by `inference.py`, `accessors.py`; defaults keep lmer unchanged.
- `driver.check_boundary`, `driver.getStart` behaviour extended for GLMMs.
- `rformula.fixed_part` / `modular.lFormula` (+ `allow_matrix`), `rformula._Eval`
  (+ `cbind`, `factor`); default `allow_matrix=False` keeps lmer behaviour.
- `inference.family` / `getME("beta")`.
- New module `lme4python/glmer.py`; `__init__` exports `glmer`, `glmerControl`,
  `GlmerFamily`, `GlmResp`, `GHrule`, `mkGlmerDevfun`, `optimizeGlmer`,
  `updateGlmerDevfun`.

## Not verified / deferred

- `methTitle` for GLMMs is a `NotImplementedError` stub (Track Y3 summary/print).
- Family-specific `deviance`/`AIC` accessors (`resp$aic`, `$dispersion`) are in
  the fixtures but not exposed on `LmerMod` (Track Y3).
- Only the fixture families are exercised (`binomial` logit, `poisson` log,
  gaussian identity redirect); other supported links/families come from the C
  core (Y1) and are not re-traced here.
- `restart_edge` for glmer raises; not exercised.

## DESIGN entry

```markdown
## D31 — Track Y2: glmer() Python glue `DECIDED`

`glmer()` is ported as R's glue: `family` is resolved from a name, an R-style
`c(family, link)`, a mapping or an object with `.family` (quasi families and
unknown names/links raise R's messages); families/links become the C core's
`family`/`link` strings (D30). `mkGlmerDevfun` runs the `nAGQ=0` fast stage
(bobyqa) then `updateGlmerDevfun` rebuilds it with the fixed effects in the
parameter vector (Nelder_Mead), exactly as R. GH quadrature for `nAGQ>1` is
R's `GHrule` table. The result extends `LmerMod` with `GLMM`, `family` and
`beta`; `beta` is stored because `pp$beta(1)` is not the fitted fixed effects
for `nAGQ>0`, and `deviance` for a GLMM is
`sum(residuals(type="deviance")^2)` rather than the C core's `resDev()`.
Evidence: `tests/fixtures/glmer_opt`, `tests/fixtures/glmer_ghrule`,
`tests/test_glmer.py` (23 tests, devfun trace and fit quantities bitwise).
```

## Pitfalls

113. R's `deviance(glmerMod)` is `sum(residuals(type="deviance")^2)` =
    `sum((sign(y-mu)*sqrt(pmax(0,devResid)))^2)`, **not** the C core's
    `resp$resDev()`. The rounding of `sqrt` then `^2` moves the last bits, so
    the two differ (e.g. cbpp nAGQ=1: `deviance` != `resDev`). Reproduce
    `deviance` from `y`, `mu` and `devResid`, and the C `resDev` separately.
    **Check:** compare both against the fixture; `tests/test_glmer.py`.
114. For a GLMM with `nAGQ>0`, `pp$beta(1)` is not the fitted fixed effects:
    the last internal devfun evaluation leaves `delb` perturbed relative to
    `beta0`. `getME(model, "beta")` reads R's stored `@beta`, so store the
    fixed effects in the result object at fit time, not via `pp$beta(1)`.
    **Check:** `getME(m, "beta")` bitwise vs the fixture for nAGQ=1/2.
115. R's `base::trace()` tracer runs at function entry and its phase flag is
    sticky: without an explicit reset marker a later stage can emit the previous
    stage's phase. Trace R's `optwrap` reset step (`if (!use.last.params)
    fn(opt$par)`) so reset calls get their own code, and carry the stage in the
    recorder (`nAGQ`), since `optimizeGlmer` is called once per stage with a
    fresh devfun.
116. An R family can be `c("poisson", "probit")` (a length-2 character vector),
    not only a name or a `family()` object. Accept list/tuple and mapping
    forms; positional `family`/`link`. **Check:** `as_family` tests.

## ROADMAP status

- WP-GLMM `glmer` (families via C core, PIRLS, nAGQ 0/1/2, offsets, weights,
  `glmerControl`) — driver/glue ported and bitwise vs R fixtures.
- Remaining WP-GLMM: `glmer.nb`; `summary`/`print`/family accessors for GLMMs
  (Track Y3); AGQ beyond the fixture orders (the `GHrule` table covers 1..20).