# Track Y3 notes — glmer post-fit: summary/print, accessors, simulate, Wald confint

Tests: `zig build && zig build test && /tmp/lme4venv/bin/python -m pytest -q`
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_glmer_post.R`

## Result

What a `glmer()` user reads after the fit now matches genuine lme4 2.0-6:

- **summary / print** (`lme4python/inference.py`): `printCoefmat` emits
  `Pr(>|z|)` with `symnum` stars for a GLMM (no `t value`, no residual SE,
  `useScale=FALSE`); `methTitle` for `glmm` (REML vs ML, `(Laplace
  Approximation)` for `nAGQ==1`, AGQ text otherwise); `_prt_family` prints
  `Family: <name>  ( <link> )`; `summary` stores coefficients/sigma/logLik/
  AICtab/vcov/varcor/residuals/methTitle/objClass/useScale/isLmer/family/link/
  fitMsgs/ngrps. GLMM `vcov` is the finite-difference Hessian
  (`_calc_vcov_hess`, R `calc.vcov.hess`; symmetric `h+t(h)` doubles the
  off-diagonals), so `Std. Error`/`z`/`vcov` are bitwise.
- **accessors** (`accessors.py`, `prediction.py`): `fitted` (response scale),
  `predict` link/response with/without `newdata` and `re.form`, `residuals`
  deviance/pearson/response/working, `VarCorr` (`useSc`), `ranef`+`condVar`,
  `vcov`, `nobs`/`ngrps`/`family`/`isGLMM`/`isLMM`, extra `getME` names,
  `AIC`/`BIC`/`logLik`/`extractAIC`/`llikAIC`.
- **simulate** (`prediction.py` + `rrng.py`): R's `rbinom`/`rpois`/`rgamma`/
  `rnorm` ported; `_simulate_glmm` reproduces `.simulateFun`'s GLMM branch
  (`etasim`, `sim.reff`, `musim`, two-column/proportion/factor binomial) and
  the gaussian `lmer` shortcut.
- **confint Wald** (`confint.py`) for GLMMs (sd rows `NA`, fixed CIs).

## Evidence

`tests/fixtures/glmer_post/` (generator `tools/gen_fixture_glmer_post.R`,
format D8, genuine R calls; re-running is byte-identical — verified with an
aggregate md5). Cases: `cbpp_binomial_nAGQ1` (+ newdata), `cbpp_binomial_nAGQ0`,
`grouseticks_poisson` (offset + weights, + newdata), `sleepstudy_gamma`,
`sleepstudy_gaussian`. Each records printed `summary.txt`/`print.txt`
(`capture.output`), all accessor arrays, `simulate` at seed 101/nsim 2 and
seed 7/nsim 1 `use.u=TRUE`, and Wald confint.

`tests/test_glmer_post.py` (47 tests, `pytest`):
- printed `summary`/`print` byte-exact; coefficients/sigma/vcov/residuals/AICtab
  bitwise; residuals (4 types), fitted, predict (incl. newdata, `re.form=NA`),
  VarCorr/`cov2sdcor`, ranef+postVar, confint, counts, logLik/AIC/BIC/
  extractAIC, getME bitwise; simulate bitwise.
- The R text lines Python cannot know (`   Data:`, `Weights:`, ` Offset:`) are
  **dropped** by the test's `r_text` and by `_prt_call` (see DESIGN entry), not
  hidden: summary/print call uses `m.call["formula"]` only.

Acceptance run: `zig build` and `zig build test` PASS; full
`/tmp/lme4venv/bin/python -m pytest -q` → **1937 passed, 22 skipped**;
`pyflakes lme4python/` reports no undefined names (4 pre-existing unused-local
warnings in `driver.py`/`rformat.py`/`rformula.py`); every module imports.

### Gamma last bits

The Gamma fit's `pwrss` goes through R's FMA OpenBLAS `crossprod`, while this
build is baseline x86-64 (DESIGN D28). `theta`/`fixef`/`vcov`/coefficients/
`logLik` are bitwise; only `sigma = sqrt(pwrss/n)` and quantities scaled by it
(`summary` residuals, `ranef` `postVar`, `simulate` draws) differ by ~1 ulp.
`test_glmer_post.same()` uses the AGENTS.md sigma contract (relative `1e-4`)
**only** for `sleepstudy_gamma`, bitwise elsewhere.

## Findings / pitfalls hit

- R's predict/simulate call `object@resp$family$linkinv` (the R **stats**
  family), not lme4's C++ PIRLS link. For binomial-logit R >= 4.x that is
  `exp(x)/(1+exp(x))`, whereas `plogis`/lme4's `logitinv` is `1/(1+exp(-x))`:
  1 ulp apart on ~45% of inputs. The no-newdata path uses `resp$mu` (PIRLS) and
  was already right, which is why only the `newdata` response showed it.
- `confint` Wald's dropped sd rows are R `NA_real_` (`a2 07 ...` bits), Python
  `nan` (`00 00 ...`): compare with a non-finite mask, not raw bytes.
- R's `print(summary(glmer))` prints `Data:`/`Weights:`/` Offset:` from the
  original call; Python does not retain the data object name or the deparsed
  array expressions (DESIGN H6/Q3), so those three lines are documented as
  unmatched.

## Shared-structure changes

None. `GlmerFamily`/`LmerMod` unchanged; `linkinv` in `glmer.py` now returns
the R stats family link for the Y3 scope (binomial logit/log, poisson
log/identity/sqrt, gaussian identity, Gamma inverse/identity/log) and falls back
to the C++ link otherwise.

## What I did not verify

- `profile`/`bootMer` for GLMMs: still `NotImplementedError` (out of scope per
  the brief).
- `predict(newdata=)` for Gamma/gaussian GLMM and for non-default links
  (probit/cloglog/cauchit, poisson identity/sqrt): only the implemented linkinv
  fallbacks are exercised by existing LMM tests.
- `summary`/`print` for NB / other families, `simulate` for a factor/proportion
  binomial response (two-column cbpp is covered).
- The `Data:`/`Weights:`/` Offset:` text lines (documented above).

## DESIGN entry

### D32 — Track Y3: glmer post-fit; predict/simulate use the R stats family link

`summary.merMod`/`print.merMod` for a GLMM use the z-based
`printCoefmat` (no `t`, no residual SE), `useScale = FALSE`, a Family line and
Hessian-based `vcov` (`calc.vcov.hess` = finite-difference Hessian of the
deviance, `solve` after dropping the first `ntheta` rows/cols, symmetric
`h + t(h)`). `predict(type="response")` and `.simulateFun`'s `musim` use
`object@resp$family$linkinv`, the R **stats** family link, which for
binomial-logit is `exp(x)/(1+exp(x))` — not `plogis`/lme4's C++ `logitinv`
(1 ulp apart). lme4python keeps a separate `glmer.linkinv` implementing the R
stats link for the Y3 scope and falls back to the C++ link otherwise; PIRLS
itself still uses the C++ link. The `Data:`/`Weights:`/` Offset:` lines in
R's printed call cannot be reproduced (Python does not carry the data object
name or the deparsed array expressions; DESIGN H6/Q3), so they are dropped in
the text comparison. Evidence: `tests/fixtures/glmer_post` (generator
`tools/gen_fixture_glmer_post.R`), `tests/test_glmer_post.py` (47 tests;
bitwise except the Gamma `pwrss`-scaled quantities, which use the AGENTS.md
sigma tolerance because of the FMA/BLAS difference, D28).

## Pitfalls

## 112. `family(m)$linkinv` is not lme4's C++ link

`predict.merMod(type="response")` and `.simulateFun` call
`object@resp$family$linkinv` (R stats), while PIRLS/`glmFamily` uses lme4's
C++ inverse link. For binomial-logit R >= 4.x's compiled
`binomial()$linkinv` is `exp(x)/(1+exp(x))`; `plogis` is `1/(1+exp(-x))`, a
1-ulp difference on ~45% of inputs (also `m@resp$mu` uses the PIRLS value, so
the no-newdata path hides it). **Check:** `binomial()$linkinv(x)` vs
`plogis(x)` over `runif(2000,-30,30)`; use the stats family link in any
post-fit response/simulation code.

## 113. R's `NA_real_` and Python `NaN` are different bytes

Wald `confint` for a GLMM stores `NA` for the dropped sd rows
(`a2 07 00 00 00 00 f8 7f`); Python uses `NaN` (`00 00 ...`). A raw-byte
fixture comparison fails on the first such entry. **Check:** compare an
`np.isfinite` mask plus the finite values, or normalise NA before `tobytes`.

## ROADMAP status

Track Y3 done: (1) summary/print for GLMMs; (2) GLMM accessors, Wald confint;
(3) `simulate` for binomial/poisson/Gamma/gaussian (R RNG, same seed bitwise);
(4) `profile`/`bootMer` for GLMMs remain `NotImplementedError` as the brief
allows. New: `tests/fixtures/glmer_post/`, `tools/gen_fixture_glmer_post.R`,
`tests/test_glmer_post.py` (47 tests).