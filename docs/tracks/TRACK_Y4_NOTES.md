# Track Y4 notes — `glmer.nb` (negative binomial GLMM), bitwise vs R

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.

Tests: `zig build && zig build test && /tmp/lme4venv/bin/python -m pytest -q` (Y4 alone: `tests/test_glmer_nb.py`, 29 tests)
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_glmer_nb.R`

## Result

`lme4python.glmer_nb(formula, data, ...)` ports lme4 2.0-6 `R/nbinom.R`
(`glmer.nb`, `optTheta`, `refitNB`, `setNBdisp`, `getNBdisp`, `est_theta`) plus
what it calls: `MASS::theta.ml` and `MASS::negative.binomial` (MASS 7.3-65, read
from the installed R with `print(MASS::theta.ml)`), R 4.5.3's `optimize()`
(`Brent_fmin` + the final `f(val)`), nmath `digamma`/`trigamma` (`dpsifn`, the
`m = 1, kode = 1` case), `refit.merMod`'s GLMM branch (`refit_glmm`, no
`newresp`), and nmath `rnbinom_mu` for `simulate`. New module
`lme4python/glmernb.py`; small local edits in `glmer.py` (NB family),
`inference.py` (`getME(, "glmer.nb.theta")`), `prediction.py` (NB simulate),
`rrng.py` (`rnbinom`), `__init__.py` (exports `glmer_nb`, `negative_binomial`,
`theta_ml`).

Against 4 genuine R fits (2 datasets, plus `initCtrl` and `nb.control`), all
**0 ulps**:
- every devfun call (deviance, par, phase): grouseticks 3485, grouseticks_initCtrl
  6419, epil 2472, epil_nbcontrol 1418 calls — poisson fit, NB fit and every refit;
- the theta sequence and NBfun deviance of every refit, `est_theta` value and SE,
  `nevals`, `call$family$theta`;
- final fixef, theta, beta, `getME(,"glmer.nb.theta")`, logLik, deviance, u,
  optinfo (val, feval, optimizer, message), family `"Negative Binomial(3.3075)"`,
  warnings (`"unused control arguments ignored"` once, as R's factory re-issue);
- post-fit: `summary`/`print` text byte-exact (minus `Data:`, as Y3), summary
  coefficients/vcov/AICtab, AIC/BIC, df.residual, npar (+1 for theta), residuals
  (4 types), fitted, predict link/response (+ newdata on epil), VarCorr,
  ranef + postVar, `simulate` (seed 101 nsim 2; seed 7 use.u) bitwise;
- `verbose = TRUE` text (theta.ml messages + glmer.nb/optTheta `cat` lines) byte-exact;
- digamma/trigamma on 527 points incl. every dpsifn branch theta.ml can reach;
  `negative.binomial(theta)$family` for 10 thetas (`1e+06`, `0`, `123456.8`...).

## Evidence

Fixtures `tests/fixtures/glmer_nb/` (D8; generator traces with `base::trace()`
only: optwrap entry wraps `fn`, check.boundary wraps `devfun`, phase markers at
deriv12/reset, refitNB entry/exit, est_theta exit; each traced fit is
`identical()` to an untraced one: fixef, theta, logLik, glmer.nb.theta,
optinfo). Re-running the generator gives the same bytes (aggregate md5
`6fd66f5a6b41440ca92754101f6fd663`, two runs).

Controls (each mechanism broken on purpose must miss R; `tests/test_glmer_nb.py`):
- dpsifn backward-recurrence order → digamma differs;
- theta.ml with numpy's `np.log` → epil `est_theta` differs; with `np.sum` →
  its SE differs (R: libm log, long-double `sum`);
- `optimize()` without the final `f(val)` → one refit short and optTheta's
  `stopifnot(all.equal(...))` fails, as it would in R;
- `nb.control` optimizer: epil vs epil_nbcontrol traces differ, both match R;
- `initCtrl$theta` used as a plain start (`glmer(negative.binomial(2))` +
  optTheta) → 3400 devfun calls, R makes 6419;
- factory: each bobyqa refit warns; only the last one is re-issued (R: one);
- simulate with a poisson draw instead of rnbinom → differs;
- NB family name via Python `round()`/`str` → differs from `format(round(, 4))`;
- predict(newdata, response) with numpy `np.exp` → 11 of 236 rows differ.

Acceptance run (this branch, final): `zig build` OK; `zig build test` PASS;
`/tmp/lme4venv/bin/python -m pytest -q` → **1966 passed, 22 skipped**;
`pyflakes lme4python/` → only the 4 pre-existing unused-local warnings (no
undefined names); every module imports.

## Findings

1. **`initCtrl$theta` does not skip the poisson fit.** In lme4 2.0-6 only the
   `is.null(th)` branch sets `mc[[1]] <- quote(lme4::glmer)`. With a given theta,
   `eval(mc)` calls **glmer.nb** again (initCtrl removed), which runs its own
   poisson fit, theta.ml, NB fit and optTheta; the outer call then runs optTheta
   again over `log(theta) + c(-3, 3)`. R fixture: 21 refits, 6419 devfun calls.
   Ported as R does (DESIGN below).
2. **numpy's `exp`/`log` are not libm's** (numpy 2.5.5 SIMD loops): vs R on
   `runif(1e5, -5, 5)`, `np.exp` differs on 4.6%, `np.log` on 0.15%;
   `math.exp`/`math.log` on 0%. Y4 uses libm per element in theta.ml and in the
   NB `linkinv`. **Not fixed outside Y4's lane:** `glmer.linkinv` still uses
   `np.exp` for binomial-logit, poisson-log and Gamma-log (Y3 code); Y3's
   fixtures did not hit a differing value (few newdata rows), but
   predict(newdata, type="response")/simulate's `musim` for those families can
   be 1 ulp off R. Proposed fix: same one-line change as the NB branch.
3. **`refit()` state copy is unobservable here.** A fresh `merPredD` instead of
   `object@pp$copy()` gives identical bits on both datasets (PIRLS re-converges
   to the same fixed point). The copy is ported as R does, but no fixture
   distinguishes it; it is not counted as tested.
4. R's `optimize()` returns `f(val)` from one extra evaluation; optTheta's
   `lastfit` is that fit (stateful objective). Its `stopifnot(all.equal(...))`
   depends on it.
5. `predict(newdata=)` with `scale(HEIGHT)` raises NotImplementedError
   (pre-existing: makepredictcall not ported), so the newdata check runs on epil only.

## DESIGN decisions taken

- **API**: `glmer_nb(formula, data, interval=None, tol=5e-5, verbose=False,
  nb_control=None, initCtrl=None, **glmer_kwargs)`; `interval=None` = R's lazy
  `log(th) + c(-3, 3)`; a `family` kwarg is dropped, as R overwrites it.
  Options: (a) mirror R's `...` → glmer kwargs (chosen); (b) explicit glmer args.
- **NB family**: `GlmerFamily` gets an optional `theta` (default None);
  `negative_binomial(theta, link="log")` builds it with MASS's name. Options:
  (a) theta on the family value (chosen: R keeps `.Theta` in the family's
  environment, the C core takes it at construction); (b) a separate argument.
- **initCtrl**: a partial dict takes the defaults for missing keys
  (`limit=20, eps=2*tol, trace=verbose`); R would fail on a missing `eps`.
  `initCtrl["theta"]` re-enters `glmer_nb` exactly as R (finding 1).
- **control + nb.control**: R's `c(control, nb.control)` takes the first match
  of each name, and a merControl has every name, so `control` wins when given,
  else `nb_control`.
- **factory()**: the last refit's warnings are kept and re-issued once (R);
  shortcut: messages are not captured (no refit message seen in the fixtures).
- **refit for GLMMs** is `glmernb.refit_glmm(m, control)`, no newresp/newweights;
  `compare.refit` (lmer) is unchanged. A GLMM `refit()` dispatch is a follow-up.
- **verbose**: R `cat` → `sys.stdout`; R `message` → `driver.log` (stderr), as
  the rest of the package. `signif(t0)` in theta.ml's trace text uses printf
  `%.6g` (shortcut: nmath fprec can differ on exact decimal ties; text only).

## Shared-structure changes

- `glmer.GlmerFamily`: new optional field `theta: float | None = None`. Read by
  `glmer._theta`/`linkinv`/`as_family`, `prediction._simulate_glmm`,
  `inference._nb_theta`, `glmernb`. Existing positional construction unchanged.
- `glmer._mkGlmerMod`: `useSc` now from `hasNoScale` (R's `substr(, 1, 12)`), so
  `"Negative Binomial(…)"` counts as no-scale; `NO_SCALE` kept (unused) for importers.
- `glmer.as_family`: accepts an NB `GlmerFamily` with theta (links log/identity/sqrt).
- `inference.getME(m, "glmer.nb.theta")`: theta for an NB GLMM (was always NaN).
- `glmer_nb` results: `m.nevals` (R `attr(, "nevals")`) and `m.call["family"]`
  = `negative_binomial(exp(optimum))`.

## Not verified

- wheel build (scipy-openblas32): the NB tests are bitwise on the dev BLAS only.
- `refit_glmm` with `nAGQ = 0` / `nAGQ > 1`, weights/offset in glmer.nb, links
  other than log, `control=` passed through glmer.nb, verbose >= 2.
- theta.ml warnings ("estimate truncated at zero", "iteration limit reached") and
  dpsifn for `x <= 0` (not ported: raises NotImplementedError).
- `simulate` with prior weights ≠ 1 (warning path) for NB.

## Proposed doc changes

- AGENTS.md "Status": glmer.nb bitwise (theta trace, fit, post-fit).
- tests/fixtures/README.md: entry added (glmer_nb).

## DESIGN entry

```
## D33 — `DESIGN` Track Y4: glmer.nb `DECIDED`

`glmer_nb(formula, data, interval=None, tol=5e-5, verbose=False, nb_control=None,
initCtrl=None, **glmer_kwargs)` ports lme4 2.0-6 R/nbinom.R (glmer.nb, optTheta,
refitNB, setNBdisp, getNBdisp, est_theta) with MASS 7.3-65 theta.ml /
negative.binomial, R 4.5.3 optimize() (Brent_fmin + final f(val)), nmath
digamma/trigamma (dpsifn m=1) and rnbinom_mu, in lme4python/glmernb.py. The NB
family is a `GlmerFamily` with an optional `theta` (R keeps `.Theta` in the
family environment; the C core takes it at construction); `negative_binomial()`
builds MASS's name `Negative Binomial(<format(round(theta, 4))>)`. R's quirks
are kept: `initCtrl$theta` re-enters glmer.nb (its own poisson fit and
theta.ml) instead of skipping them; `c(control, nb.control)` means `control`
wins; factory() re-issues only the last refit's warnings. A partial `initCtrl`
takes the defaults for missing keys (R would fail). GLMM refit is
`glmernb.refit_glmm` (no newresp). Where R calls exp/log on vectors, use libm
(`math.exp`/`math.log`), not numpy (pitfall 115). Evidence:
tests/fixtures/glmer_nb (tools/gen_fixture_glmer_nb.R), tests/test_glmer_nb.py
(29 tests; devfun traces, theta iterations, fit, summary/print text, accessors,
simulate, verbose text: 0 ulps / byte-exact on grouseticks and MASS::epil).
```

## Pitfalls

```
## 114. glmer.nb's `initCtrl$theta` is not a start value

Only the `is.null(th)` branch sets `mc[[1]] <- lme4::glmer`; with a theta,
`eval(mc)` re-enters glmer.nb, which fits poisson, runs theta.ml and optTheta,
then the outer call runs optTheta again. **Check:** `attr(glmer.nb(..., initCtrl =
list(theta = 2)), "nevals")` is 11, but `trace("refitNB")` counts 21 refits.

## 115. numpy's exp/log are not R's (libm)

numpy's SIMD `np.exp` differs from R's `exp` on ~4.6% of `runif(1e5, -5, 5)`,
`np.log` on ~0.15%; `math.exp`/`math.log` match. **Check:** dump `x` and
`exp(x)` from R, compare `np.exp(x)` and `[math.exp(v) for v in x]` bitwise;
use libm per element wherever R calls exp/log (link inverses, theta.ml).

## 116. optimize() calls f once more at the minimum

`optimize()` is `val <- Brent_fmin(...); list(minimum = val, objective = f(val))`.
With a stateful objective (glmer.nb's optTheta keeps `lastfit`), the result is
that extra evaluation. **Check:** count calls of `f` in `optimize(f, c(0, 1))`:
Brent's evaluations + 1.

## 117. A faithful port step can be unobservable

refit() starts PIRLS from `object@pp$copy()`; a fresh merPredD gives the same
bits on the Y4 fits (PIRLS re-converges to the same fixed point). A passing
fixture then says nothing about that step. **Check:** mutate the step; if the
fixture still passes, record it as untested instead of verified.
```

## ROADMAP status

```
| WP-GLMM | 7 | glmer (families, PIRLS, nAGQ), glmer.nb | ✅ glmer core (Y1), driver (Y2), post-fit (Y3), glmer.nb (Y4: theta trace, fit, summary/print, accessors, simulate bitwise) |
| 12 | Y4 | WP-GLMM glmer.nb | glmer_nb bitwise vs R (grouseticks, MASS::epil, initCtrl, nb.control): every devfun call, theta iterations, fit, post-fit, verbose text; found: initCtrl$theta re-enters glmer.nb; numpy exp/log != libm (glmer.linkinv still uses np.exp for other families) |
```
