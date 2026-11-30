# Track Z1 notes — GLMM inference: `profile`, `bootMer`, `confint` (profile/boot), `refit(newresp)`

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.

Tests: `zig build && zig build test && /tmp/lme4venv/bin/python -m pytest -q` (Z1 alone: `tests/test_glmm_inference.py`, 58 tests, ~28 s)
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_glmm_inference.R`

**Escalated first:** `docs/tracks/ESCALATION_Z1.md`. In R, `profile()` / `confint()` /
`getME(m, "devfun")` on a glmer fit overwrite the fit's own `Lambdat` (afterwards
`ranef(m)` is all zeros in R). lme4python keeps the fit unchanged (option A, consistent
with D9); the owner decides whether to reproduce R.

## Result

lme4 2.0-6's GLMM inference paths, bitwise (0 ulps) vs genuine R, names and order
included, R's warnings/messages/errors (and C++ console text) in order:

| what | cases (fixture `tests/fixtures/glmm_inference/<case>`) |
|---|---|
| `refit(m, simulate(m, seed = 7))` — fixef, theta, beta, optinfo val/feval, logLik, deviance, u, lme4 messages | cbpp nAGQ 0/1/2 (two-column binomial), cbpp proportion + `weights = size`, grouseticks poisson, epil `glmer.nb` |
| `bootMer(m, FUN, nsim, seed, use.u)` — `t0`, `t`, `.Random.seed`, `mle`, message tables | the same 6 fits; `use.u = TRUE` on cbpp nAGQ 1 and the weighted fit |
| `confint(<bootMer>, type = perc/norm/basic)` incl. "extreme order statistics" warnings | every bootMer above |
| `confint(m, method = "boot", nsim, seed, boot.type)` — message + warnings | cbpp nAGQ 1 and grouseticks (perc/basic/norm), cbpp nAGQ 0 (perc) |
| `profile(m)` — every row of the table, `.par`, lower/upper, spline names, `confint(<thpr>)` | cbpp nAGQ 1 (default; `which = "beta_", alphamax = 0.05, maxpts = 8`; `which = "theta_", delta = 0.3`; `which = c("period3", ".sig01")`), grouseticks (default), cbpp nAGQ 2 (`which = c(".sig01", "period4")`), epil NB (`theta_`) |
| `varianceProf` / `logProf` of a GLMM profile (+ confint) | cbpp nAGQ 1 |
| `confint(m)` (profile) and `confint(m, parm = "beta_", level = 0.9)` | cbpp nAGQ 1, grouseticks |
| R's errors | nAGQ 0: `profile`/`confint` print `(5!=1)` (C++ stdout) then fail with `theta size mismatch`; Gamma: `can't (yet) profile GLMMs with non-fixed scale parameters` |
| `getME(m, "devfun")` for a GLMM (two consecutive calls) | cbpp nAGQ 0 and 1 |
| R's `rpois` (mu >= 10) on 3100 values; R's `var()` on 400 random vectors | `rng_var` |

The generator is byte-identical on re-run (checked twice: `md5sum` of every file).

## What was ported / changed

- `profiling.py`: `devfun2`'s GLMM branch (`Devfun2Glmm`, `devfun2_glmm`) and
  `glmer_devfun` (= R's `getME(m, "devfun")` for a GLMM: `mkGlmerDevfun(frame, X,
  reTrms with the fit's theta, family, nAGQ, control = glmerControl(compDev, tolPwrss))`);
  `profile()` takes R's GLMM branches: `useSc = isLMM`, no `.sigma` bound,
  `npar1 = nptot` (fixed effects profiled in the main loop), rows without
  `pp$beta(1)`, no separate fixed-effect loop, R's stop for scale families.
- `glmernb.refit_glmm(m, control, maxit, newresp, na_attr)`: `refit.merMod`'s
  `newresp` path (frame column replaced, `mkRespMod(frame, family)`, the two-column
  binomial `ntot` branch, length check); `compare.refit` dispatches GLMMs to it.
- `bootmer.bootMer`: `mle$beta = getME(x, "beta")`; `ss[[i]]` via
  `prediction.sim_list` (a binomial two-column simulation is one n x 2 matrix).
- `confint.confint(method = "boot")`: R's `bootFun` `useSc = !(isGLMM && hasNoScale)`.
- `inference._devfun`: `getME(m, "devfun")` of a GLMM -> `profiling.glmer_devfun`.
- Fixes in shared code found by the fixtures (each with a control):
  1. `rrng._rpois_scalar`: Step Q used `u = 0.0` instead of Step S's uniform
     (rpois for mu >= 10 left R's stream on rejections; grouseticks bootMer rows 4, 9-17
     and the NB bootMer differed). 3100-value R fixture + control.
  2. `driver._r_var`: R's cov.c declares `xxm` LDOUBLE, so `xx[k] - xxm` is a long
     double subtraction (was double): 1 ulp in a `norm` boot CI. 400 random vectors from
     R + control. Callers: bootMer's `norm`, allFit's sd, lmer `(1|f)` start values,
     `check.scaleX` sd — full suite unchanged.
  3. `glmer()` stored `control = glmerControl()` in `m.call` even when not given;
     R's `x@call$control` is NULL then. bootMer passes it to refit, whose
     "control given" branch takes the fit's optimizer control (nAGQ 0: bobyqa's
     stored control) -> every nAGQ 0 replicate differed by ~1e-7. Now only when given.

## Findings

- **R's GLMM profile corrupts the fit** (ESCALATION_Z1): `getME(object, "Lambdat")`
  is passed uncopied to `merPredD$new`, whose `setTheta` writes into it. Profiles and
  `put_devfun` are therefore generated *after* the bootstraps in the fixture generator.
- **nAGQ = 0 cannot be profiled in R**: `getME(m, "devfun")` is then the theta-only
  devfun, and devfun2 hands it (theta, beta): the C++ prints `(5!=1)` and throws
  `theta size mismatch` at profile's base check. Reproduced (fd 1 text + error).
- **profile's optimizer for a GLMM** is the fit's stage-2 optimizer (`Nelder_Mead`,
  control `verbose = 0` after dropping `xst`/`xt`).
- `refit()`'s two-column branch computes `newresp[, 1]/ntot` only for a length check;
  the response used is the frame's (already replaced) one. `rr$setWeights(ntot)` equals
  mkRespMod's weights unless prior weights were given.
- Unobservable steps (pitfall 117): skipping profile's base-check `dd()` call leaves the
  GLMM profile bitwise unchanged; R's bootFun dropping sigma for a no-scale GLMM is
  unobservable (sigma(x) = 1, the extra value is dropped by the names).
- lmer fits also store `control` in `m.call` when not given (driver.lmer); R's is NULL.
  Harmless today (refit then uses the fit's nloptwrap control `print_level = 0`, the
  default), but differs for an `lmer` fit refitted after other optimizers. Not changed
  (not this track's lane); proposed: store it only when given, as glmer now does.

## DESIGN decisions taken

- **Z1-1 fit not mutated by profile** (ESCALATION_Z1, option A): GLMM devfun2 builds its
  pp on copies (D9), unlike R. Escalated.
- **Z1-2 binomial matrix simulations** in `SimFrame` stay flattened (Y3:
  `sim_k.<col>` columns); `prediction.sim_list(sf)` gives R's `ss[[k]]` (n x 2 matrix),
  used by `refit` and `bootMer`. `refit(m, <n x 2 ndarray or RMatrix>)` accepted.
- **Z1-3 not ported** (NotImplementedError naming the gap): factor (`RFactor`)
  binomial `newresp`; `newweights`; a two-column binomial `newresp` on a fit with
  prior weights (R's `rr$setWeights(ntot)` would need C API `lm_setWeights`).

## Shared-structure changes

- `m.call["control"]` of a **glmer** fit: present only when the user passed `control`
  (was always). Readers: `bootMer` (refit control), `update`/`allFit` (lmer only today).
- `compare.refit(m, newresp)` for a GLMM -> `glmernb.refit_glmm(m, control, newresp=,
  na_attr=)`; the refitted model's `frame` holds the new response and `lf.y` is the new
  response (so a refit of a refit / its profile sees it).
- New `prediction.sim_list(sf) -> list[(name, value)]`.
- `getME(m, "devfun")` for a GLMM: a fresh devfun (R's), no longer the lmer one.
- `profiling.devfun2(m)` returns a `Devfun2Glmm` for a GLMM (`d0`, `np_`, `nf`, ...).
- `rrng.rpois` and `driver._r_var` now give R's bits (see fixes).

## Not verified

- bootMer runs that fail or warn for a GLMM (no fixture had factory messages); NB / poisson
  with `use.u = TRUE`; `re.form` in bootMer.
- `prof.scale = "varcov"`, `signames = FALSE`, `parallel`, `verbose` (still NotImplementedError,
  as for lmer); structured covariances (`cs`/`ar1`) in GLMM profiles; GLMMs with several
  random-effects terms or correlated terms (only `(1 | g)` fitted here).
- R's "NAs detected in profiling" / non-monotonic-profile warnings for a GLMM (none occurred).
- Wheel BLAS (scipy-openblas): not run; the GLMM paths use `X @ spars` in the devfun (Y2).

## Proposed doc changes

- DESIGN D23x O7 / D31: GLMM profile/bootMer/confint now implemented (see D34 below).
- ROADMAP WP-CI: add GLMM; WP-GLMM: inference done.

## DESIGN entry

## D34 — `DESIGN` Track Z1: GLMM inference (profile, bootMer, confint, refit newresp) `DECIDED`

`profile`, `confint(method = "profile" | "boot")`, `bootMer` and `refit(m, newresp)`
for glmer / glmer.nb fits port lme4 2.0-6's GLMM branches: devfun2 over
`getME(m, "devfun")` (= a fresh `mkGlmerDevfun` at the fitted theta; nAGQ 0 gives R's
`theta size mismatch` error), fixed effects profiled in the main loop, the fit's stage-2
optimizer; refit's `newresp` path incl. the two-column binomial branch; bootFun without
sigma for no-scale families. Bitwise vs R (tests/test_glmm_inference.py, fixtures
glmm_inference/, tools/gen_fixture_glmm_inference.R): cbpp nAGQ 0/1/2, weighted
proportions, grouseticks poisson, epil glmer.nb. Fixed on the way: `rpois` Step Q
uniform, `var()`'s long double deviations, glmer's `call$control` (only when given).
- **Z1-1** R's GLMM devfun2 writes into the fit's own `Lambdat` (after `confint(m)`,
  R's `ranef(m)` is 0); Python copies (D9) — ESCALATION_Z1, owner to confirm.
- **Z1-2** binomial matrix simulations: `prediction.sim_list(sf)` = R's `ss[[k]]`.
- **Z1-3** not ported: factor `newresp`, `newweights`, two-column `newresp` with prior
  weights (needs C API `lm_setWeights`).

## Pitfalls

## 118. A getter can hand the C++ the fit's own buffer

`getME(m, "devfun")` of a glmer fit builds a new merPredD on `getME(m, "Lambdat")`
uncopied; every `setTheta` of `profile()`/`confint()` writes into the fit, and R's
`ranef(m)` is then 0. A fixture taken after a profile records the corrupted state.
**Check:** `ranef(m)` before and after `profile(m, which = "theta_")` in R.

## 119. An LDOUBLE variable makes the subtraction long double too

cov.c declares the mean `xxm` LDOUBLE, so `var()`'s `(xx[k] - xxm)` is a long double
subtraction, not a double one squared in long double: 1 ulp in boot's `norm` CI.
**Check:** `var()` on hundreds of random vectors (n = 2..40) vs R.

## 120. A rejection step can reuse an earlier draw

`rpois` (mu >= 10) Step Q tests the uniform drawn in Step S; a port passing 0 matches
R until the first rejection, then the counts (not the stream position) differ.
**Check:** `rpois` on thousands of mu in [10, 60] vs R.

## 121. A stored call must hold what the user typed, not the defaults

R's `x@call$control` is NULL when control was not given; `refit(control = <given>)`
takes another branch (the fit's optimizer control). Storing the default made every
nAGQ 0 bootstrap replicate differ by ~1e-7.
**Check:** `x@call$control` in R for a default fit; bootMer with an optimizer whose stored
control is not its default (bobyqa).

## ROADMAP status

- WP-CI: ✅ GLMM `profile` (+ `which`/`alphamax`/`delta`/`maxpts`, varianceProf/logProf),
  `confint(method = "profile" | "boot")` all boot types, `bootMer` (Track Z1).
- WP-GLMM: ✅ `refit(m, newresp)` (binomial two-column/weights, poisson, NB, nAGQ 0/1/2),
  `getME(, "devfun")` for GLMMs (Z1). ⛔ ESCALATION_Z1 (R's profile side effect).
