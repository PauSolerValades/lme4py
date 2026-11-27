# Track D — REML

Rules: `docs/tracks/COMMON.md` (read it first).

## Goal

`lmer(formula, data)` with R's default `REML=True` works and equals R's REML
fit bit for bit, by porting lme4 2.0-6's REML path (no new C needed: the core
already has `lmer_setREML`, `ldRX2` and the REML branch of `Laplace`).
Find every place REML changes R's lmer path: `mkLmerDevfun` (`REML = p` passed to
`mkRespMod`), the deviance (REML criterion), `optimizeLmer`/`checkConv`,
`mkMerMod` (sigma with `n - p`, `REMLcrit`, `logLik` of a REML fit, `devcomp`),
and what R's accessors return for a REML fit (e.g. `deviance()` on a REML fit).

## Files you own

- REML regions of `lme4python/driver.py` (`lmer`'s REML handling,
  `mkLmerDevfun`'s REML pass, the REML parts of `mkMerMod`/`LmerMod`) and of
  `lme4python/modular.py` (`mkLmerConstruction`/`mkRespMod` REML, D9 B5).
- `tests/test_lmer_reml.py`; your generator `tools/gen_fixture_reml.R` and
  fixture dir `tests/fixtures/sleepstudy_reml/`; `docs/tracks/TRACK_D_NOTES.md`.
- You may update `test_REML_default_not_ported` in
  `tests/test_lmer_sleepstudy.py` (REML is no longer "not ported").

## Acceptance

1. sleepstudy REML: the devfun-call trace of `lmer(formula, data)` (default REML)
   equals R's genuine REML `lmer()` trace bitwise (length, phases, theta,
   deviance), like Track C's test.
2. Fit vs R, bitwise: fixef, theta, sigma, the REML criterion, logLik (as R
   reports it for REML), `ldRX2` at the optimum (first check of `ldRX2` vs R).
3. Track C's singular case under REML, same checks.
4. REML-specific behaviour of anything `LmerMod` exposes matches R (document
   what R does for each, e.g. deviance/logLik on a REML fit).
5. Control: e.g. passing `REML = 0` to the C core breaks test 1.
6. All suites pass.
