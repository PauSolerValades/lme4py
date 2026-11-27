# Track H — WP-INF: inference & summary

Rules: `docs/tracks/COMMON.md` (read it first, incl. Escalation). Backlog:
`docs/ROADMAP.md` WP-INF — do its items in order, as many as you can verify.

## Goal

The things users read after fitting, bitwise equal to R where numeric:
`vcov`, `summary` (object + R's printed text), `print`, `coef`, `nobs`, `ngrps`,
`df.residual`, `AIC`/`BIC`/`logLik` df, `isSingular`, `getME` (common names),
`formula`/`model.matrix`/`model.frame`, `methTitle`, ... (ROADMAP WP-INF 1–7).

Printed text: aim for R's exact text (same numbers formatted as R's
`format`/`printCoefmat` do). If exact text is out of reach for a piece, keep the
numbers exact, document the text difference, and move on (not an escalation).

## Ownership

- New module `lme4python/inference.py` (or a few modules); exports in
  `lme4python/__init__.py`.
- Additive C API entries mirroring lme4's CALLDEF (`merPredDunsc`, `merPredDRX`,
  `merPredDRXdiag`, ... as needed): `src/lme4_capi.h`, `src/capi/lme4_capi.cpp`,
  `lme4python/_capi.py`; bump `LME4_CAPI_VERSION`. Core logic unchanged.
- `LmerMod`: add fields only in one new marked block (other tracks edit nearby).
- Random-effects parts of `summary` for models with several terms depend on
  multi-term `VarCorr` (Track J, in parallel): support one term; raise
  `NotImplementedError` naming WP-RE for more.
- Tests `tests/test_inference*.py`; generator `tools/gen_fixture_inference.R`;
  fixtures `tests/fixtures/inference/<case>/`; notes `docs/tracks/TRACK_H_NOTES.md`.

## Acceptance

1. Each item: R fixture from genuine R calls on sleepstudy ML and REML fits plus
   at least one other single-term shape case; values bitwise (print ulps when not).
2. `summary`/`print` text compared with R's `capture.output` (exact, or
   documented differences).
3. A control per new check; all suites pass.
