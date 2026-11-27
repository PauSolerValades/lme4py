# Track E — accessors: ranef, VarCorr, fitted, residuals

Rules: `docs/tracks/COMMON.md` (read it first).

## Goal

Port lme4 2.0-6's `ranef()` (conditional modes; `condVar = FALSE` only),
`VarCorr()` (std devs and correlations per random-effects term, plus the
residual std dev), `fitted()` and `residuals()` (lmer's default type) for
`LmerMod`, as close to R's computation as possible (same operations in the same
order where it decides the last bits).

Results are dataclasses (D3), shaped after R's objects (e.g. `ranef` is a list
of data frames: rows = levels named by level, columns = terms). Choose the
Python shape closest to R that is natural in Python, mark it `DESIGN` in your
notes with alternatives. No pandas dependency (D9 B1); numpy only.

## Files you own

- New module `lme4python/accessors.py`; their exports in
  `lme4python/__init__.py`.
- In `lme4python/driver.py`, only what accessors need stored on `LmerMod` (e.g.
  the state R reads from `pp`/`resp`: `u`, `b`, `mu`, flist/cnms metadata...):
  add fields in one small, clearly marked block of `mkMerMod`/`LmerMod`; do not
  restructure them (Track D edits REML parts of the same functions).
- `tests/test_accessors.py`; generator `tools/gen_fixture_accessors.R`, fixture
  dir `tests/fixtures/sleepstudy_accessors/`; `docs/tracks/TRACK_E_NOTES.md`.

## Acceptance

1. For the sleepstudy ML fit and Track C's singular case: `ranef`, `VarCorr`
   (sd, correlations, residual sd), `fitted`, `residuals` equal R's
   **bitwise**, including names/order of levels and terms. Where bits differ,
   find the operation-order cause and either mirror R's order or document why
   it cannot be (with ulps).
2. Shapes and names match R's (levels as R prints them, term names like
   `(Intercept)`, `Days`).
3. Control: perturbing one fitted value in R's fixture makes the tests fail.
4. All suites pass.
