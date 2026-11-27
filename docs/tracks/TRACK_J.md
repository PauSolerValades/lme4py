# Track J — WP-RE: random-effects breadth

Rules: `docs/tracks/COMMON.md` (read it first, incl. Escalation). Backlog:
`docs/ROADMAP.md` WP-RE — do its items in order, as many as you can verify.

## Goal

1. Multi-term `ranef` and `VarCorr` (crossed, nested, `||`, several terms per
   factor): R's order, names (incl. R's names for repeated factors) and values,
   bitwise; also R's `as.data.frame(VarCorr(m))` as a table. Remove the
   "one term only" `NotImplementedError` from `lme4python/accessors.py` once
   verified (DESIGN D9 merge decision).
2. `(0 + x | g)`, `(x1 + x2 | g)`, numeric transforms in random terms.
3. Factors inside random terms: `(f | g)`, `(0 + f | g)`.
4. lme4 2.x covariance structures `diag()`, `cs()`, `ar1()`: `mkTheta`/`mkPar`,
   lower bounds, `VarCorr` for them.

## Ownership

- `lme4python/modular.py`: the **random-effects** (bar) functions (`mkBlist`,
  `mkReTrms`, covariance helpers, bar parsing). Track I edits the fixed-part
  functions of the same file in parallel: keep the top-level formula splitting
  as is, or change it minimally and log it.
- `lme4python/accessors.py`; `mkTheta`/`mkPar` in `lme4python/driver.py`.
- Tests `tests/test_random_terms*.py`; generator `tools/gen_fixture_random.R`;
  fixtures `tests/fixtures/random/<case>/`; data CSVs `tests/data/` (new files
  only); notes `docs/tracks/TRACK_J_NOTES.md`.

## Acceptance

1. Per item: R cases where `lFormula` arrays, the devfun-call trace and the fit
   are bitwise R's (as `tests/test_shapes.py`), and accessors equal R's bitwise
   (as `tests/test_accessors.py`), including the existing shapes cases.
2. A control per mechanism; all suites pass.
