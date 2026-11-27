# Track I — WP-FIX: fixed-effects formula breadth

Rules: `docs/tracks/COMMON.md` (read it first, incl. Escalation). Backlog:
`docs/ROADMAP.md` WP-FIX — do its items in order, as many as you can verify.

## Goal

Port R's `terms.formula` / `model.frame` / `model.matrix` semantics for the
**fixed-effects part** of lmer formulas: interactions (`*`, `:`, `^`), no
intercept (`0+`, `-1`), term subtraction, `I()` and arithmetic, math functions on
covariates and the response, `poly` (orthogonal as R), `scale`, ordered factors and
other contrasts (needs explicit levels in the input: D9 B2 "later" = duck-typed
pandas Categorical — `categories`/`ordered` read via duck typing, **no pandas
dependency**), `.`, `offset()` terms, logical covariates. Column names and order
exactly as R's `model.matrix`.

## Ownership

- `lme4python/modular.py`: the **fixed-part** functions (fixed-term parsing,
  model matrix / contrasts, column typing). Track J edits the random-effects
  (bar) functions of the same file in parallel: keep the top-level formula
  splitting as is, or change it minimally and log it.
- Tests `tests/test_fixed_formula*.py`; generator `tools/gen_fixture_fixed.R`;
  fixtures `tests/fixtures/fixed/<case>/`; data CSVs `tests/data/` (new files
  only); notes `docs/tracks/TRACK_I_NOTES.md`.

## Acceptance

1. Per feature: an R case (lme4 or base-R dataset) where `lFormula`'s `X` (values,
   column names, order) equals R's exactly, and the full `lmer` fit
   (devfun-call trace and fit) is bitwise R's — as `tests/test_shapes.py` does.
2. Unsupported features still raise `NotImplementedError` naming the feature.
3. A control per mechanism (e.g. wrong contrast, wrong interaction order); all
   suites pass.
