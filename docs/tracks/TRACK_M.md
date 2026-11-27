# Track M — WP-CMP: model comparison (+ WP-INF multi-term follow-up)

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures).
Backlog: `docs/ROADMAP.md` WP-CMP — items in order, as many as you can verify.

## Goal

0. First, the WP-INF leftover now unblocked by Track J: `summary`/`print`/`coef`
   (and theta names) for models with several random-effects terms (currently
   raising in `lme4python/inference.py`), byte-exact text as D12.
1. `anova(m1, m2, ...)`: R's LRT table (refits REML fits with ML when R does,
   `refit=`), and its printed text as R's.
2. `update(m, formula/args)`, `refit(m, newresp)`, `refitML(m)`: R's semantics
   (refit reuses the fitted model's structure and starts from its theta).
3. `drop1(m)`; `anova(m)` for a single model (R's sequential F table).

## Ownership

New module `lme4python/compare.py`; `inference.py` (multi-term summary/print/coef
only); `driver.py` only where refit needs internals (small, logged); exports in
`__init__.py`; tests `tests/test_compare*.py`; generator
`tools/gen_fixture_compare.R`; fixtures `tests/fixtures/compare/<case>/`; notes
`docs/tracks/TRACK_M_NOTES.md`. Tracks K (data/weights; may add `lmer()` keyword
arguments) and L (predict/simulate) run in parallel.

## Acceptance

Per item: genuine-R cases incl. traced refits (devfun-call trace bitwise for the
refit, as `tests/test_lmer_sleepstudy.py`), tables and printed text vs R; a
control per mechanism; all suites pass; pyflakes clean.
