# Track L — WP-PRED: predict / simulate

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures).
Backlog: `docs/ROADMAP.md` WP-PRED — items in order, as many as you can verify.

## Goal

1. `predict(m)` with `re_form` = NULL (all random effects) / NA or `~0` (fixed
   only) / a sub-formula; `predict(m, newdata)` incl. new factor levels
   (`allow_new_levels`), factor/contrast handling of the new data as R
   (`model.frame` with the fit's terms, `xlev`), `type`; bitwise vs R.
2. `simulate(m, nsim, seed)`: **port R's RNG** (default `RNGkind`: Mersenne-Twister
   + Inversion normal, `set.seed` scrambling) so the same seed gives R's numbers
   bitwise; `use.u`, `re.form` as R.
3. `simulate.formula`, `mkDataTemplate`, `mkParsTemplate` if time allows.

## Ownership

New modules `lme4python/predict.py` (and e.g. `lme4python/rrng.py`); exports in
`__init__.py`; read-only use of `rformula` (model frame/matrix for newdata — add a
function there only if needed, logged under Shared-structure changes); tests
`tests/test_predict*.py`; generator `tools/gen_fixture_predict.R`; fixtures
`tests/fixtures/predict/<case>/`; notes `docs/tracks/TRACK_L_NOTES.md`.
Tracks K (data/NA/weights) and M (anova/update/refit) run in parallel.

## Acceptance

Per item: genuine-R cases (sleepstudy, a factor model, a crossed and a nested
model, newdata with an unseen level) bitwise; the RNG checked on many seeds and
lengths against R; a control per mechanism; all suites pass; pyflakes clean.
