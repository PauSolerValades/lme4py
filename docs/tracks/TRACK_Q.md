# Track Q — follow-ups left by earlier tracks

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures,
import check). Context: `docs/ROADMAP.md` (status column), DESIGN D12–D18.

## Goal (in order, as many as you can verify)

1. `influence(m)` and what builds on it for lmer fits (lme4 2.0-6
   `influence.merMod`: leave-one-group/obs-out refits; uses Track M's `refit`),
   plus `cooks.distance`/`dfbeta(s)` variants that need it.
2. `predict(m, newdata)` with K's data handling: use `rformula.data_column`
   (duck-typed categorical levels, NA as R: `na.action = na.pass` default of
   predict), replacing `modular._column` in `prediction.py` (DESIGN D16 follow-up);
   remove `_column` if nothing else uses it.
3. `summary`/`print` text for fits with `weights`, `offset`, `subset`,
   `na.action` (the extra lines and fit warnings R prints; D12/D15 open items),
   byte-exact.

## Ownership

`lme4python/diagnostics.py` (influence), `prediction.py` (newdata path),
`inference.py` (print lines), `modular.py` (`_column` removal only); tests
`tests/test_followups*.py`; generator `tools/gen_fixture_followups.R`; fixtures
`tests/fixtures/followups/<case>/`; notes `docs/tracks/TRACK_Q_NOTES.md`.
Tracks O (confint) and P (optimizers, driver) run in parallel.

## Acceptance

Genuine-R cases bitwise / byte-exact; a control per mechanism; `make test`,
pytest, pyflakes + import check clean.
