# Track U — leftovers sweep

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures,
import check). Context: `docs/ROADMAP.md` open items, DESIGN D12–D24.

## Goal (in order, as many as you can verify)

1. `predict(m, se.fit=TRUE)` as lme4 2.0-6 supports it (check which cases R
   allows; same values and errors as R).
2. WP-INF leftovers (DESIGN D12, Track H notes): `terms(m)` (incl. `fixed.only`,
   `random.only`), `str()`-like summaries only if R-defined for merMod, the
   remaining `getME` names (`L`, `ST`, `Tlist`, `Ztlist`, `mmList`, `devfun`,
   `devarg`, ...) where a Python representation is clear (else DESIGN note),
   `vcov(full=TRUE)`, `model.matrix` attributes (`assign`, `contrasts`).
3. Trace hook thread-safety (DESIGN D10 C5 shortcut): `contextvars` instead of
   module globals, behaviour unchanged.
4. CHOLMOD error-handler parity (DESIGN D6 open): analyse what R's Matrix
   installs (`M_cholmod_start`, Matrix 1.7-5 `cholmod-common.c`) vs our plain
   `cholmod_start`, and when it matters. Code changes in `src/`/`vendor/`:
   ESCALATE with options instead of changing them.

## Ownership

`lme4python/prediction.py` (se.fit), `inference.py` (WP-INF leftovers),
`driver.py` (trace hook only); tests `tests/test_leftovers*.py`; generator
`tools/gen_fixture_leftovers.R`; fixtures `tests/fixtures/leftovers/<case>/`;
notes `docs/tracks/TRACK_U_NOTES.md`. No other track runs in parallel.

## Acceptance

Genuine-R cases bitwise / byte-exact; a control per mechanism; the Track T
matrix still passes; `make test`, pytest, pyflakes + import check clean.
