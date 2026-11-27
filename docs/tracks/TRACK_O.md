# Track O — WP-CI: confidence intervals

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures,
import check). Backlog: `docs/ROADMAP.md` WP-CI.

## Goal (in order, as many as you can verify)

1. `confint(m, method="Wald")` (incl. R's NA rows for the variance parameters,
   `parm=`, `level=`, row names as R: `.sig01`, `.sigma`, `(Intercept)`, ...).
2. `profile(m)` and `confint(m, method="profile")` — R's default method: port
   lme4 2.0-6 `profile.merMod` (devfun2, varianceProf, the zeta computation) and
   the spline interpolation R uses (`stats::spline`/`backSpline`/`splines`), so
   the intervals are bitwise R's.
3. `bootMer(m, FUN, nsim, seed)` and `confint(m, method="boot")` (uses Track L's
   R RNG `lme4python.rrng` and `simulate`, Track M's `refit`): bitwise with R for
   the same seed (percentile type as R's default).

## Ownership

New module `lme4python/confint.py` (and e.g. `lme4python/profile.py`); exports;
read-only use of `driver`/`compare`/`prediction` (log any change under
Shared-structure changes); tests `tests/test_confint*.py`; generator
`tools/gen_fixture_confint.R`; fixtures `tests/fixtures/confint/<case>/`; notes
`docs/tracks/TRACK_O_NOTES.md`. Tracks N (diagnostics) and P (optimizers) run in
parallel.

## Acceptance

Genuine-R cases (sleepstudy ML and REML, a `(1|g)` model, a crossed model, a
singular fit for profile's boundary handling) bitwise, incl. the profile table;
a control per mechanism; `make test`, pytest, pyflakes + import check clean.
