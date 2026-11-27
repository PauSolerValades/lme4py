# Track N — WP-DIAG: diagnostics

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures,
import check). Backlog: `docs/ROADMAP.md` WP-DIAG.

## Goal (in order, as many as you can verify)

1. `ranef(m, condVar=TRUE)`: conditional variances (`attr(, "postVar")`) as R,
   incl. several terms. Needs lme4 2.0-6's C++ `merPredD::condVar`, which Track A
   removed (`src/core/predModule.cpp` change log): port it back from upstream as
   verbatim as possible (change log entry) plus a C API entry mirroring CALLDEF
   `merPredDcondVar` (additive, bump `LME4_CAPI_VERSION`). This is porting
   upstream code, not changing core logic: allowed.
2. `hatvalues(m)`, `cooks.distance(m)`, `rstudent(m)`, `residuals(m, type=
   "pearson"/"deviance"/...)` as lme4 2.0-6 defines them for lmer fits.
3. `rePCA(m)`.
Not in scope: `influence()` (refits; Track M is changing refit code), plots.

## Ownership

`lme4python/accessors.py` (ranef condVar, residual types), new
`lme4python/diagnostics.py`, C: `src/core/predModule.{h,cpp}` (condVar port
only), `src/lme4_capi.h`, `src/capi/lme4_capi.cpp`, `lme4python/_capi.py`;
exports; tests `tests/test_diagnostics*.py`; generator
`tools/gen_fixture_diagnostics.R`; fixtures `tests/fixtures/diagnostics/<case>/`;
notes `docs/tracks/TRACK_N_NOTES.md`. Track M (anova/refit) runs in parallel.

## Acceptance

Genuine-R cases (sleepstudy ML/REML, a crossed, a nested, a `||` and a
covariance-structure model) bitwise; a control per mechanism; `make test` and
pytest pass; pyflakes + import check clean.
