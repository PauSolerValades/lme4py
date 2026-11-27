# Track P — WP-OPT: optimizers

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures,
import check). Backlog: `docs/ROADMAP.md` WP-OPT.

## Goal (in order, as many as you can verify)

1. `lmerControl(optimizer="bobyqa")` for `lmer()` itself (Track M ported minqa's
   BOBYQA for refitML, DESIGN D17; wire it through `optimizeLmer`/`optwrap` with
   R's `optCtrl` handling, incl. optwrap's bobyqa defaults like `rhobeg`/`rhoend`).
2. `optimizer="Nelder_Mead"`: lme4's own C++ Nelder-Mead (upstream
   `src/optimizer.{h,cpp}` + its CALLDEF entries `NelderMead_*`): port verbatim
   with a change log, additive C API (bump `LME4_CAPI_VERSION`) — porting
   upstream code is allowed; `R/NelderMead`'s R wrapper as R.
3. `optimizer="nlminbwrap"` (R `stats::nlminb`, PORT library): port if feasible;
   if it needs a large Fortran library, stop that item and record size/effort
   (not an escalation unless a dependency would be needed).
4. `start=` (theta / list(theta=)), `verbose=` (R's printed lines).
5. `allFit(m)` over the optimizers available (R's table of results).
`optimx` (separate CRAN package): not in scope; record as such.

## Ownership

`lme4python/driver.py` optimizer regions (`optimizeLmer`, `optwrap`, control),
new optimizer modules, C: `src/core/optimizer.*` (new, ported), `src/lme4_capi.h`,
`src/capi/lme4_capi.cpp`, `lme4python/_capi.py`, `Makefile` (append the new
source to the core objects only); tests `tests/test_optimizers*.py`; generator
`tools/gen_fixture_optimizers.R`; fixtures `tests/fixtures/optimizers/<case>/`;
notes `docs/tracks/TRACK_P_NOTES.md`. Tracks N and O run in parallel.

## Acceptance

Per optimizer: genuine-R `lmer()` traces (devfun-call trace bitwise, as
`tests/test_lmer_sleepstudy.py`) and fits on sleepstudy ML/REML and a second
shape; a control per mechanism; all suites + pyflakes + import check clean.
