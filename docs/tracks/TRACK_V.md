# Track V — E5: CHOLMOD error handler + C API warning channel (owner-approved)

Rules: `docs/tracks/COMMON.md`. This track **may change `src/`** (core, capi,
compat) and the Makefile, as approved by the owner for E5 only.
Read `docs/tracks/ESCALATION_U.md` (full analysis, option B) and DESIGN D6, D25.

## Goal (option B)

1. Install a CHOLMOD error handler on the `cholmod_common` the core uses, as R's
   Matrix stub does (`M_cholmod_start`, Matrix 1.7-5 `inst/include/Matrix/stubs.c`):
   status > 0 -> a warning with R's exact text
   `CHOLMOD warning '<msg>' at file '<file>', line <n>` (file path as R prints it,
   e.g. `Cholesky/t_cholmod_rowfac_worker.c`); status < 0 -> the C API call fails
   with `LME4_ERR_RUNTIME` and R's text `CHOLMOD error '<msg>' at file ..., line ...`
   instead of continuing (no NULL dereference: check status after CHOLMOD calls).
2. C API warning channel: e.g. `lme4_take_warnings()` (thread-local, drained per
   call), bump `LME4_CAPI_VERSION`; `_capi.py` turns each into `warnings.warn(text)`
   (C4) in the order R emits them (R warns twice per devfun call in the known case).
3. Turn `tests/test_leftovers.py`'s strict-xfail warning-parity test into a pass
   (fixture `tests/fixtures/leftovers/cholmod_notposdef/`), and add a test for the
   error path (e.g. a forced CHOLMOD failure via a test-only hook or a C test).
4. Everything else must stay bitwise identical: full `make test` and pytest (incl.
   `-m slow` if time allows).

## Ownership

`src/core/*`, `src/capi/*`, `src/lme4_capi.h`, `src/compat/*` (if needed),
`Makefile`, `lme4python/_capi.py`, tests (`tests/test_cholmod_handler*.py`,
`tests/c/`), notes `docs/tracks/TRACK_V_NOTES.md`. No other track runs.

## Acceptance

Warning text byte-equal to R's (count and order per devfun call); error path
returns an exception with R's text; no other bits change; pyflakes + import check.
