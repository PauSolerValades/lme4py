# ESCALATION U — CHOLMOD error-handler parity (DESIGN D6 open)

## Question

R's lme4 reaches CHOLMOD with an *error handler* installed; our core calls plain
`cholmod_start` (handler NULL). Should the core install a handler that reproduces
R's behaviour (CHOLMOD warnings -> Python warnings with R's text; CHOLMOD errors ->
an exception instead of a crash), and if so, how is it exposed through the C API?

## Why a human is needed

It is a change to the C++ core / C API (`src/`), which the tracks may not make
(COMMON.md: "a change to the C++ core's logic ... escalate"). The minimal fix also
adds a warning channel to the C API (D6 says: "add `lme4_last_warning()` + version
bump when the glue needs one"), and decides what users see (a new warning).

## Findings (analysis; sources: Matrix 1.7-5, lme4 2.0-6, CHOLMOD 5.2.0 vendored)

1. **What R installs.** lme4's `lme4CholmodDecomposition` derives from RcppEigen's
   `CholmodDecomposition`, whose constructor calls `R_MATRIX_CHOLMOD(start)` =
   `M_cholmod_start` (Matrix `inst/include/Matrix/stubs.c:536-545`): it calls Matrix's
   registered `cholmod_start` (plain SuiteSparse, `init.c` RREGDEF) and then sets
   `Common->error_handler` to the stub's handler (`stubs.c:519-533`):
   `status < 0` -> `Rf_error("CHOLMOD error '%s' at file '%s', line %d")`,
   `status > 0` -> `Rf_warning("CHOLMOD warning '%s' at file '%s', line %d")`.
   (Matrix's own `R_cholmod_start` in `src/cholmod-common.c:1102` installs a similar
   handler for Matrix's *own* common; lme4 does not use that one.)
2. **Printing is off in both builds.** Matrix and our Makefile compile SuiteSparse
   with `-DNPRINT`, so `cholmod_error` prints nothing; the handler is the only
   difference. Our `Common->status` is set, and nothing reads it.
3. **Warnings (status > 0) — reproducible difference.** `CHOLMOD_NOT_POSDEF` (1) is
   raised in `t_cholmod_rowfac_worker.c:449` when a pivot `d <= 0` (LL'). For
   `A = LamtUt LamtUt' + I` that is impossible in exact arithmetic (eigenvalues >= 1),
   but rounding makes it happen when `Lambda Z'` is (near) rank 1 at huge theta, e.g.
   sleepstudy `(Days|Subject)` at theta = (0, 1e20, 1e20) or (0, 1e10, 3e10): R
   warns **twice per devfun call** (merPredD factorizes L twice per call)
   `CHOLMOD warning 'not positive definite' at file 'Cholesky/t_cholmod_rowfac_worker.c', line 449`
   and returns NaN; we return the same NaN, silently. Values, NaN and R's later
   "Downdated VtV is not positive definite" errors are equal (fixture
   `tests/fixtures/leftovers/cholmod_notposdef/`, test
   `tests/test_leftovers.py::test_cholmod_not_posdef_values_as_R`; the warning
   parity test is `xfail(strict=True)` until this is decided).
   NaN/Inf theta do **not** warn (NaN pivots pass `d <= 0`), in R or here (checked).
   `CHOLMOD_DSMALL` (2) needs `Common->dbound > 0`, which lme4 never sets.
4. **Errors (status < 0).** Only out-of-memory / integer overflow / invalid input are
   possible from lme4's calls (inputs are built by lme4). R: an R error
   `CHOLMOD error 'out of memory' at file ..., line ...`. Ours: CHOLMOD returns
   NULL/FALSE; `lme4CholmodDecomposition::factorize_p` ignores it (as upstream does,
   R never gets there) and `solveInPlace` dereferences a NULL `x_cd` -> **segfault**
   of the Python process instead of an exception. Not reproduced (needs memory
   exhaustion on a huge model).
5. When it matters: only at numerically degenerate theta (an optimizer pushing theta
   to ~1e10 with a zero leading element) or memory exhaustion. Two attempts to reach
   it from a genuine `lmer()` on perfect-fit data (residual -> 0) did not trigger it.

## Options

A. **Leave as is** (document). Consequence: identical numbers; R's rare CHOLMOD
   warnings are missing; an out-of-memory CHOLMOD failure crashes Python.
B. **Handler in the core + C API warning channel** (recommended). In
   `src/capi` (where the `cholmod_common` is created via Eigen's constructor) set
   `cholmod().error_handler` to a C function that: for `status > 0` appends R's text
   `CHOLMOD warning '<msg>' at file '<file>', line <n>` to a thread-local warning list;
   for `status < 0` records `CHOLMOD error '...'` and the C API returns
   `LME4_ERR_RUNTIME` with that message (checked after each CHOLMOD call, or by
   throwing from the handler, which is safe in C++ only if CHOLMOD is compiled with
   exceptions enabled — prefer checking `Common->status` after `factorize_p`/`solve`).
   Add `lme4_last_warnings()` (or `lme4_take_warnings`) and bump `LME4_CAPI_VERSION`;
   `_capi.lmer_Deviance` turns each into `warnings.warn(text)` (C4: R warning ->
   `warnings.warn`). `__FILE__` must read `Cholesky/t_cholmod_rowfac_worker.c` as in
   R: compile the CHOLMOD sources from inside `vendor/suitesparse/CHOLMOD` or strip
   the prefix in the handler. Consequence: byte-equal R warnings; no segfault on
   CHOLMOD failure; touches `src/` and the Makefile (owner).
C. **Python-side only**: after each devfun call read `Common->status` through a new
   getter and warn. Consequence: still a C API addition; loses the per-call count
   (R warns twice) and the file/line, and cannot prevent the NULL dereference.

## Recommendation

B, with the status check after each CHOLMOD call (no C++ exception through C code).
Then remove the `xfail` from `test_cholmod_warnings_as_R` (it already compares the
warning text and count with R's).

## Evidence

- `tools/gen_fixture_leftovers.R` (`cholmodCase`), fixture
  `tests/fixtures/leftovers/cholmod_notposdef/cholmod.txt`: R's devfun values and
  warnings at 5 theta (2 warn, 2 R errors, 1 normal).
- `/tmp/lme4venv/bin/python -m pytest -q tests/test_leftovers.py -k cholmod`:
  values pass; warnings `xfailed` (we emit none, R two per call).
- Source lines: Matrix `inst/include/Matrix/stubs.c:516-545`, `src/init.c` (RREGDEF of
  plain `cholmod_start`), `src/cholmod-common.c:1090-1117`; CHOLMOD
  `Utility/t_cholmod_error.c` (NPRINT, handler call), `Cholesky/t_cholmod_rowfac_worker.c:449`;
  ours `src/core/lme4CholmodDecomposition.h` (`factorize_p` ignores the status,
  `solveInPlace` dereferences a NULL result).
