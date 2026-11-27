# Track G — verify the lmer branches nobody has run against R yet

Rules: `docs/tracks/COMMON.md` (read it first).

## Goal

DESIGN D10 lists driver branches that were ported but never run against R. For
each, in this order, find inputs (data, formula, `lmerControl`) for which a
genuine R `lmer(..., REML=False)` takes that branch, record R's trace and result
as a fixture, and make ours equal bitwise — fixing `lme4python/driver.py` where
it differs:

1. `check_boundary` adjustment (trace phase 7: a theta within `boundary.tol` of
   a bound).
2. An actual `restart_edge` restart (`bgrad < 0` -> second `optwrap`).
3. `use.last.params = TRUE`.
4. `checkConv` Hessian warnings (`check.conv.hess`) and `relTol`.
5. A check level `"stop"` (e.g. `check.conv.grad = "stop"` on a fit that does not
   converge): same error message as R.
6. NLopt status < 0 (D10 C7 shortcut: Python's nlopt raises and loses `x`).
7. nloptr's MAXTIME retry loop.

Items 6–7 may be impossible to trigger reproducibly (timing, roundoff). Then
analyse the R and nloptr source, explain exactly what our code does differently
and when it could matter, and leave a precise note; do not fake a fixture.

## Files you own

- The optimizer/convergence regions of `lme4python/driver.py`
  (`optimizeLmer`, `optwrap`, `nloptwrap`/nloptr, `deriv12`, `checkConv`,
  `check_boundary`); only fixes, minimal diffs (Tracks D/E/F edit other parts).
- `tests/test_branches.py`; generator `tools/gen_fixture_branches.R` (reuse
  Track C's tracing), fixture dirs `tests/fixtures/branches/<case>/`;
  `docs/tracks/TRACK_G_NOTES.md` (a table: branch, R inputs, status, evidence).

## Acceptance

1. Each reachable branch: devfun-call trace bitwise equal to R's, phases
   included; fit bitwise; warnings/messages/errors with R's text.
2. Each bug found: a test that failed before your fix (show it) and passes after.
3. Unreachable branches: analysis in notes with source lines.
4. A control per new test; all suites pass.
