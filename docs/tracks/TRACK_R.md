# Track R — WP-HARD: large models and engine paths not yet exercised

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures,
import check). Context: DESIGN D4 (CHOLMOD: supernodal and METIS reachable,
`src/compat/R_ext/Random.h` is a fixed-seed shim, not R's RNG), D6 open items.

## Goal (in order)

1. Large models: lme4's `InstEval` (`y ~ service + (1|s) + (1|d) + (1|dept:service)`,
   ~73k obs) and 1-2 more large/crossed fits. For each: R's CHOLMOD choice
   (ordering AMD/METIS/NESDIS, simplicial/supernodal, from R's factor `type` slot)
   vs ours; devfun-call trace and fit bitwise; wall time R vs ours (report).
2. If any model makes CHOLMOD pick **METIS**: our RNG shim differs from R's (R's
   METIS reads R's RNG, so R's own result depends on `.Random.seed`). Analyse and
   ESCALATE with options (e.g. port R's Mersenne-Twister into the shim — Track L
   ported it in Python, `lme4python/rrng.py` — vs accepting a difference); do not
   change `src/compat` or `vendor/` yourself.
3. If any model goes **supernodal**: check it matches R bitwise (BLAS = same
   OpenBLAS); report.
4. The C API's `LME4_ERR_RUNTIME` path (never run, D6): find an input that makes
   the core throw a runtime error and test the status + message.
5. Performance notes: where time goes (profile Python vs C), without changing the
   C core; propose (not implement) optimizations in notes.

## Ownership

Tests `tests/test_large*.py` (mark slow tests with `@pytest.mark.slow` and keep
the default suite fast: register the marker in `pytest.ini` and skip slow by
default only if the default suite would exceed ~60 s), generator
`tools/gen_fixture_large.R`, fixtures `tests/fixtures/large/<case>/` (keep them
small: store traces/results, not huge arrays, unless needed), C tests in
`tests/c/` + Makefile targets (append); notes `docs/tracks/TRACK_R_NOTES.md`.
Python fixes outside tests: minimal, logged. Tracks O (confint) and Q
(follow-ups) run in parallel.

## Acceptance

Evidence per item (bitwise where it matches; precise analysis where it cannot);
escalations as COMMON says; `make test`, pytest, pyflakes + import check clean.
