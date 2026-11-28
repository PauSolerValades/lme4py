# Track Y1 — glmer C++ core: glmFamily, glmResp, PIRLS, Laplace/AGQ

Rules: `docs/tracks/COMMON.md` (Escalation, Shared structures, import check, `mktemp -d`).
Context budget: your model has 128K context — never `cat` big files; grep/sed ranges.
Build: `zig build`, `zig build test`; pytest: `/tmp/lme4venv/bin/python -m pytest -q`.

## Goal

Port from lme4 **2.0-6** (`/tmp/lme4-206/src`, or the CRAN archive tarball) what Track A
removed for lmer, so the C core can evaluate glmer's deviance exactly as R does:
- `glmFamily.{h,cpp}`: the C++-implemented families/links only (binomial, poisson, Gamma,
  gaussian, inverse.gaussian; logit, probit, cauchit, cloglog, identity, log, sqrt, inverse,
  1/mu^2). Paths that call back into R (`Rf_eval` of R closures, lines ~385-477) cannot be
  ported: they must fail with a clear C API error ("family/link not supported").
- `glmResp` in `respModule.{h,cpp}` (restore from upstream; change-log entries).
- From `external.cpp`: the `glm_*`/`glmFamily_*` entry points, `pwrssUpdate` (PIRLS),
  `glmerLaplace`, `glmerAGQ` — mirrored in the C API one-to-one (additive, bump
  `LME4_CAPI_VERSION`) and in `lme4python/_capi.py` (R's names, as merPredDPtr/lmerRespPtr).
- Keep upstream code verbatim except R-API removal (log every change at the file top).
- Watch D6/D26 lessons: views over caller buffers, initialized members, no SEXP.

## R fixture (you create; generator `tools/gen_fixture_glmer_core.R`)

For `glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), cbpp, binomial)` and a
Poisson model (e.g. `grouseticks`: `TICKS ~ YEAR + (1 | BROOD)`): from
`glmer(..., devFunOnly = TRUE)` (both `nAGQ = 0` stage and the stage with fixed effects in
the parameter vector) dump the construction arrays (as `tests/fixtures/sleepstudy_ml/init_*`)
and R's devfun values at several parameter vectors (incl. the optimum), plus the PIRLS
state after each (`resp$mu`, `pp$u(1)`, `pp$beta(1)`). Format D8; reproducible bytes.

## Acceptance

Python test calling only `_capi` (no glmer driver yet: that is Track Y2): build the core
objects from the fixture's arrays, evaluate the deviance at R's parameter vectors in R's
order, and match R **bitwise** (values and PIRLS state), for both families and both stages;
an unsupported link raises with the message; a control per mechanism; `zig build test`,
pytest, pyflakes + import check clean.
