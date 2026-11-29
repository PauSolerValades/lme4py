# Track Y2 — the `glmer()` driver (R glue), bitwise vs R

Rules: `docs/tracks/COMMON.md` (Escalation, Shared structures, import check,
machine hygiene: no `find /`, timeouts, `mktemp -d`). Context 128K: grep/sed
ranges, short outputs; never `cat` big files.
Build `zig build` (+ `zig build test`), pytest `/tmp/lme4venv/bin/python -m pytest -q`.

## State you build on (merged in master)

Track Y1 ported the glmer C core (families/links, `glmResp`, PIRLS,
`glmerLaplace`, `glmerAGQ`, C API v8, `lme4python/_capi.py`: `glmRespPtr`,
`glmFamilyPtr`, `glmerLaplace`). Verified bitwise vs R in `tests/test_glmer_core.py`
(see DESIGN D30). Track Y1 also added `src/compat/lme4_nmath.c` + `zig build
test-nmath` (our R-nmath subset vs R, 4487 values, bitwise).

## Goal

Port lme4 2.0-6's `glmer()` R glue so that
`lme4python.glmer(formula, data, family=..., control=...)` equals genuine R's
`glmer()` bitwise on ML-style fits (glmer has no REML): the same devfun calls in
the same order (Track C's tracing pattern), same fixef/theta/logLik/deviance,
same messages/warnings. Port, as close to R as possible:
- `glmer()`, `glFormula` (family object resolution: `binomial`/`poisson`/
  `gaussian`/`Gamma`/`inverse.gaussian` with their default links; the R
  `family` lists/names -> our `glmFamily`; unsupported families/links raise the
  C core's "not supported"),
- `mkGlmerDevfun` and its two stages (`nAGQ = 0` fast stage, then `nAGQ >= 1`
  with fixed effects in the parameter vector), `optimizeGlmer`,
  `updateGlmerDevfun`, `glmerControl`/`merControl` defaults (optimizers:
  bobyqa first stage, Nelder_Mead second — both already ported),
- `GHrule` / `GQdk`/`GQN` for `nAGQ > 1`,
- response forms: two-column `cbind(y, n - y)` and proportions with weights for
  binomial, counts for poisson; per-observation `weights`; offsets,
- `mkMerMod`/`glmerMod` result: `LmerMod`-like object for glmer (extend the
  dataclass with `family`; keep `summary`/`print` text for Track Y3).

## Fixtures (you create; `tools/gen_fixture_glmer.R`, format D8)

Genuine R `glmer()` runs, traced at the same points Track C used (plus the glmer
two-stage points), for at least: `cbpp` binomial (1|herd) with `nAGQ` 0 and 1;
`grouseticks` (or another) poisson with an offset and weights; sleepstudy-like
gaussian glmer (to prove it agrees with our `lmer` path where R does); one with
`nAGQ = 2`; one with `weights`. Record every devfun call (par, value, phase),
construction arrays, result quantities, optinfo and conditions.

## Acceptance (commands + output)

1. `tests/test_glmer.py`: per case, devfun-call trace bitwise (length, phases,
   par, value) as `tests/test_lmer_sleepstudy.py` does; fit bitwise
   (fixef, theta, sigma/dispersion, logLik, deviance); messages/warnings as R.
2. `glmer(..., family = binomial)` etc. resolve exactly as R (`family(m)$link`),
   and an unsupported family raises "family/link not supported".
3. Controls: a wrong optimizer or a wrong `nAGQ` breaks the trace; a perturbed
   response breaks the fit.
4. `zig build test`, full pytest, pyflakes + import check clean.
