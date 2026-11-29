# Track Y3 — glmer post-fit: summary/print, accessors, simulate, families' extras

Rules: `docs/tracks/COMMON.md` (Escalation, Shared structures, import check,
machine hygiene: no `find /`, timeouts, `mktemp -d`). Context 128K: grep/sed
ranges, short outputs. Build `zig build`, pytest `/tmp/lme4venv/bin/python -m pytest -q`.

## State you build on (merged)

`glmer()` works and is bitwise vs R (Track Y2, DESIGN D31):
`lme4python/glmer.py`, `LmerMod` with `GLMM`/`family`/`beta`, `glmerControl`.
C core: families, PIRLS, Laplace/AGQ (Track Y1, D30) + nmath (bitwise, 4487 values).

## Goal — what a glmer user does after the fit, bitwise/byte-exact vs R

1. `summary(m)` and `print(m)` for GLMMs: R's text for a glmer fit (z values,
   no t; `sdcor`/dispersion rows; family line; `isGLMM`/`useSc` behaviour;
   `print` of a glmerMod), plus `summary`'s stored objects (coefficients table,
   `sigma`/dispersion, family).
2. Accessors on GLMMs: `fitted` (response scale!), `predict` (link and
   `type="response"`, with/without `newdata` and `re.form`), `residuals`
   (types: response/pearson/deviance/working), `VarCorr` (dispersion handling),
   `ranef` (+ `condVar`), `vcov`, `nobs`/`ngrps`, `family`, `isGLMM`/`isLMM`,
   `getME` names that a GLMM adds, `AIC`/`BIC` (family-specific `aic`).
3. `simulate(m, nsim, seed)` for binomial (weights/two-column), poisson, Gamma,
   gaussian: port R's `rbinom`/`rpois`/`rgamma`/`rnorm` exactly (RNG already
   ported in `lme4python/rrng.py`), so the same seed gives R's numbers bitwise.
4. `confint(m, method="Wald")` for GLMMs; `profile`/`bootMer` may stay
   NotImplementedError if R's version is not feasible here: then say so in notes.

## Fixtures (you create; generators under tools/, format D8)

Genuine R fits (cbpp binomial nAGQ 0/1, a poisson with offset+weights, gaussian
glmer): `capture.output(summary(m))`/`print(m)`, every accessor's values,
`simulate` for fixed seeds (several `nsim`), and R's errors/messages for the
cases that error. Re-running the generators must give identical bytes.

## Acceptance

1. Printed text byte-exact (`capture.output` vs our `print_summary`/`print`),
   values bitwise; the text differences you cannot match are documented, not hidden.
2. Every accessor bitwise (names/order included) on every fixture fit.
3. `simulate` bitwise for the same seed (binomial/poisson/Gamma/gaussian).
4. A control per mechanism; `zig build test`, full pytest, pyflakes + import check.
