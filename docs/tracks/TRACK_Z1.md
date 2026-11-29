# Track Z1 — GLMM inference: `profile`, `bootMer`, `confint` (profile/boot)

Rules: `docs/tracks/COMMON.md` (commit after every verified step).
Build `zig build`, pytest `/tmp/lme4venv/bin/python -m pytest -q`.
A parallel track (Z2, helpers) edits `__init__.py`/`inference.py` too: keep your
additions in their own blocks, do not reorder or reformat existing code.

## State you build on (merged)

lmer `profile`/`confint`/`bootMer` are bitwise vs R (see DESIGN/pitfalls).
glmer (D31), its post-fit surface (D32) and glmer.nb (D33) are bitwise; for
GLMMs `profile`/`bootMer` currently raise NotImplementedError. `refit` has the
GLMM branch without `newresp` (Y4).

## Goal

Port lme4 2.0-6's GLMM paths so they equal R bitwise:
- `profile(m)` for glmerMod: `devfun2`'s GLMM variant, profiling of fixed
  effects as well as `.sig*` (R's `profile.merMod` GLMM branches,
  `signames`, `alphamax`, `delta`, `maxpts`, `which=` incl. `"theta_"`/
  `"beta_"`), the `thpr` object and its methods already used for lmer;
- `confint(m, method="profile")` and `method="boot"` (all `boot.type`s that lmer
  supports) for GLMMs; `method="Wald"` already exists;
- `bootMer(m, FUN, nsim, seed, use.u, type="parametric")` for GLMMs, which needs
  `refit(m, newresp)` for GLMMs (binomial incl. two-column/weights, poisson,
  NB from glmer.nb).

## Fixtures (genuine R; generator under tools/; D8)

cbpp binomial (nAGQ 1) and grouseticks poisson: `profile` tables (every point),
`confint` profile + boot for fixed seeds, `bootMer` `t`/`t0` for a seed, and
`refit` with a simulated response. Include one `nAGQ = 0` case (R's profile
behaviour differs there: record what R does, including errors/warnings).

## Acceptance

1. Profile tables, confint matrices and bootMer replicates bitwise vs R,
   names and order included; R's messages/warnings reproduced.
2. A control per mechanism; `zig build test`, full pytest, pyflakes + import check.
3. Notes with DESIGN / pitfalls / ROADMAP blocks (next free: D34, pitfall 118;
   Z2 may take numbers too: the integrator renumbers, just use them in order).
