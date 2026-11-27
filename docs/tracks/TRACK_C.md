# Track C — port R's lmer() driver: optimizer, result object

You run unattended: nobody will answer questions. Read `AGENTS.md`,
`docs/DESIGN.md` (D6, D9, D10 especially), `docs/TRANSLATION_R_TO_PYTHON.md`
and `tests/fixtures/README.md` first. They are the ground rules.

## Goal

`lme4python.lmer("Reaction ~ Days + (Days|Subject)", data, REML=False)` returns
an `LmerMod` (D10) equal to R's fit, by porting lme4 **2.0-6**'s own R code path,
as close to R as possible:

`lmer()` -> `lFormula` (done, `modular.py`) -> `mkLmerDevfun` (construction done
in `mkLmerConstruction` + `_capi.py`; port the rest: the `devfun` closure with
`mkTheta`/`mkPar`, its one `devfun(theta0)` call, `rho$lower/upper`) ->
`optimizeLmer` (incl. the `restart_edge` branch) -> `optwrap` -> `nloptwrap`
(R/utilities.R) -> derivative evaluations (`calc.derivs`, `deriv12`,
`use.last.params` reset) -> `checkConv` (warnings) -> `mkMerMod` (what `LmerMod`
needs: fixef, theta, sigma, logLik, deviance, optinfo).

Upstream: `curl -fsSL -o /tmp/lme4_2.0-6.tar.gz
https://cran.r-project.org/src/contrib/Archive/lme4/lme4_2.0-6.tar.gz`, and
nloptr **2.2.1** (`.../Archive/nloptr/nloptr_2.2.1.tar.gz` or current
`src/contrib`). R is at `/home/psoler/.local/miniconda3/lib/R/bin` (not on PATH).

## Optimizer (D10)

R's nloptr links the system NLopt **2.11.0**. Use PyPI **`nlopt==2.11.0`**
(install into `/tmp/lme4venv`; confirm the version it reports). Pass exactly the
options R ends up passing to NLopt: lme4's `nloptwrap` defaults
(`NLOPT_LN_BOBYQA`, `xtol_abs=1e-8`, `ftol_abs=1e-8`, `maxeval=1e5`) **plus every
default nloptr fills in** (read nloptr 2.2.1 `R/nloptr.R`, its default-options
function and `src/nloptr.c`: which `nlopt_set_*` calls it makes, initial step,
`xtol_rel`, bounds, stopval, ...). Record the full list with source lines.

## New R fixture (you create it)

`tools/gen_fixture_opt_sleepstudy.R` -> `tests/fixtures/sleepstudy_ml_opt/`
(format D8): the **trace of every devfun call** made by a genuine R `lmer(...,
REML=FALSE)` call (not a re-implementation of lmer), in order: theta and
deviance, plus a phase code per call (mkLmerDevfun init, optimizer, restart_edge,
derivatives, final reset — your labels, documented). Also R's `optinfo`
(feval, conv, message, derivs) and the nloptr options actually used. Prove the
traced run is genuine: its fixef/theta are bitwise equal to an untraced
`lmer()`. R check: `m@optinfo$feval` is 53.

## Acceptance (all must hold; show the command and its output)

`tests/test_lmer_sleepstudy.py`:

1. Our devfun-call trace == R's trace: same length, same phases, every theta and
   deviance **bitwise** equal. On failure the test prints the first differing
   call index.
2. `feval` == R's (53), and optimizer convergence status as R's.
3. `LmerMod` vs `tests/fixtures/lmer_sleepstudy_ml.yaml`: fixef, theta, sigma,
   logLik within the AGENTS.md tolerances; print ulps; target 0 ulps.
4. `lmer(formula, data)` (R's default `REML=True`) raises
   `NotImplementedError("REML not yet ported; pass REML=False")`.
5. A control showing test 1 fails when an optimizer option is changed.
6. `make test` all PASS; `/tmp/lme4venv/bin/python -m pytest -q` all pass.

**If the trace diverges:** find the first differing call and the cause. If the
cause is the PyPI NLopt build (e.g. same inputs, different BOBYQA step), STOP:
record the evidence in your notes and do not work around it. Per D10 the owner
then decides on vendoring NLopt. Never loosen a check to make it pass.

## Files you own

New modules under `lme4python/` (e.g. `lmer.py`), exports in
`lme4python/__init__.py`, `tests/test_lmer_*.py`,
`tools/gen_fixture_opt_sleepstudy.R`, `tests/fixtures/sleepstudy_ml_opt/`,
`docs/tracks/TRACK_C_NOTES.md` (create: findings, the nloptr option list,
DESIGN questions, proposed doc changes and translation pitfalls).
You may change `lme4python/modular.py` and `lme4python/_capi.py` if needed (log
why); all existing tests must keep passing.
Read-only: `src/`, `vendor/`, `Makefile`, existing fixtures, `docs/DESIGN.md`,
`AGENTS.md`, `docs/TRANSLATION_R_TO_PYTHON.md`. If the C side must change,
stop and record it.
Build first: `make -j8 && make shared` (needed by `_capi.py`).

## Working rules

- You are in a git worktree on branch `track-c`. Commit there after each
  verified step. Never touch other branches or worktrees; never push.
- One step at a time; run each step on real input before the next.
- Stop when acceptance holds, or when blocked: write the blocker, what you tried
  and the evidence in your notes, commit, and stop. Do not guess.
- Final message: what you did, every acceptance command with its output, what
  you did not verify, and the list of entries in your notes file.
