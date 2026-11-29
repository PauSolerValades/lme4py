# Track Y4 — `glmer.nb` (negative binomial GLMM), bitwise vs R

Rules: `docs/tracks/COMMON.md` (incl. "Failures of the model service": commit
after every verified step). Context 128K: grep/sed ranges, short outputs.
Build `zig build`, pytest `/tmp/lme4venv/bin/python -m pytest -q`.

## State you build on (merged)

`glmer()` (Y2, D31) and its post-fit surface (Y3, D32) are bitwise vs R. The C
core has the `negative.binomial` family with `theta` (Y1, D30), C API v9.

## Goal

Port lme4 2.0-6's `glmer.nb` (R/glmernb.R: `glmer.nb`, `est_theta`/`optTheta`,
`refitNB`, `getNBdisp`, `negative.binomial` family handling, the `nb.control`
and `initCtrl` arguments) so `lme4python.glmer_nb(formula, data, ...)` equals R:
same sequence of theta values and inner glmer fits, same final theta, fixef,
logLik, and `family(m)$family` text (`"Negative Binomial(…)"`). Port R's
`MASS::theta.ml` part that glmer.nb calls, exactly (it is R code; read it from
MASS's sources in the installed R, cite the version). Post-fit functions from
Y3 must work on the result (`summary` text byte-exact, accessors, `simulate`:
R's `rnbinom` bitwise for a fixed seed).

## Fixtures (you create; generator under tools/, format D8)

Genuine R: `glmer.nb` on `grouseticks` (`TICKS ~ YEAR + scale(HEIGHT) + (1|BROOD)`
or similar) and one more dataset; trace the theta iterations and each inner
fit's devfun calls; summary/print text; simulate for a seed.

## Acceptance

1. Theta trace and final fit bitwise; summary/print byte-exact; `simulate` bitwise.
2. A control per mechanism; `zig build test`, full pytest, pyflakes + import check.
3. Notes with DESIGN entry / pitfalls / ROADMAP blocks (next free: D33, pitfall 114).
