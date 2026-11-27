# Track S — WP-OPT: nlminbwrap (R's nlminb, PORT library)

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures,
import check). Context: DESIGN D17 (minqa bobyqa), D19 (Track P: optimizers).

## Goal

`lmerControl(optimizer="nlminbwrap")` equal to R bitwise: port R 4.5.3's
`stats::nlminb` (R wrapper + `port.c` + the PORT Fortran routines it calls, as
R compiles them) and lme4 2.0-6's `nlminbwrap`. Language: Python or C, your
choice by fidelity (record why); if C, new files under `src/` with a Makefile
target appended (no change to existing core logic). Floating-point order must
follow R's build (gfortran, no fast-math): check the bits.

## Ownership

New optimizer module(s) (`lme4python/nlminb.py` or `src/port/`), the
`nlminbwrap` branch of `driver.optwrap`; tests `tests/test_nlminb*.py`;
generator `tools/gen_fixture_nlminb.R`; fixtures `tests/fixtures/nlminb/<case>/`;
notes `docs/tracks/TRACK_S_NOTES.md`. Tracks O (confint) and R (large models)
run in parallel.

## Acceptance

`stats::nlminb` on several test problems: every objective call bitwise vs R (as
Track M did for minqa); `lmer(..., control=lmerControl(optimizer="nlminbwrap"))`
devfun-call trace and fit bitwise vs genuine R on sleepstudy ML/REML and one more
shape; a control per mechanism; all suites + pyflakes + import check clean.
