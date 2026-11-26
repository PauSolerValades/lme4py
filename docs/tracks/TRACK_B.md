# Track B — port R's model-construction glue to Python

You run unattended: nobody will answer questions. Read `AGENTS.md`,
`docs/DESIGN.md` (D1–D3, D5, D6, D8 especially),
`docs/TRANSLATION_R_TO_PYTHON.md` and `tests/fixtures/README.md` first. They are
the ground rules.

## Goal

From the formula string `"Reaction ~ Days + (Days|Subject)"` and the data, build
in Python exactly the arrays R builds:

1. what `lFormula()` returns: `X`, `y`, `Zt`, `Lambdat`, `Lind`, `theta0`
   (`reTrms$theta`), `lower`;
2. the construction state R passes to the C++ core (`merPredD$new` and
   `mkRespMod` / `lmerResp$new`, called by `mkLmerDevfun`): every `init_pp_*` and
   `init_resp_*` array in the fixture.

Port R's code (lme4 2.0-6 `R/` and the `reformulas` package it calls for
`findbars`/`mkReTrms`; check which version R uses via `packageVersion`), as
close to R as possible, so behaviour and edge cases match. Upstream:
`curl -fsSL -o /tmp/lme4_2.0-6.tar.gz
https://cran.r-project.org/src/contrib/Archive/lme4/lme4_2.0-6.tar.gz`. R is at
`/home/psoler/.local/miniconda3/lib/R/bin` (not on PATH): use it to read R
source/behaviour (`Rscript -e`), but the package must not need R.

Scope (D5): this one formula shape. Other shapes raise a clear
`NotImplementedError` naming what is missing. Do not build a general parser.

## Important facts already found

- Some `init_*` arrays were captured **after** the C++ constructor ran, which
  writes into R's buffers (e.g. `init_pp_Lambdat` holds theta0 = 1,0,1 while
  lFormula's `Lambdat` holds placeholders 1,2,3). Your Python produces what R's
  *R code* produces. For each `init_*` array, determine from the R and C++
  (`predModule.cpp` constructor) source whether the C++ constructor writes it.
  If yes, require the exact sparsity pattern/shape only, and record which ones
  in your notes with the source line. Otherwise require exact equality.
- Sparse matrices must keep R's stored entries exactly, explicit zeros included
  (`Zt` has 342 entries, not 360: `Days == 0` is not stored). They decide the
  CHOLMOD ordering (D4).
- `mkTheta(par)` is the identity for this model (`mkTheta_probe_*`).
- Raw data: `tests/data/sleepstudy.csv` (written by R, round-trip checked).
  R's `Subject` factor levels: 308 309 310 330 ... 372 (strings); `Days` is double.

## Design rules

- D1: matrices are `numpy.ndarray`; D3: results as dataclasses.
- Data input type (data-frame-like) is not decided: use the smallest choice that
  works (e.g. a mapping column name -> 1-D array, which a pandas DataFrame also
  satisfies), mark it `DESIGN` in your notes with the alternatives. No pandas
  dependency.
- Dependencies: numpy only (already in `/tmp/lme4venv`). Sparse matrices: plain
  CSC triples `(x, i, p, shape)` like the fixture, unless you record a strong
  reason in notes.

## Files you own

`lme4python/` (new Python package), `tests/test_glue_*.py`,
`docs/tracks/TRACK_B_NOTES.md` (create it: findings, proposed doc changes, new
translation pitfalls, `DESIGN` questions). Read-only for you: `src/`, `vendor/`,
`Makefile`, `tests/fixtures/`, `tests/data/`, `docs/DESIGN.md`, `AGENTS.md`,
`docs/TRANSLATION_R_TO_PYTHON.md`.

## Acceptance (all must hold; show the command and its output)

`tests/test_glue_sleepstudy.py`, reading the fixture with
`tests/fixtures_io.py`, building everything from `tests/data/sleepstudy.csv`:

1. `X`, `y`, `Zt` (x, i, p, shape), `Lambdat` (x, i, p — placeholders),
   `Lind`, `theta0`, `lower`: **exactly equal** (`np.array_equal`, dtype-aware:
   indices int32, values float64).
2. Every `init_pp_*` / `init_resp_*` array: exact, or pattern-only where the C++
   constructor writes it (as documented in your notes).
3. A control: a perturbed input (e.g. one `Days` value) makes the test fail.
4. Wrong formula shapes raise `NotImplementedError`.
5. `/tmp/lme4venv/bin/python -m pytest tests -q` passes (all tests).

## Working rules

- You are in a git worktree on branch `track-b`. Commit there after each
  verified step. Never touch other branches or worktrees; never push.
- One step at a time; run each step on real input before the next.
- Stop when acceptance holds, or when blocked: then write the blocker, what you
  tried and the evidence in your notes, commit, and stop. Do not guess.
- Final message: what you did, every acceptance command with its output, what
  you did not verify, and the list of entries in your notes file.
