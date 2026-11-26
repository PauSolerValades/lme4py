# Track A — port the lme4 C++ core behind the C interface

You run unattended: nobody will answer questions. Read `AGENTS.md`,
`docs/DESIGN.md` (D4, D6, D8 especially), `docs/TRANSLATION_R_TO_PYTHON.md` and
`tests/fixtures/README.md` first. They are the ground rules.

## Goal

Port lme4 **2.0-6** `src/predModule.{h,cpp}` and `src/respModule.{h,cpp}` (the
classes `merPredD`, `lmResp`, `lmerResp`) plus `lmer_dev` / `lmer_Deviance` from
`src/external.cpp`, and implement `src/lme4_capi.h` (v2) on top of them.

Upstream source (pinned, D4): `curl -fsSL -o /tmp/lme4_2.0-6.tar.gz
https://cran.r-project.org/src/contrib/Archive/lme4/lme4_2.0-6.tar.gz`. Never use
GitHub master (2.1-1) — it differs.

## How to port (copy R's approach, D6)

- Keep upstream code as close to verbatim as possible. Each ported file starts
  with a change log, like `src/core/lme4CholmodDecomposition.h`: "changes from
  upstream, and nothing else".
- `SEXP` constructor args become `Eigen::Map`s over the caller's buffers
  (`lme4_dvec`, `lme4_dmat`, `lme4_csc` in `lme4_capi.h`). The core mutates them
  in place, exactly as in R. Never copy where R maps.
- Remove what this slice does not use and needs R (e.g. `condVar`'s
  `Rcpp::List`, MCMC `Random_Normal`, `glmResp`/`nlsResp`): list each removal in
  the change log.
- `M_chm_factor_ldetL2` -> `src/compat/lme4_rmath_support.h`.
- C++ exceptions are caught at the C boundary -> status code + `lme4_last_error()`.
- Compile with lme4's flags: `$(CXXFLAGS_LME4)` in the Makefile
  (`-DNDEBUG -DEIGEN_DONT_VECTORIZE`).
- If `lme4_capi.h` must change, change it, bump `LME4_CAPI_VERSION`, and log why.

## Files you own

`src/core/` (new files), `src/capi/` (new), `src/lme4_capi.h`, `tests/c/`,
and **appending** targets to `Makefile` (do not rewrite existing targets).
Build a static library `build/liblme4core.a` (core + capi).
Read-only for you: `tests/fixtures/`, `vendor/`, `docs/DESIGN.md`, `AGENTS.md`,
`docs/TRANSLATION_R_TO_PYTHON.md`. Put findings, proposed doc changes and any
`DESIGN` question in `docs/tracks/TRACK_A_NOTES.md` (create it).

## Acceptance (all must hold; show the command and its output)

New test `tests/c/test_sleepstudy_deviance.cpp` (+ `make test-sleepstudy-deviance`,
added to `make test`), reading `tests/fixtures/sleepstudy_ml` with
`tests/c/fixture_io.h`, calling **only** the C interface:

1. Build `merPredD` and `lmerResp` from the `init_pp_*` / `init_resp_*` arrays
   (your own copies: the core mutates them). Order of args = R's.
2. `lme4_lmer_Deviance` at `theta_t0`, then at `theta_hat` (this order, R's).
   Compare with `deviance_t0` / `deviance_hat`: print both, the difference and
   the ulps. Required: relative difference <= 1e-12. Target: 0 ulps. If not 0,
   find out why and write it down; never loosen the tolerance silently.
3. After each call: `lme4_merPredDldL2` == `ldL2_*` (same rule), and your
   mutated LamtUt buffer == `LamtUt_*` exactly (x, i, p).
4. After the `theta_hat` call: `lme4_merPredDbeta(fac = 1)` equals R's `fixef`
   from `tests/fixtures/lmer_sleepstudy_ml.yaml` (relative <= 1e-12; print ulps).
5. A control run showing the test fails on a perturbed input.
6. `make test` all PASS; `/tmp/lme4venv/bin/python -m pytest tests -q` passes.

## Working rules

- You are in a git worktree on branch `track-a`. Commit there after each
  verified step. Never touch other branches or worktrees; never push.
- One step at a time; run each step on real input before the next.
- Stop when acceptance holds, or when blocked: then write the blocker, what you
  tried and the evidence in your notes, commit, and stop. Do not guess.
- Final message: what you did, every acceptance command with its output, what
  you did not verify, and the list of entries in your notes file.
