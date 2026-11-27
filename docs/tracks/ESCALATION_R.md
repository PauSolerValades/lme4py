# ESCALATION R — METIS and the R RNG shim (`src/compat/R_ext/Random.h`)

## Question

Two models in this track make CHOLMOD choose **METIS** (`crossed_metis`,
`insteval_slope`; R's `L@type[1] == 3`). The brief asks: our RNG shim differs
from R's RNG, so should we port R's Mersenne-Twister into the shim, accept a
difference, or do something else? DESIGN D4 and the shim's header comment say
"R's METIS reads R's RNG, so R's own result depends on `.Random.seed`".

**Finding: that premise is false.** METIS never reads R's RNG, neither in R's
Matrix 1.7-5 nor in our build. Our METIS orderings equal R's bit for bit. So the
remaining question is only what to do with the shim and the wrong text in D4
(both are read-only for track agents).

## Why a human is needed

The shim is in `src/compat/` and the claim is in `docs/DESIGN.md` D4. Track agents
may not edit either. The brief also requires METIS findings to be escalated.

## Evidence

1. **Source.** The only R-RNG user in the vendored METIS/GKlib is
   `gk_RandomPermute` (`GKlib/util.c`: `GetRNGstate`, `unif_rand`, `PutRNGstate`).
   Nothing calls it. METIS's randomness (`irandArrayPermute`, `irandInRange`) goes
   through GKlib's `gk_randint64`/`gk_randint32`. With `USE_GKRAND` (forced by
   `CHOLMOD/Partition/cholmod_metis_wrapper.h`), these use GKlib's own
   MT19937-64. `METIS_NodeND` re-seeds it on every call: CHOLMOD passes
   `options = NULL`, so seed = -1, then `InitRandom(4321)`. R's Matrix builds the
   same files with the same define.
2. **Binary.** `objdump -dr build/libsuitesparse.a` finds 0 relocations to
   `SuiteSparse_metis_gk_RandomPermute`. The same command finds 19 to
   `SuiteSparse_metis_libmetis__irandArrayPermute` and 8 to `gk_randint64`,
   which shows the grep does find real call sites.
3. **C test `make test-metis-rng`** (`tests/c/test_metis_rng.c`, part of
   `make test`): `cholmod_metis` on a 3000-node graph, then
   `gk_RandomPermute` advances the shim's `unif_rand` state (611 of 1000 entries
   moved), then `cholmod_metis` again. Result: the same ordering. Control: running
   `METIS_NodeND` with seed 4321 gives the same ordering as `cholmod_metis`, and
   seed 7 gives a different one. So the ordering does depend on a random stream,
   and that stream is METIS's own.
4. **R.** `tools/gen_fixture_large.R` checks that `lmer()` leaves `.Random.seed`
   unchanged (no R RNG draw, METIS cases included). It also checks that a fit
   after `set.seed(1)` and a fit after `set.seed(2)` have `identical()` factors
   `L`.
5. **Bitwise vs R** (`tests/test_large.py`, OpenBLAS pinned to 1 thread):
   `crossed_metis` (40000 obs, 2 crossed factors of 2000 levels) and
   `insteval_slope` (InstEval, `(1|s) + (service|d)`, REML). For both, R's
   `L@perm`, every `L` slot (`x`, `super`, `pi`, `px`, `s`, `colcount`), every
   devfun call and the fit are equal. Control: relabelling the factor levels
   changes the permutation, `L@x` and the trace.

## Options

- **A. Keep the shim; fix the text.** Change D4 and the shim comment to "unused:
  `gk_RandomPermute` has no call sites; METIS uses GKlib's MT seeded 4321 per
  call, the same in R". *Consequences:* no code change, no behaviour change.
  `test-metis-rng` would catch a future vendored METIS that starts reading the
  shim, provided that changes the ordering.
- **B. Port R's Mersenne-Twister + `unif_rand` into the shim.** *Consequences:*
  code for a path that is never run. It also has no meaningful seed: R would read
  the user's session `.Random.seed`. Not recommended.
- **C. A + make the shim's `unif_rand` abort ("unreachable").** *Consequences:*
  if a future SuiteSparse calls it, fits crash loudly instead of silently
  differing from R. This touches `src/compat` (a build input). Bits today are
  unchanged.

## Recommendation

**A**, optionally with **C**. Also close the D4 "shortcut" note and the
`R_ext/Random.h` "upgrade when a model reports METIS" note: such models now
exist, and they match R.
