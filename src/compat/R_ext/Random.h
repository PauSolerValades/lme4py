/*
 * R_ext/Random.h — standalone shim: a tripwire (owner decision E4, DESIGN D26).
 *
 * R's patched METIS/GKlib has one function using R's RNG, gk_RandomPermute
 * (GetRNGstate / unif_rand / PutRNGstate). It has no call sites: METIS uses GKlib's
 * own MT19937-64, reseeded with 4321 on every METIS_NodeND call, identical in R's
 * Matrix and in our build (Track R: source, binary relocations, bitwise METIS fits
 * vs R). If a future vendored SuiteSparse ever calls these, we cannot reproduce R
 * (R would draw from the user's session .Random.seed), so stop loudly instead of
 * silently differing from R. `zig build test-metis-rng` checks the tripwire fires.
 */
#ifndef LME4_R_EXT_RANDOM_SHIM_H
#define LME4_R_EXT_RANDOM_SHIM_H

#include <stdio.h>
#include <stdlib.h>

static inline void lme4_r_rng_tripwire(const char *fn) {
    fprintf(stderr, "lme4python: internal error: vendored METIS called R's RNG (%s), "
            "which lme4python does not provide; results would differ from R. "
            "Please report this (DESIGN D26).\n", fn);
    abort();
}
static inline void GetRNGstate(void) { lme4_r_rng_tripwire("GetRNGstate"); }
static inline void PutRNGstate(void) { lme4_r_rng_tripwire("PutRNGstate"); }
static inline double unif_rand(void) { lme4_r_rng_tripwire("unif_rand"); return 0.0; }

#endif /* LME4_R_EXT_RANDOM_SHIM_H */
