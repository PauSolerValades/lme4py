/*
 * R_ext/Random.h — minimal standalone shim.
 *
 * Vendored CHOLMOD's METIS glue uses R's RNG (GetRNGstate/PutRNGstate and
 * unif_rand via RandomInRange) only inside gk_RandomPermute, which randomises
 * METIS graph coarsening.
 *
 * shortcut: fixed-seed xorshift, NOT R's RNG. METIS is reachable: lme4 keeps
 * CHOLMOD's default ordering strategy, which tries METIS when AMD fill is poor
 * (sleepstudy uses AMD). If a model selects METIS, its ordering can differ from
 * R's (whose result also depends on R's RNG state). Upgrade when a fixture
 * model reports ordering METIS (factor type[1] == 3 in R).
 */
#ifndef LME4_R_EXT_RANDOM_SHIM_H
#define LME4_R_EXT_RANDOM_SHIM_H

#include <stdint.h>

static uint64_t lme4_rng_state = 0x9E3779B97F4A7C15ULL;

static inline void GetRNGstate(void) { /* deterministic; nothing to seed */ }
static inline void PutRNGstate(void) { /* deterministic; nothing to store */ }

static inline double unif_rand(void) {
    /* xorshift64*; in (0,1) */
    uint64_t x = lme4_rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    lme4_rng_state = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) / 9007199254740992.0;
}

#endif /* LME4_R_EXT_RANDOM_SHIM_H */