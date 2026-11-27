"""R's default random number generator, ported so a seed gives R's numbers bit for bit
(Track L, WP-PRED). R 4.5.3 defaults only: ``RNGkind("Mersenne-Twister", "Inversion",
"Rejection")``.

Sources (R 4.5.3 tarball): src/main/RNG.c (RNG_Init scrambling, FixupSeeds,
MT_genrand, fixup, do_setseed), src/nmath/snorm.c (norm_rand, INVERSION),
src/nmath/qnorm.c (qnorm5, AS 241), src/nmath/rnorm.c, src/nmath/dpq.h.
R's C has no fused multiply-add on x86-64 (generic build), and ``math.log`` /
``math.sqrt`` are the same libm calls, so plain Python floats give R's bits.

The state is global, as R's ``.Random.seed`` (DESIGN: docs/tracks/TRACK_L_NOTES.md, L3).
"""
from __future__ import annotations

import math
import os

import numpy as np

_N, _M = 624, 397
_MATRIX_A, _UPPER, _LOWER = 0x9908B0DF, 0x80000000, 0x7FFFFFFF
_MASK32 = 0xFFFFFFFF
_I2_32M1 = 2.328306437080797e-10          # 1/(2^32 - 1)
_BIG = 134217728                          # 2^27 (snorm.c INVERSION)
# .Random.seed[1]: RNG_kind + 100 * N01_kind + 10000 * Sample_kind
# = MERSENNE_TWISTER (3) + 100 * INVERSION (3) + 10000 * REJECTION (1)
RNG_KIND_CODE = 10403

_mt: list[int] | None = None              # dummy[1..624]; None = no .Random.seed yet
_mti = _N + 1                             # dummy[0]


def _lcg(seed: int) -> int:
    return (69069 * seed + 1) & _MASK32


def set_seed(seed) -> None:
    """R ``set.seed(seed)`` with the default kinds. ``seed``: int, or a float
    truncated as R's ``asInteger``; outside the int range R stops."""
    global _mt, _mti
    if isinstance(seed, (bool, np.bool_)):
        seed = int(seed)
    if isinstance(seed, (float, np.floating)):
        if not math.isfinite(seed) or abs(seed) >= 2**31:
            raise ValueError("supplied seed is not a valid integer")
        seed = int(seed)                  # asInteger: truncation toward 0
    if not isinstance(seed, (int, np.integer)) or not -2**31 < int(seed) < 2**31:
        # R's NA_integer_ is -2^31
        raise ValueError("supplied seed is not a valid integer")
    s = int(seed) & _MASK32               # (Int32) seed: unsigned
    for _ in range(50):                   # RNG_Init: initial scrambling
        s = _lcg(s)
    seeds = []
    for _ in range(_N + 1):               # n_seed = 1 + 624; i_seed[0] is mti
        s = _lcg(s)
        seeds.append(s)
    _mt, _mti = seeds[1:], _N             # FixupSeeds(initial): I1 = 624
    if not any(_mt):                      # all zero: R calls Randomize (never seen)
        raise RuntimeError("Mersenne-Twister state all zero")


def _randomize() -> None:
    """R's Randomize(kind) = RNG_Init(kind, TimeToSeed()) when no .Random.seed
    exists. R mixes time and pid; we take OS entropy (cannot match R anyway)."""
    set_seed(int.from_bytes(os.urandom(4), "little") % (2**31 - 1))


def _mt_genrand() -> float:
    global _mti
    mt = _mt
    if _mti >= _N:                        # generate N words at one time
        for kk in range(_N - _M):
            y = (mt[kk] & _UPPER) | (mt[kk + 1] & _LOWER)
            mt[kk] = mt[kk + _M] ^ (y >> 1) ^ (_MATRIX_A if y & 1 else 0)
        for kk in range(_N - _M, _N - 1):
            y = (mt[kk] & _UPPER) | (mt[kk + 1] & _LOWER)
            mt[kk] = mt[kk + (_M - _N)] ^ (y >> 1) ^ (_MATRIX_A if y & 1 else 0)
        y = (mt[_N - 1] & _UPPER) | (mt[0] & _LOWER)
        mt[_N - 1] = mt[_M - 1] ^ (y >> 1) ^ (_MATRIX_A if y & 1 else 0)
        _mti = 0
    y = mt[_mti]
    _mti += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    return float(y) * 2.3283064365386963e-10     # [0,1)


def unif_rand() -> float:
    """R's ``unif_rand()`` (Mersenne-Twister + fixup: never 0 or 1)."""
    if _mt is None:
        _randomize()
    x = _mt_genrand()
    if x <= 0.0:
        return 0.5 * _I2_32M1
    if (1.0 - x) <= 0.0:
        return 1.0 - 0.5 * _I2_32M1
    return x


def qnorm(p: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """R ``qnorm5(p, mu, sigma, lower_tail=1, log_p=0)`` for p in [0, 1].
    shortcut: the r > 27 tail (p < exp(-729), unreachable from norm_rand, whose
    p >= 2^-60) raises; port it with log_p when qnorm itself is needed."""
    if math.isnan(p) or math.isnan(mu) or math.isnan(sigma):
        return p + mu + sigma
    if p < 0 or p > 1:
        return math.nan
    if p == 0:
        return -math.inf
    if p == 1:
        return math.inf
    if sigma < 0:
        return math.nan
    if sigma == 0:
        return mu
    p_ = p                                   # R_DT_qIv(p), lower tail
    q = p_ - 0.5
    if abs(q) <= .425:
        r = .180625 - q * q
        val = (q * (((((((r * 2509.0809287301226727 +
                          33430.575583588128105) * r + 67265.770927008700853) * r +
                        45921.953931549871457) * r + 13731.693765509461125) * r +
                      1971.5909503065514427) * r + 133.14166789178437745) * r +
                    3.387132872796366608)
               / (((((((r * 5226.495278852854561 +
                        28729.085735721942674) * r + 39307.89580009271061) * r +
                      21213.794301586595867) * r + 5394.1960214247511077) * r +
                    687.1870074920579083) * r + 42.313330701600911252) * r + 1.))
        return mu + sigma * val
    lp = math.log((0.5 - p + 0.5) if q > 0 else p_)   # R_DT_CIv(p) = 1 - p
    r = math.sqrt(-lp)
    if r <= 5.:
        r += -1.6
        val = ((((((((r * 7.7454501427834140764e-4 +
                      .0227238449892691845833) * r + .24178072517745061177) *
                    r + 1.27045825245236838258) * r +
                   3.64784832476320460504) * r + 5.7694972214606914055) *
                 r + 4.6303378461565452959) * r +
                1.42343711074968357734)
               / (((((((r *
                        1.05075007164441684324e-9 + 5.475938084995344946e-4) *
                       r + .0151986665636164571966) * r +
                      .14810397642748007459) * r + .68976733498510000455) *
                    r + 1.6763848301838038494) * r +
                   2.05319162663775882187) * r + 1.))
    elif r <= 27:
        r += -5.
        val = ((((((((r * 2.01033439929228813265e-7 +
                      2.71155556874348757815e-5) * r +
                     .0012426609473880784386) * r + .026532189526576123093) *
                   r + .29656057182850489123) * r +
                  1.7848265399172913358) * r + 5.4637849111641143699) *
                r + 6.6579046435011037772)
               / (((((((r *
                        2.04426310338993978564e-15 + 1.4215117583164458887e-7) *
                       r + 1.8463183175100546818e-5) * r +
                      7.868691311456132591e-4) * r + .0148753612908506148525)
                    * r + .13692988092273580531) * r +
                   .59983220655588793769) * r + 1.))
    else:
        raise NotImplementedError("qnorm for p < exp(-729) (asymptotic tail) not implemented")
    if q < 0.0:
        val = -val
    return mu + sigma * val


def norm_rand() -> float:
    """R's ``norm_rand()``, N01_kind = INVERSION (two uniforms per draw)."""
    u1 = unif_rand()
    u1 = int(_BIG * u1) + unif_rand()
    return qnorm(u1 / _BIG, 0.0, 1.0)


def runif(n: int) -> np.ndarray:
    """R ``runif(n)`` (min 0, max 1: ``min + (max - min) * u`` = u)."""
    return np.array([0.0 + 1.0 * unif_rand() for _ in range(_n(n))])


def rnorm(n: int, mean: float = 0.0, sd: float = 1.0) -> np.ndarray:
    """R ``rnorm(n, mean, sd)`` for scalar mean/sd: ``mean + sd * norm_rand()``."""
    if math.isnan(mean) or not math.isfinite(sd) or sd < 0:
        raise NotImplementedError("rnorm with NaN mean or invalid sd (R warns, gives NaN) "
                                  "not implemented")
    n = _n(n)
    if sd == 0 or not math.isfinite(mean):
        return np.full(n, float(mean))
    return np.array([mean + sd * norm_rand() for _ in range(n)])


def _n(n) -> int:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("invalid arguments")
    return int(n)


def get_random_seed() -> np.ndarray | None:
    """R ``.Random.seed`` (int32, length 626: kind code, mti, the 624 words as
    R's signed ints); ``None`` if the generator has not been seeded (R: absent)."""
    if _mt is None:
        return None
    return np.array([RNG_KIND_CODE, _mti] + _mt, dtype=np.int64).astype(np.uint32).view(np.int32)


def set_random_seed(state) -> None:
    """Restore a state from :func:`get_random_seed` (R: assign ``.Random.seed``)."""
    global _mt, _mti
    a = np.asarray(state)
    if a.shape != (_N + 2,) or int(a[0]) != RNG_KIND_CODE:
        raise ValueError(".Random.seed must be a length-626 default-kind (10403) state")
    w = a.astype(np.int64) & _MASK32
    if not 1 <= int(a[1]) <= _N:
        # R accepts others (0 -> 624; N+1 reseeds with 4357); never produced by R itself
        raise ValueError("mti (.Random.seed[2]) must be in 1..624")
    _mt, _mti = [int(v) for v in w[2:]], int(a[1])
