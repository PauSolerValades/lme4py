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


def rnorm(n: int, mean=0.0, sd=1.0) -> np.ndarray:
    """R ``rnorm(n, mean, sd)`` (nmath rnorm.c, per element; mean/sd recycle)."""
    n = _n(n)
    mu = np.resize(np.asarray(mean, float), n)
    sg = np.resize(np.asarray(sd, float), n)
    out = np.empty(n)
    for i in range(n):
        if math.isnan(mu[i]) or not math.isfinite(sg[i]) or sg[i] < 0:
            out[i] = math.nan                       # R warns "NAs produced"
        elif sg[i] == 0 or not math.isfinite(mu[i]):
            out[i] = mu[i]                          # includes mu = +/- Inf
        else:
            out[i] = mu[i] + sg[i] * norm_rand()
    return out


# ---- nmath rbinom / rpois / rgamma (R 4.5.3 src/nmath/*.c), for simulate() --------
#
# The scalar generators carry C ``static`` state (rbinom's psave/nsave table,
# rpois's pp table, rgamma's aa/aaa) that persists across draws *and across
# set.seed()*, exactly as R's session does: the array wrappers call the scalar
# generator once per element in column order, recycling ``size``/``prob`` by
# position (R's MOD_ITERATE2), so matching R needs the same call sequence.

_M_1_SQRT_2PI = 0.398942280401432677939946059934
_ONE_12 = 0.0833333333333333333


def _R_pow_di(x: float, n: int) -> float:
    """R ``R_pow_di`` (mlutils.c): integer power by repeated multiplication."""
    if math.isnan(x):
        return x
    if n == 0:
        return 1.0
    if not math.isfinite(x):
        return math.pow(x, float(n))
    if n < 0:
        n = -n
        x = 1.0 / x
    p = 1.0
    while True:
        if n & 1:
            p *= x
        n >>= 1
        if n:
            x *= x
        else:
            break
    return p


def _fsign(x: float, y: float) -> float:
    return math.fabs(x) if y >= 0 else -math.fabs(x)


def exp_rand() -> float:
    """R ``exp_rand()`` (nmath/sexp.c): standard exponential deviate."""
    q = (0.6931471805599453, 0.9333736875190459, 0.9888777961838675,
         0.9984959252914960, 0.9998292811061389, 0.9999833164100727,
         0.9999985691438767, 0.9999998906925558, 0.9999999924734159,
         0.9999999995283275, 0.9999999999728814, 0.9999999999985598,
         0.9999999999999289, 0.9999999999999968, 0.9999999999999999,
         1.0000000000000000)
    a = 0.0
    u = unif_rand()
    while u <= 0.0 or u >= 1.0:
        u = unif_rand()
    while True:
        u += u
        if u > 1.0:
            break
        a += q[0]
    u -= 1.0
    if u <= q[0]:
        return a + u
    i = 0
    ustar = unif_rand()
    umin = ustar
    while True:
        ustar = unif_rand()
        if umin > ustar:
            umin = ustar
        i += 1
        if not u > q[i]:
            break
    return a + umin * q[0]


# rbinom state (rbinom.c statics)
_rb = {"c": 0.0, "fm": 0.0, "npq": 0.0, "p1": 0.0, "p2": 0.0, "p3": 0.0,
       "p4": 0.0, "qn": 0.0, "xl": 0.0, "xll": 0.0, "xlr": 0.0, "xm": 0.0,
       "xr": 0.0, "psave": -1.0, "nsave": -1, "m": 0}


def _rbinom_scalar(nin: float, pp: float) -> float:
    """R ``rbinom`` (rbinom.c), including the static parameter table."""
    s = _rb
    if not math.isfinite(nin):
        return math.nan
    r = float(round(nin))                       # R_forceint
    if r != nin:
        return math.nan
    if not math.isfinite(pp) or r < 0 or pp < 0.0 or pp > 1.0:
        return math.nan
    if r == 0 or pp == 0.0:
        return 0.0
    if pp == 1.0:
        return r
    n = int(r)
    p = pp if pp < 1.0 - pp else 1.0 - pp      # fmin2
    q = 1.0 - p
    np_ = n * p
    r_ = p / q
    g = r_ * (n + 1)
    if pp != s["psave"] or n != s["nsave"]:
        s["psave"] = pp
        s["nsave"] = n
        if np_ < 30.0:
            s["qn"] = _R_pow_di(q, n)
            return _rbinom_np_small(s, n, g, r_, pp)
        ffm = np_ + p
        s["m"] = int(ffm)
        fm = float(s["m"])
        s["fm"] = fm
        npq = np_ * q
        s["npq"] = npq
        s["p1"] = float(int(2.195 * math.sqrt(npq) - 4.6 * q)) + 0.5
        xm = fm + 0.5
        s["xm"] = xm
        s["xl"] = xm - s["p1"]
        s["xr"] = xm + s["p1"]
        s["c"] = 0.134 + 20.5 / (15.3 + fm)
        al = (ffm - s["xl"]) / (ffm - s["xl"] * p)
        s["xll"] = al * (1.0 + 0.5 * al)
        al = (s["xr"] - ffm) / (s["xr"] * q)
        s["xlr"] = al * (1.0 + 0.5 * al)
        s["p2"] = s["p1"] * (1.0 + s["c"] + s["c"])
        s["p3"] = s["p2"] + s["c"] / s["xll"]
        s["p4"] = s["p3"] + s["c"] / s["xlr"]
    elif n == s["nsave"] and np_ < 30.0:
        return _rbinom_np_small(s, n, g, r_, pp)
    return _rbinom_np_large(s, n, g, r_, p, q, np_, pp)


def _rbinom_np_small(s, n, g, r_, pp):
    while True:
        ix = 0
        f = s["qn"]
        u = unif_rand()
        while True:
            if u < f:
                return float(n - ix if pp > 0.5 else ix)
            if ix > 110:
                break
            u -= f
            ix += 1
            f *= (g / ix - r_)


def _rbinom_np_large(s, n, g, r_, p, q, np_, pp):
    f = f1 = f2 = u = v = w = w2 = x = x1 = x2 = z = z2 = 0.0
    while True:
        u = unif_rand() * s["p4"]
        v = unif_rand()
        if u <= s["p1"]:
            ix = int(s["xm"] - s["p1"] * v + u)
            return float(n - ix if pp > 0.5 else ix)
        if u <= s["p2"]:
            x = s["xl"] + (u - s["p1"]) / s["c"]
            v = v * s["c"] + 1.0 - math.fabs(s["xm"] - x) / s["p1"]
            if v > 1.0 or v <= 0.0:
                continue
            ix = int(x)
        else:
            if u > s["p3"]:
                ix = int(s["xr"] - math.log(v) / s["xlr"])
                if ix > n:
                    continue
                v = v * (u - s["p3"]) * s["xlr"]
            else:
                ix = int(s["xl"] + math.log(v) / s["xll"])
                if ix < 0:
                    continue
                v = v * (u - s["p2"]) * s["xll"]
        k = abs(ix - s["m"])
        if k <= 20 or k >= s["npq"] / 2 - 1:
            f = 1.0
            if s["m"] < ix:
                for i in range(s["m"] + 1, ix + 1):
                    f *= (g / i - r_)
            elif s["m"] != ix:
                for i in range(ix + 1, s["m"] + 1):
                    f /= (g / i - r_)
            if v <= f:
                return float(n - ix if pp > 0.5 else ix)
        else:
            amaxp = (k / s["npq"]) * ((k * (k / 3.0 + 0.625) + 0.1666666666666)
                                       / s["npq"] + 0.5)
            ynorm = -k * k / (2.0 * s["npq"])
            alv = math.log(v)
            if alv < ynorm - amaxp:
                return float(n - ix if pp > 0.5 else ix)
            if alv <= ynorm + amaxp:
                x1 = ix + 1
                f1 = s["fm"] + 1.0
                z = n + 1 - s["fm"]
                w = n - ix + 1.0
                z2 = z * z
                x2 = x1 * x1
                f2 = f1 * f1
                w2 = w * w
                if alv <= (s["xm"] * math.log(f1 / x1) + (n - s["m"] + 0.5) * math.log(z / w)
                           + (ix - s["m"]) * math.log(w * p / (x1 * q))
                           + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / f2) / f2) / f2) / f2) / f1 / 166320.0
                           + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / z2) / z2) / z2) / z2) / z / 166320.0
                           + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2) / x1 / 166320.0
                           + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / w2) / w2) / w2) / w2) / w / 166320.):
                    return float(n - ix if pp > 0.5 else ix)


def rbinom(n: int, size, prob) -> np.ndarray:
    """R ``rbinom(n, size, prob)`` scalar/array via the scalar generator, R's
    element order and recycling (src/main/random.c MOD_ITERATE2)."""
    n = _n(n)
    if np.size(size) == 1 and np.size(prob) == 1:
        a = np.full(n, float(np.ravel(size)[0]))
        b = np.full(n, float(np.ravel(prob)[0]))
    else:
        a = np.resize(np.asarray(size, float), n)
        b = np.resize(np.asarray(prob, float), n)
    return np.array([_rbinom_scalar(float(a[i]), float(b[i])) for i in range(n)])


# rpois state (rpois.c statics)
_rp = {"l": 0, "m": 0, "b1": 0.0, "b2": 0.0, "c": 0.0, "c0": 0.0, "c1": 0.0,
       "c2": 0.0, "c3": 0.0, "pp": [0.0] * 36, "p0": 0.0, "p": 0.0, "q": 0.0,
       "s": 0.0, "d": 0.0, "omega": 0.0, "big_l": 0.0, "muprev": 0.0,
       "muprev2": 0.0}


def _rpois_scalar(mu: float) -> float:
    """R ``rpois`` (rpois.c), including the static pp table."""
    s = _rp
    fact = (1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0, 362880.0)
    a0, a1, a2, a3, a4, a5, a6, a7 = (-0.5, 0.3333333, -0.2500068, 0.2000118,
                                      -0.1661269, 0.1421878, -0.1384794, 0.1250060)
    one_7, one_24 = 0.1428571428571428571, 0.0416666666666666667
    if not math.isfinite(mu) or mu < 0:
        return math.nan
    if mu <= 0.0:
        return 0.0
    big_mu = mu >= 10.0
    new_big_mu = False
    if not (big_mu and mu == s["muprev"]):
        if big_mu:
            new_big_mu = True
            s["muprev"] = mu
            s["s"] = math.sqrt(mu)
            s["d"] = 6.0 * mu * mu
            s["big_l"] = float(math.floor(mu - 1.1484))
        else:
            if mu != s["muprev"]:
                s["muprev"] = mu
                s["m"] = max(1, int(mu))
                s["l"] = 0
                q = s["p0"] = s["p"] = math.exp(-mu)
                s["q"] = q
            while True:
                u = unif_rand()
                if u <= s["p0"]:
                    return 0.0
                if s["l"] != 0:
                    for k in range(1 if u <= 0.458 else min(s["l"], s["m"]), s["l"] + 1):
                        if u <= s["pp"][k]:
                            return float(k)
                    if s["l"] == 35:
                        continue
                s["l"] += 1
                for k in range(s["l"], 36):
                    s["p"] *= mu / k
                    s["q"] += s["p"]
                    s["pp"][k] = s["q"]
                    if u <= s["q"]:
                        s["l"] = k
                        return float(k)
                s["l"] = 35
    g = mu + s["s"] * norm_rand()
    pois = -1.0
    if g >= 0.0:
        pois = math.floor(g)
        if pois >= s["big_l"]:
            return pois
        fk = pois
        difmuk = mu - fk
        u = unif_rand()
        if s["d"] * u >= difmuk * difmuk * difmuk:
            return pois
    if new_big_mu or mu != s["muprev2"]:
        s["muprev2"] = mu
        s["omega"] = _M_1_SQRT_2PI / s["s"]
        b1 = one_24 / mu
        b2 = 0.3 * b1 * b1
        c3 = one_7 * b1 * b2
        c2 = b2 - 15.0 * c3
        c1 = b1 - 6.0 * b2 + 45.0 * c3
        c0 = 1.0 - b1 + 3.0 * b2 - 15.0 * c3
        s.update(b1=b1, b2=b2, c3=c3, c2=c2, c1=c1, c0=c0, c=0.1069 / mu)
    if g >= 0.0:
        # Step Q tests the Step S uniform u (Track Z1: was 0.0, off R's path on rejection)
        return _rpois_step_f(s, mu, pois, kflag=0, E=0.0, u=u, fact=fact,
                             coef=(a0, a1, a2, a3, a4, a5, a6, a7))
    while True:
        E = exp_rand()
        u = 2.0 * unif_rand() - 1.0
        t = 1.8 + _fsign(E, u)
        if t > -0.6744:
            pois = math.floor(mu + s["s"] * t)
            return _rpois_step_f(s, mu, pois, kflag=1, E=E, u=u, fact=fact,
                                 coef=(a0, a1, a2, a3, a4, a5, a6, a7))


def _rpois_step_f(s, mu, pois, kflag, E, u, fact, coef):
    a0, a1, a2, a3, a4, a5, a6, a7 = coef
    fk = pois
    difmuk = mu - fk
    if pois < 10:
        px = -mu
        py = math.pow(mu, pois) / fact[int(pois)]
    else:
        del_ = _ONE_12 / fk
        del_ = del_ * (1.0 - 4.8 * del_ * del_)
        v = difmuk / fk
        if math.fabs(v) <= 0.25:
            px = (fk * v * v * (((((((a7 * v + a6) * v + a5) * v + a4) * v + a3) * v + a2) * v + a1) * v + a0)
                  - del_)
        else:
            px = fk * math.log(1.0 + v) - difmuk - del_
        py = _M_1_SQRT_2PI / math.sqrt(fk)
    x = (0.5 - difmuk) / s["s"]
    x *= x
    fx = -0.5 * x
    fy = s["omega"] * (((s["c3"] * x + s["c2"]) * x + s["c1"]) * x + s["c0"])
    if kflag > 0:
        if s["c"] * math.fabs(u) <= py * math.exp(px + E) - fy * math.exp(fx + E):
            return pois
        return _rpois_reject(s, mu, fact, coef)
    if fy - u * fy <= py * math.exp(px - fx):
        return pois
    return _rpois_reject(s, mu, fact, coef)


def _rpois_reject(s, mu, fact, coef):
    """Continue rpois' Step E loop after a rejection in Step F."""
    while True:
        E = exp_rand()
        u = 2.0 * unif_rand() - 1.0
        t = 1.8 + _fsign(E, u)
        if t > -0.6744:
            pois = math.floor(mu + s["s"] * t)
            return _rpois_step_f(s, mu, pois, kflag=1, E=E, u=u, fact=fact, coef=coef)


def rpois(n: int, lam) -> np.ndarray:
    n = _n(n)
    a = np.resize(np.asarray(lam, float), n)
    return np.array([_rpois_scalar(float(a[i])) for i in range(n)])


# rgamma state (rgamma.c statics)
_rg = {"aa": 0.0, "aaa": 0.0, "s": 0.0, "s2": 0.0, "d": 0.0, "q0": 0.0,
       "b": 0.0, "si": 0.0, "c": 0.0}


def _rgamma_scalar(a: float, scale: float) -> float:
    """R ``rgamma`` (rgamma.c), including the static aa/aaa recalculations."""
    s = _rg
    sqrt32 = 5.656854
    exp_m1 = 0.36787944117144232159
    q1, q2, q3, q4, q5, q6, q7 = (0.04166669, 0.02083148, 0.00801191,
                                  0.00144121, -7.388e-5, 2.4511e-4, 2.424e-4)
    a1, a2, a3, a4, a5, a6, a7 = (0.3333333, -0.250003, 0.2000062, -0.1662921,
                                  0.1423657, -0.1367177, 0.1233795)
    if math.isnan(a) or math.isnan(scale):
        return math.nan
    if a <= 0.0 or scale <= 0.0:
        if scale == 0.0 or a == 0.0:
            return 0.0
        return math.nan
    if not math.isfinite(a) or not math.isfinite(scale):
        return math.inf
    if a < 1.0:
        e = 1.0 + exp_m1 * a
        while True:
            p = e * unif_rand()
            if p >= 1.0:
                x = -math.log((e - p) / a)
                if exp_rand() >= (1.0 - a) * math.log(x):
                    break
            else:
                x = math.exp(math.log(p) / a)
                if exp_rand() >= x:
                    break
        return scale * x
    if a != s["aa"]:
        s["aa"] = a
        s2 = a - 0.5
        s["s2"] = s2
        s["s"] = math.sqrt(s2)
        s["d"] = sqrt32 - s["s"] * 12.0
    t = norm_rand()
    x = s["s"] + 0.5 * t
    ret_val = x * x
    if t >= 0.0:
        return scale * ret_val
    u = unif_rand()
    if s["d"] * u <= t * t * t:
        return scale * ret_val
    if a != s["aaa"]:
        s["aaa"] = a
        r = 1.0 / a
        s["q0"] = ((((((q7 * r + q6) * r + q5) * r + q4) * r + q3) * r + q2) * r + q1) * r
        if a <= 3.686:
            s["b"] = 0.463 + s["s"] + 0.178 * s["s2"]
            s["si"] = 1.235
            s["c"] = 0.195 / s["s"] - 0.079 + 0.16 * s["s"]
        elif a <= 13.022:
            s["b"] = 1.654 + 0.0076 * s["s2"]
            s["si"] = 1.68 / s["s"] + 0.275
            s["c"] = 0.062 / s["s"] + 0.024
        else:
            s["b"] = 1.77
            s["si"] = 0.75
            s["c"] = 0.1515 / s["s"]
    if x > 0.0:
        v = t / (s["s"] + s["s"])
        if math.fabs(v) <= 0.25:
            q = s["q0"] + 0.5 * t * t * ((((((a7 * v + a6) * v + a5) * v + a4) * v + a3) * v + a2) * v + a1) * v
        else:
            q = s["q0"] - s["s"] * t + 0.25 * t * t + (s["s2"] + s["s2"]) * math.log(1.0 + v)
        if math.log(1.0 - u) <= q:
            return scale * ret_val
    while True:
        e = exp_rand()
        u = unif_rand()
        u = u + u - 1.0
        if u < 0.0:
            t = s["b"] - s["si"] * e
        else:
            t = s["b"] + s["si"] * e
        if t >= -0.71874483771719:
            v = t / (s["s"] + s["s"])
            if math.fabs(v) <= 0.25:
                q = s["q0"] + 0.5 * t * t * ((((((a7 * v + a6) * v + a5) * v + a4) * v + a3) * v + a2) * v + a1) * v
            else:
                q = s["q0"] - s["s"] * t + 0.25 * t * t + (s["s2"] + s["s2"]) * math.log(1.0 + v)
            if q > 0.0:
                w = math.expm1(q)
                if s["c"] * math.fabs(u) <= w * math.exp(e - 0.5 * t * t):
                    break
    x = s["s"] + 0.5 * t
    return scale * x * x


def rgamma(n: int, shape, rate=None, scale=None) -> np.ndarray:
    """R ``rgamma(n, shape, rate = 1, scale = 1/rate)``: ``scale`` wins when given
    (R errors when both are)."""
    n = _n(n)
    a = np.resize(np.asarray(shape, float), n)
    if scale is not None:
        sc = np.resize(np.asarray(scale, float), n)
    else:
        rt = 1.0 if rate is None else np.asarray(rate, float)
        sc = np.resize(1.0 / rt, n)
    return np.array([_rgamma_scalar(float(a[i]), float(sc[i])) for i in range(n)])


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


def rnbinom(n: int, size, mu) -> np.ndarray:
    """R ``rnbinom(n, size, mu = mu)`` (nmath rnbinom.c ``rnbinom_mu``, recycled
    as stats random2): ``mu == 0 ? 0 : rpois(rgamma(size, mu / size))``. Track Y4."""
    n = _n(n)
    sz = np.resize(np.asarray(size, float), n)
    m = np.resize(np.asarray(mu, float), n)
    out = np.empty(n)
    for i in range(n):
        s, u = float(sz[i]), float(m[i])
        if not math.isfinite(u) or math.isnan(s) or s <= 0 or u < 0:
            out[i] = math.nan
            continue
        if not math.isfinite(s):
            s = float(np.finfo(np.float64).max) / 2.
        out[i] = 0.0 if u == 0 else _rpois_scalar(_rgamma_scalar(s, u / s))
    return out
