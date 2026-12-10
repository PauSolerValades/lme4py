"""R's ``pchisq`` (stats; nmath ``pgamma``) ported from R 4.5.3 src/nmath for
anova()'s ``Pr(>Chisq)`` (Track M): pchisq.c, pgamma.c (pgamma_raw, logcf,
log1pmx, lgamma1p, pd_*, ppois_asymp, dpnorm), dpois.c (dpois_raw), bd0.c
(ebd0 + its float table), stirlerr.c, gamma.c, lgamma.c, lgammacor.c,
chebyshev.c, pnorm.c (pnorm_both), dnorm.c. Same operation order as the C,
which R builds with -O2 -march=nocona (no FMA contraction), so Python's IEEE
doubles give R's bits. libm calls (exp, log, log1p, expm1, C99 ``lgamma`` in
stirlerr) go to the same glibc libm R uses; CPython's own ``math.lgamma`` is a
different algorithm, so ``lgamma`` is called through ctypes.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
import struct

_libm = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
_libm.lgamma.restype = ctypes.c_double
_libm.lgamma.argtypes = [ctypes.c_double]
_c_lgamma = _libm.lgamma

DBL_EPSILON = 2.220446049250313e-16
DBL_MIN = 2.2250738585072014e-308
DBL_MAX = 1.7976931348623157e308
M_LN2 = 0.693147180559945309417232121458
M_2PI = 6.283185307179586476925286766559
M_LN_2PI = 1.837877066409345483560659472811
M_LN_SQRT_2PI = 0.918938533204672741780329736406
M_1_SQRT_2PI = 0.398942280401432677939946059934
M_SQRT_32 = 5.656854249492380195206754896838
M_SQRT_2PI = 2.50662827463100050241576528481104525301
x_LRG = 2.86111748575702815380240589208115399625e+307
INF = math.inf


def _h(s: str) -> float:
    """A C ``float`` table entry (hex literal rounded to float32, then widened)."""
    return struct.unpack("f", struct.pack("f", float.fromhex(s)))[0]


def _fmax2(x: float, y: float) -> float:
    if math.isnan(x) or math.isnan(y):
        return x + y
    return y if x < y else x


def _log1_exp(x: float) -> float:          # R_Log1_Exp
    return math.log(-math.expm1(x)) if x > -M_LN2 else math.log1p(-math.exp(x))


def _log(x: float) -> float:               # C log(): -Inf at 0, NaN below
    return math.log(x) if x > 0 else (-INF if x == 0 else math.nan)


def _exp(x: float) -> float:               # C exp(): no OverflowError
    try:
        return math.exp(x)
    except OverflowError:
        return INF


# ---- chebyshev.c, lgammacor.c, gamma.c, lgamma.c, stirlerr.c --------------------

def chebyshev_eval(x: float, a, n: int) -> float:
    if n < 1 or n > 1000 or x < -1.1 or x > 1.1:
        return math.nan
    twox = x * 2
    b2 = b1 = b0 = 0.0
    for i in range(1, n + 1):
        b2 = b1
        b1 = b0
        b0 = twox * b1 - b2 + a[n - i]
    return (b0 - b2) * 0.5


_ALGMCS = (+.1666389480451863247205729650822e+0, -.1384948176067563840732986059135e-4,
           +.9810825646924729426157171547487e-8, -.1809129475572494194263306266719e-10,
           +.6221098041892605227126015543416e-13, -.3399615005417721944303330599666e-15,
           +.2683181998482698748957538846666e-17, -.2868042435334643284144622399999e-19,
           +.3962837061046434803679306666666e-21, -.6831888753985766870111999999999e-23,
           +.1429227355942498147573333333333e-24, -.3547598158101070547199999999999e-26,
           +.1025680058010470912000000000000e-27, -.3401102254316748799999999999999e-29,
           +.1276642195630062933333333333333e-30)


def lgammacor(x: float) -> float:
    if x < 10:
        return math.nan
    if x < 94906265.62425156:
        tmp = 10 / x
        return chebyshev_eval(tmp * tmp * 2 - 1, _ALGMCS, 5) / x
    return 1 / (x * 12)


_GAMCS = (+.8571195590989331421920062399942e-2, +.4415381324841006757191315771652e-2,
          +.5685043681599363378632664588789e-1, -.4219835396418560501012500186624e-2,
          +.1326808181212460220584006796352e-2, -.1893024529798880432523947023886e-3,
          +.3606925327441245256578082217225e-4, -.6056761904460864218485548290365e-5,
          +.1055829546302283344731823509093e-5, -.1811967365542384048291855891166e-6,
          +.3117724964715322277790254593169e-7, -.5354219639019687140874081024347e-8,
          +.9193275519859588946887786825940e-9, -.1577941280288339761767423273953e-9,
          +.2707980622934954543266540433089e-10, -.4646818653825730144081661058933e-11,
          +.7973350192007419656460767175359e-12, -.1368078209830916025799499172309e-12,
          +.2347319486563800657233471771688e-13, -.4027432614949066932766570534699e-14,
          +.6910051747372100912138336975257e-15, -.1185584500221992907052387126192e-15)
# (gamcs has 42 entries in gamma.c; ngam = 22 are used)


def gammafn(x: float) -> float:
    if math.isnan(x):
        return x
    if x == 0 or (x < 0 and x == math.floor(x)):
        return math.nan
    y = abs(x)
    if y <= 10:
        n = int(x)
        if x < 0:
            n -= 1
        y = x - n
        n -= 1
        value = chebyshev_eval(y * 2 - 1, _GAMCS, 22) + .9375
        if n == 0:
            return value
        if n < 0:
            if y < 2.2474362225598545e-308:
                return INF if x > 0 else -INF
            for i in range(-n):
                value /= (x + i)
            return value
        for i in range(1, n + 1):
            value *= (y + i)
        return value
    if x > 171.61447887182298:
        return INF
    if x < -170.5674972726612:
        return 0.0
    if y <= 50 and y == int(y):
        value = 1.0
        for i in range(2, int(y)):
            value *= i
    else:     # gamma.c: (2*y == (int)2*y) is always true, so stirlerr(y)
        value = _exp((y - 0.5) * _log(y) - y + M_LN_SQRT_2PI + stirlerr(y))
    if x > 0:
        return value
    raise NotImplementedError("gammafn(x < -10) needs sinpi (never reached from pchisq)")


def lgammafn(x: float) -> float:
    if math.isnan(x):
        return x
    if x <= 0 and x == math.trunc(x):
        return INF
    y = abs(x)
    if y < 1e-306:
        return -_log(y)
    if y <= 10:
        return _log(abs(gammafn(x)))
    if y > 2.5327372760800758e+305:
        return INF
    if x > 0:
        if x > 1e17:
            return x * (_log(x) - 1.)
        if x > 4934720.:
            return M_LN_SQRT_2PI + (x - 0.5) * _log(x) - x
        return M_LN_SQRT_2PI + (x - 0.5) * _log(x) - x + lgammacor(x)
    raise NotImplementedError("lgammafn(x < -10) needs sinpi (never reached from pchisq)")


_S = (0.083333333333333333333, 0.00277777777777777777778, 0.00079365079365079365079365,
      0.000595238095238095238095238, 0.0008417508417508417508417508,
      0.0019175269175269175269175262, 0.0064102564102564102564102561,
      0.029550653594771241830065352, 0.17964437236883057316493850, 1.3924322169059011164274315,
      13.402864044168391994478957, 156.84828462600201730636509, 2193.1033333333333333333333,
      36108.771253724989357173269, 691472.26885131306710839498, 15238221.539407416192283370,
      382900751.39141414141414141)
_SFERR_HALVES = (
    0.0, 0.1534264097200273452913848, 0.0810614667953272582196702, 0.0548141210519176538961390,
    0.0413406959554092940938221, 0.03316287351993628748511048, 0.02767792568499833914878929,
    0.02374616365629749597132920, 0.02079067210376509311152277, 0.01848845053267318523077934,
    0.01664469118982119216319487, 0.01513497322191737887351255, 0.01387612882307074799874573,
    0.01281046524292022692424986, 0.01189670994589177009505572, 0.01110455975820691732662991,
    0.010411265261972096497478567, 0.009799416126158803298389475, 0.009255462182712732917728637,
    0.008768700134139385462952823, 0.008330563433362871256469318, 0.007934114564314020547248100,
    0.007573675487951840794972024, 0.007244554301320383179543912, 0.006942840107209529865664152,
    0.006665247032707682442354394, 0.006408994188004207068439631, 0.006171712263039457647532867,
    0.005951370112758847735624416, 0.005746216513010115682023589, 0.005554733551962801371038690)


def _stirl_series(n: float, nn: float, k: int) -> float:
    """(S0-(S1-(...(S_{k-2} - S_{k-1}/nn)/nn...)/nn)/n, as stirlerr.c writes it."""
    r = _S[k - 1]
    for j in range(k - 2, -1, -1):
        r = _S[j] - r / nn
    return r / n


def stirlerr(n: float) -> float:
    if n <= 23.5:
        nn = n + n
        if n <= 15. and nn == int(nn):
            return _SFERR_HALVES[int(nn)]
        if n <= 5.25:
            if n >= 1.:
                l_n = _log(n)
                return _c_lgamma(n) + n * (1 - l_n) + math.ldexp(l_n - M_LN_2PI, -1)
            return lgamma1p(n) - (n + 0.5) * _log(n) + n - M_LN_SQRT_2PI
        nn = n * n
        for lim, k in ((12.8, 7), (12.3, 8), (8.9, 9), (7.3, 11), (6.6, 13), (6.1, 15)):
            if n > lim:
                return _stirl_series(n, nn, k)
        return _stirl_series(n, nn, 17)
    nn = n * n
    for lim, k in ((15.7e6, 1), (6180, 2), (205, 3), (86, 4), (27, 5)):
        if n > lim:
            return _stirl_series(n, nn, k)
    return _stirl_series(n, nn, 6)

# bd0.c bd0_scale[128 + 1][4] (static const float), rows i = 0..128
_BD0_SCALE = [
    (_h("+0x1.62e430p-1"), _h("-0x1.05c610p-29"), _h("-0x1.950d88p-54"), _h("+0x1.d9cc02p-79")),
    (_h("+0x1.5ee02cp-1"), _h("-0x1.6dbe98p-25"), _h("-0x1.51e540p-50"), _h("+0x1.2bfa48p-74")),
    (_h("+0x1.5ad404p-1"), _h("+0x1.86b3e4p-26"), _h("+0x1.9f6534p-50"), _h("+0x1.54be04p-74")),
    (_h("+0x1.570124p-1"), _h("-0x1.9ed750p-25"), _h("-0x1.f37dd0p-51"), _h("+0x1.10b770p-77")),
    (_h("+0x1.5326e4p-1"), _h("-0x1.9b9874p-25"), _h("-0x1.378194p-49"), _h("+0x1.56feb2p-74")),
    (_h("+0x1.4f4528p-1"), _h("+0x1.aca70cp-28"), _h("+0x1.103e74p-53"), _h("+0x1.9c410ap-81")),
    (_h("+0x1.4b5bd8p-1"), _h("-0x1.6a91d8p-25"), _h("-0x1.8e43d0p-50"), _h("-0x1.afba9ep-77")),
    (_h("+0x1.47ae54p-1"), _h("-0x1.abb51cp-25"), _h("+0x1.19b798p-51"), _h("+0x1.45e09cp-76")),
    (_h("+0x1.43fa00p-1"), _h("-0x1.d06318p-25"), _h("-0x1.8858d8p-49"), _h("-0x1.1927c4p-75")),
    (_h("+0x1.3ffa40p-1"), _h("+0x1.1a427cp-25"), _h("+0x1.151640p-53"), _h("-0x1.4f5606p-77")),
    (_h("+0x1.3c7c80p-1"), _h("-0x1.19bf48p-34"), _h("+0x1.05fc94p-58"), _h("-0x1.c096fcp-82")),
    (_h("+0x1.38b320p-1"), _h("+0x1.6b5778p-25"), _h("+0x1.be38d0p-50"), _h("-0x1.075e96p-74")),
    (_h("+0x1.34e288p-1"), _h("+0x1.d9ce1cp-25"), _h("+0x1.316eb8p-49"), _h("+0x1.2d885cp-73")),
    (_h("+0x1.315124p-1"), _h("+0x1.c2fc60p-29"), _h("-0x1.4396fcp-53"), _h("+0x1.acf376p-78")),
    (_h("+0x1.2db954p-1"), _h("+0x1.720de4p-25"), _h("-0x1.d39b04p-49"), _h("-0x1.f11176p-76")),
    (_h("+0x1.2a1b08p-1"), _h("-0x1.562494p-25"), _h("+0x1.a7863cp-49"), _h("+0x1.85dd64p-73")),
    (_h("+0x1.267620p-1"), _h("+0x1.3430e0p-29"), _h("-0x1.96a958p-56"), _h("+0x1.f8e636p-82")),
    (_h("+0x1.23130cp-1"), _h("+0x1.7bebf4p-25"), _h("+0x1.416f1cp-52"), _h("-0x1.78dd36p-77")),
    (_h("+0x1.1faa34p-1"), _h("+0x1.70e128p-26"), _h("+0x1.81817cp-50"), _h("-0x1.c2179cp-76")),
    (_h("+0x1.1bf204p-1"), _h("+0x1.3a9620p-28"), _h("+0x1.2f94c0p-52"), _h("+0x1.9096c0p-76")),
    (_h("+0x1.187ce4p-1"), _h("-0x1.077870p-27"), _h("+0x1.655a80p-51"), _h("+0x1.eaafd6p-78")),
    (_h("+0x1.1501c0p-1"), _h("-0x1.406cacp-25"), _h("-0x1.e72290p-49"), _h("+0x1.5dd800p-73")),
    (_h("+0x1.11cb80p-1"), _h("+0x1.787cd0p-25"), _h("-0x1.efdc78p-51"), _h("-0x1.5380cep-77")),
    (_h("+0x1.0e4498p-1"), _h("+0x1.747324p-27"), _h("-0x1.024548p-51"), _h("+0x1.77a5a6p-75")),
    (_h("+0x1.0b036cp-1"), _h("+0x1.690c74p-25"), _h("+0x1.5d0cc4p-50"), _h("-0x1.c0e23cp-76")),
    (_h("+0x1.077070p-1"), _h("-0x1.a769bcp-27"), _h("+0x1.452234p-52"), _h("+0x1.6ba668p-76")),
    (_h("+0x1.04240cp-1"), _h("-0x1.a686acp-27"), _h("-0x1.ef46b0p-52"), _h("-0x1.5ce10cp-76")),
    (_h("+0x1.00d22cp-1"), _h("+0x1.fc0e10p-25"), _h("+0x1.6ee034p-50"), _h("-0x1.19a2ccp-74")),
    (_h("+0x1.faf588p-2"), _h("+0x1.ef1e64p-27"), _h("-0x1.26504cp-54"), _h("-0x1.b15792p-82")),
    (_h("+0x1.f4d87cp-2"), _h("+0x1.d7b980p-26"), _h("-0x1.a114d8p-50"), _h("+0x1.9758c6p-75")),
    (_h("+0x1.ee1414p-2"), _h("+0x1.2ec060p-26"), _h("+0x1.dc00fcp-52"), _h("+0x1.f8833cp-76")),
    (_h("+0x1.e7e32cp-2"), _h("-0x1.ac796cp-27"), _h("-0x1.a68818p-54"), _h("+0x1.235d02p-78")),
    (_h("+0x1.e108a0p-2"), _h("-0x1.768ba4p-28"), _h("-0x1.f050a8p-52"), _h("+0x1.00d632p-82")),
    (_h("+0x1.dac354p-2"), _h("-0x1.d3a6acp-30"), _h("+0x1.18734cp-57"), _h("-0x1.f97902p-83")),
    (_h("+0x1.d47424p-2"), _h("+0x1.7dbbacp-31"), _h("-0x1.d5ada4p-56"), _h("+0x1.56fcaap-81")),
    (_h("+0x1.ce1af0p-2"), _h("+0x1.70be7cp-27"), _h("+0x1.6f6fa4p-51"), _h("+0x1.7955a2p-75")),
    (_h("+0x1.c7b798p-2"), _h("+0x1.ec36ecp-26"), _h("-0x1.07e294p-50"), _h("-0x1.ca183cp-75")),
    (_h("+0x1.c1ef04p-2"), _h("+0x1.c1dfd4p-26"), _h("+0x1.888eecp-50"), _h("-0x1.fd6b86p-75")),
    (_h("+0x1.bb7810p-2"), _h("+0x1.478bfcp-26"), _h("+0x1.245b8cp-50"), _h("+0x1.ea9d52p-74")),
    (_h("+0x1.b59da0p-2"), _h("-0x1.882b08p-27"), _h("+0x1.31573cp-53"), _h("-0x1.8c249ap-77")),
    (_h("+0x1.af1294p-2"), _h("-0x1.b710f4p-27"), _h("+0x1.622670p-51"), _h("+0x1.128578p-76")),
    (_h("+0x1.a925d4p-2"), _h("-0x1.0ae750p-27"), _h("+0x1.574ed4p-51"), _h("+0x1.084996p-75")),
    (_h("+0x1.a33040p-2"), _h("+0x1.027d30p-29"), _h("+0x1.b9a550p-53"), _h("-0x1.b2e38ap-78")),
    (_h("+0x1.9d31c0p-2"), _h("-0x1.5ec12cp-26"), _h("-0x1.5245e0p-52"), _h("+0x1.2522d0p-79")),
    (_h("+0x1.972a34p-2"), _h("+0x1.135158p-30"), _h("+0x1.a5c09cp-56"), _h("+0x1.24b70ep-80")),
    (_h("+0x1.911984p-2"), _h("+0x1.0995d4p-26"), _h("+0x1.3bfb5cp-50"), _h("+0x1.2c9dd6p-75")),
    (_h("+0x1.8bad98p-2"), _h("-0x1.1d6144p-29"), _h("+0x1.5b9208p-53"), _h("+0x1.1ec158p-77")),
    (_h("+0x1.858b58p-2"), _h("-0x1.1b4678p-27"), _h("+0x1.56cab4p-53"), _h("-0x1.2fdc0cp-78")),
    (_h("+0x1.7f5fa0p-2"), _h("+0x1.3aaf48p-27"), _h("+0x1.461964p-51"), _h("+0x1.4ae476p-75")),
    (_h("+0x1.79db68p-2"), _h("-0x1.7e5054p-26"), _h("+0x1.673750p-51"), _h("-0x1.a11f7ap-76")),
    (_h("+0x1.744f88p-2"), _h("-0x1.cc0e18p-26"), _h("-0x1.1e9d18p-50"), _h("-0x1.6c06bcp-78")),
    (_h("+0x1.6e08ecp-2"), _h("-0x1.5d45e0p-26"), _h("-0x1.c73ec8p-50"), _h("+0x1.318d72p-74")),
    (_h("+0x1.686c80p-2"), _h("+0x1.e9b14cp-26"), _h("-0x1.13bbd4p-50"), _h("-0x1.efeb1cp-78")),
    (_h("+0x1.62c830p-2"), _h("-0x1.a8c70cp-27"), _h("-0x1.5a1214p-51"), _h("-0x1.bab3fcp-79")),
    (_h("+0x1.5d1bdcp-2"), _h("-0x1.4fec6cp-31"), _h("+0x1.423638p-56"), _h("+0x1.ee3feep-83")),
    (_h("+0x1.576770p-2"), _h("+0x1.7455a8p-26"), _h("-0x1.3ab654p-50"), _h("-0x1.26be4cp-75")),
    (_h("+0x1.5262e0p-2"), _h("-0x1.146778p-26"), _h("-0x1.b9f708p-52"), _h("-0x1.294018p-77")),
    (_h("+0x1.4c9f08p-2"), _h("+0x1.e152c4p-26"), _h("-0x1.dde710p-53"), _h("+0x1.fd2208p-77")),
    (_h("+0x1.46d2d8p-2"), _h("+0x1.c28058p-26"), _h("-0x1.936284p-50"), _h("+0x1.9fdd68p-74")),
    (_h("+0x1.41b940p-2"), _h("+0x1.cce0c0p-26"), _h("-0x1.1a4050p-50"), _h("+0x1.bc0376p-76")),
    (_h("+0x1.3bdd24p-2"), _h("+0x1.d6296cp-27"), _h("+0x1.425b48p-51"), _h("-0x1.cddb2cp-77")),
    (_h("+0x1.36b578p-2"), _h("-0x1.287ddcp-27"), _h("-0x1.2d0f4cp-51"), _h("+0x1.38447ep-75")),
    (_h("+0x1.31871cp-2"), _h("+0x1.2a8830p-27"), _h("+0x1.3eae54p-52"), _h("-0x1.898136p-77")),
    (_h("+0x1.2b9304p-2"), _h("-0x1.51d8b8p-28"), _h("+0x1.27694cp-52"), _h("-0x1.fd852ap-76")),
    (_h("+0x1.265620p-2"), _h("-0x1.d98f3cp-27"), _h("+0x1.a44338p-51"), _h("-0x1.56e85ep-78")),
    (_h("+0x1.211254p-2"), _h("+0x1.986160p-26"), _h("+0x1.73c5d0p-51"), _h("+0x1.4a861ep-75")),
    (_h("+0x1.1bc794p-2"), _h("+0x1.fa3918p-27"), _h("+0x1.879c5cp-51"), _h("+0x1.16107cp-78")),
    (_h("+0x1.1675ccp-2"), _h("-0x1.4545a0p-26"), _h("+0x1.c07398p-51"), _h("+0x1.f55c42p-76")),
    (_h("+0x1.111ce4p-2"), _h("+0x1.f72670p-37"), _h("-0x1.b84b5cp-61"), _h("+0x1.a4a4dcp-85")),
    (_h("+0x1.0c81d4p-2"), _h("+0x1.0c150cp-27"), _h("+0x1.218600p-51"), _h("-0x1.d17312p-76")),
    (_h("+0x1.071b84p-2"), _h("+0x1.fcd590p-26"), _h("+0x1.a3a2e0p-51"), _h("+0x1.fe5ef8p-76")),
    (_h("+0x1.01ade4p-2"), _h("-0x1.bb1844p-28"), _h("+0x1.db3cccp-52"), _h("+0x1.1f56fcp-77")),
    (_h("+0x1.fa01c4p-3"), _h("-0x1.12a0d0p-29"), _h("-0x1.f71fb0p-54"), _h("+0x1.e287a4p-78")),
    (_h("+0x1.ef0adcp-3"), _h("+0x1.7b8b28p-28"), _h("-0x1.35bce4p-52"), _h("-0x1.abc8f8p-79")),
    (_h("+0x1.e598ecp-3"), _h("+0x1.5a87e4p-27"), _h("-0x1.134bd0p-51"), _h("+0x1.c2cebep-76")),
    (_h("+0x1.da85d8p-3"), _h("-0x1.df31b0p-27"), _h("+0x1.94c16cp-57"), _h("+0x1.8fd7eap-82")),
    (_h("+0x1.d0fb80p-3"), _h("-0x1.bb5434p-28"), _h("-0x1.ea5640p-52"), _h("-0x1.8ceca4p-77")),
    (_h("+0x1.c765b8p-3"), _h("+0x1.e4d68cp-27"), _h("+0x1.5b59b4p-51"), _h("+0x1.76f6c4p-76")),
    (_h("+0x1.bdc46cp-3"), _h("-0x1.1cbb50p-27"), _h("+0x1.2da010p-51"), _h("+0x1.eb282cp-75")),
    (_h("+0x1.b27980p-3"), _h("-0x1.1b9ce0p-27"), _h("+0x1.7756f8p-52"), _h("+0x1.2ff572p-76")),
    (_h("+0x1.a8bed0p-3"), _h("-0x1.bbe874p-30"), _h("+0x1.85cf20p-56"), _h("+0x1.b9cf18p-80")),
    (_h("+0x1.9ef83cp-3"), _h("+0x1.2769a4p-27"), _h("-0x1.85bda0p-52"), _h("+0x1.8c8018p-79")),
    (_h("+0x1.9525a8p-3"), _h("+0x1.cf456cp-27"), _h("-0x1.7137d8p-52"), _h("-0x1.f158e8p-76")),
    (_h("+0x1.8b46f8p-3"), _h("+0x1.11b12cp-30"), _h("+0x1.9f2104p-54"), _h("-0x1.22836ep-78")),
    (_h("+0x1.83040cp-3"), _h("+0x1.2379e4p-28"), _h("+0x1.b71c70p-52"), _h("-0x1.990cdep-76")),
    (_h("+0x1.790ed4p-3"), _h("+0x1.dc4c68p-28"), _h("-0x1.910ac8p-52"), _h("+0x1.dd1bd6p-76")),
    (_h("+0x1.6f0d28p-3"), _h("+0x1.5cad68p-28"), _h("+0x1.737c94p-52"), _h("-0x1.9184bap-77")),
    (_h("+0x1.64fee8p-3"), _h("+0x1.04bf88p-28"), _h("+0x1.6fca28p-52"), _h("+0x1.8884a8p-76")),
    (_h("+0x1.5c9400p-3"), _h("+0x1.d65cb0p-29"), _h("-0x1.b2919cp-53"), _h("+0x1.b99bcep-77")),
    (_h("+0x1.526e60p-3"), _h("-0x1.c5e4bcp-27"), _h("-0x1.0ba380p-52"), _h("+0x1.d6e3ccp-79")),
    (_h("+0x1.483bccp-3"), _h("+0x1.9cdc7cp-28"), _h("-0x1.5ad8dcp-54"), _h("-0x1.392d3cp-83")),
    (_h("+0x1.3fb25cp-3"), _h("-0x1.a6ad74p-27"), _h("+0x1.5be6b4p-52"), _h("-0x1.4e0114p-77")),
    (_h("+0x1.371fc4p-3"), _h("-0x1.fe1708p-27"), _h("-0x1.78864cp-52"), _h("-0x1.27543ap-76")),
    (_h("+0x1.2cca10p-3"), _h("-0x1.4141b4p-28"), _h("-0x1.ef191cp-52"), _h("+0x1.00ee08p-76")),
    (_h("+0x1.242310p-3"), _h("+0x1.3ba510p-27"), _h("-0x1.d003c8p-51"), _h("+0x1.162640p-76")),
    (_h("+0x1.1b72acp-3"), _h("+0x1.52f67cp-27"), _h("-0x1.fd6fa0p-51"), _h("+0x1.1a3966p-77")),
    (_h("+0x1.10f8e4p-3"), _h("+0x1.129cd8p-30"), _h("+0x1.31ef30p-55"), _h("+0x1.a73e38p-79")),
    (_h("+0x1.08338cp-3"), _h("-0x1.005d7cp-27"), _h("-0x1.661a9cp-51"), _h("+0x1.1f138ap-79")),
    (_h("+0x1.fec914p-4"), _h("-0x1.c482a8p-29"), _h("-0x1.55746cp-54"), _h("+0x1.99f932p-80")),
    (_h("+0x1.ed1794p-4"), _h("+0x1.d06f00p-29"), _h("+0x1.75e45cp-53"), _h("-0x1.d0483ep-78")),
    (_h("+0x1.db5270p-4"), _h("+0x1.87d928p-32"), _h("-0x1.0f52a4p-57"), _h("+0x1.81f4a6p-84")),
    (_h("+0x1.c97978p-4"), _h("+0x1.af1d24p-29"), _h("-0x1.0977d0p-60"), _h("-0x1.8839d0p-84")),
    (_h("+0x1.b78c84p-4"), _h("-0x1.44f124p-28"), _h("-0x1.ef7bc4p-52"), _h("+0x1.9e0650p-78")),
    (_h("+0x1.a58b60p-4"), _h("+0x1.856464p-29"), _h("+0x1.c651d0p-55"), _h("+0x1.b06b0cp-79")),
    (_h("+0x1.9375e4p-4"), _h("+0x1.5595ecp-28"), _h("+0x1.dc3738p-52"), _h("+0x1.86c89ap-81")),
    (_h("+0x1.814be4p-4"), _h("-0x1.c073fcp-28"), _h("-0x1.371f88p-53"), _h("-0x1.5f4080p-77")),
    (_h("+0x1.6f0d28p-4"), _h("+0x1.5cad68p-29"), _h("+0x1.737c94p-53"), _h("-0x1.9184bap-78")),
    (_h("+0x1.60658cp-4"), _h("-0x1.6c8af4p-28"), _h("+0x1.d8ef74p-55"), _h("+0x1.c4f792p-80")),
    (_h("+0x1.4e0110p-4"), _h("+0x1.146b5cp-29"), _h("+0x1.73f7ccp-54"), _h("-0x1.d28db8p-79")),
    (_h("+0x1.3b8758p-4"), _h("+0x1.8b1b70p-28"), _h("-0x1.20aca4p-52"), _h("-0x1.651894p-76")),
    (_h("+0x1.28f834p-4"), _h("+0x1.43b6a4p-30"), _h("-0x1.452af8p-55"), _h("+0x1.976892p-80")),
    (_h("+0x1.1a0fbcp-4"), _h("-0x1.e4075cp-28"), _h("+0x1.1fe618p-52"), _h("+0x1.9d6dc2p-77")),
    (_h("+0x1.075984p-4"), _h("-0x1.4ce370p-29"), _h("-0x1.d9fc98p-53"), _h("+0x1.4ccf12p-77")),
    (_h("+0x1.f0a30cp-5"), _h("+0x1.162a68p-37"), _h("-0x1.e83368p-61"), _h("-0x1.d222a6p-86")),
    (_h("+0x1.cae730p-5"), _h("-0x1.1a8f7cp-31"), _h("-0x1.5f9014p-55"), _h("+0x1.2720c0p-79")),
    (_h("+0x1.ac9724p-5"), _h("-0x1.e8ee08p-29"), _h("+0x1.a7de04p-54"), _h("-0x1.9bba74p-78")),
    (_h("+0x1.868a84p-5"), _h("-0x1.ef8128p-30"), _h("+0x1.dc5eccp-54"), _h("-0x1.58d250p-79")),
    (_h("+0x1.67f950p-5"), _h("-0x1.ed684cp-30"), _h("-0x1.f060c0p-55"), _h("-0x1.b1294cp-80")),
    (_h("+0x1.494accp-5"), _h("+0x1.a6c890p-32"), _h("-0x1.c3ad48p-56"), _h("-0x1.6dc66cp-84")),
    (_h("+0x1.22c71cp-5"), _h("-0x1.8abe2cp-32"), _h("-0x1.7e7078p-56"), _h("-0x1.ddc3dcp-86")),
    (_h("+0x1.03d5d8p-5"), _h("+0x1.79cfbcp-31"), _h("-0x1.da7c4cp-58"), _h("+0x1.4e7582p-83")),
    (_h("+0x1.c98d18p-6"), _h("+0x1.a01904p-31"), _h("-0x1.854164p-55"), _h("+0x1.883c36p-79")),
    (_h("+0x1.8b31fcp-6"), _h("-0x1.356500p-30"), _h("+0x1.c3ab48p-55"), _h("+0x1.b69bdap-80")),
    (_h("+0x1.3cea44p-6"), _h("+0x1.a352bcp-33"), _h("-0x1.8865acp-57"), _h("-0x1.48159cp-81")),
    (_h("+0x1.fc0a8cp-7"), _h("-0x1.e07f84p-32"), _h("+0x1.e7cf6cp-58"), _h("+0x1.3a69c0p-82")),
    (_h("+0x1.7dc474p-7"), _h("+0x1.f810a8p-31"), _h("-0x1.245b5cp-56"), _h("-0x1.a1f4f8p-80")),
    (_h("+0x1.fe02a8p-8"), _h("-0x1.4ef988p-32"), _h("+0x1.1f86ecp-57"), _h("+0x1.20723cp-81")),
    (_h("+0x1.ff00acp-9"), _h("-0x1.d4ef44p-33"), _h("+0x1.2821acp-63"), _h("+0x1.5a6d32p-87")),
    (0.0, 0.0, 0.0, 0.0),
]


# ---- pgamma.c helpers ------------------------------------------------------------

_SCALEFACTOR = 4294967296.0 ** 8          # SQR(SQR(SQR(4294967296.0)))
_M_CUTOFF = M_LN2 * 1024 / DBL_EPSILON     # M_LN2 * DBL_MAX_EXP / DBL_EPSILON


def logcf(x: float, i: float, d: float, eps: float) -> float:
    c1 = 2 * d
    c2 = i + d
    c4 = c2 + d
    a1 = c2
    b1 = i * (c2 - i * x)
    b2 = d * d * x
    a2 = c4 * c2 - b2
    b2 = c4 * b1 - i * b2
    while abs(a2 * b1 - a1 * b2) > abs(eps * b1 * b2):
        c3 = c2 * c2 * x
        c2 += d
        c4 += d
        a1 = c4 * a2 - c3 * a1
        b1 = c4 * b2 - c3 * b1
        c3 = c1 * c1 * x
        c1 += d
        c4 += d
        a2 = c4 * a1 - c3 * a2
        b2 = c4 * b1 - c3 * b2
        if abs(b2) > _SCALEFACTOR:
            a1 /= _SCALEFACTOR; b1 /= _SCALEFACTOR; a2 /= _SCALEFACTOR; b2 /= _SCALEFACTOR
        elif abs(b2) < 1 / _SCALEFACTOR:
            a1 *= _SCALEFACTOR; b1 *= _SCALEFACTOR; a2 *= _SCALEFACTOR; b2 *= _SCALEFACTOR
    return a2 / b2


def log1pmx(x: float) -> float:
    if x > 1 or x < -0.79149064:
        return math.log1p(x) - x
    r = x / (2 + x)
    y = r * r
    if abs(x) < 1e-2:
        two = 2.0
        return r * ((((two / 9 * y + two / 7) * y + two / 5) * y + two / 3) * y - x)
    return r * (2 * y * logcf(y, 3, 2, 1e-14) - x)


_COEFFS = (
    0.3224670334241132182362075833230126e-0, 0.6735230105319809513324605383715000e-1,
    0.2058080842778454787900092413529198e-1, 0.7385551028673985266273097291406834e-2,
    0.2890510330741523285752988298486755e-2, 0.1192753911703260977113935692828109e-2,
    0.5096695247430424223356548135815582e-3, 0.2231547584535793797614188036013401e-3,
    0.9945751278180853371459589003190170e-4, 0.4492623673813314170020750240635786e-4,
    0.2050721277567069155316650397830591e-4, 0.9439488275268395903987425104415055e-5,
    0.4374866789907487804181793223952411e-5, 0.2039215753801366236781900709670839e-5,
    0.9551412130407419832857179772951265e-6, 0.4492469198764566043294290331193655e-6,
    0.2120718480555466586923135901077628e-6, 0.1004322482396809960872083050053344e-6,
    0.4769810169363980565760193417246730e-7, 0.2271109460894316491031998116062124e-7,
    0.1083865921489695409107491757968159e-7, 0.5183475041970046655121248647057669e-8,
    0.2483674543802478317185008663991718e-8, 0.1192140140586091207442548202774640e-8,
    0.5731367241678862013330194857961011e-9, 0.2759522885124233145178149692816341e-9,
    0.1330476437424448948149715720858008e-9, 0.6422964563838100022082448087644648e-10,
    0.3104424774732227276239215783404066e-10, 0.1502138408075414217093301048780668e-10,
    0.7275974480239079662504549924814047e-11, 0.3527742476575915083615072228655483e-11,
    0.1711991790559617908601084114443031e-11, 0.8315385841420284819798357793954418e-12,
    0.4042200525289440065536008957032895e-12, 0.1966475631096616490411045679010286e-12,
    0.9573630387838555763782200936508615e-13, 0.4664076026428374224576492565974577e-13,
    0.2273736960065972320633279596737272e-13, 0.1109139947083452201658320007192334e-13)


def lgamma1p(a: float) -> float:
    if abs(a) >= 0.5:
        return lgammafn(a + 1)
    eulers_const = 0.5772156649015328606065120900824024
    c = 0.2273736845824652515226821577978691e-12
    lgam = c * logcf(-a / 2, 40 + 2, 1, 1e-14)
    for i in range(39, -1, -1):
        lgam = _COEFFS[i] - a * lgam
    return (a * lgam - eulers_const) * a - log1pmx(a)


# ---- bd0.c ebd0, dpois.c dpois_raw ----------------------------------------------

def ebd0(x: float, M: float) -> tuple[float, float]:
    """Returns (yh, yl)."""
    yh = yl = 0.0
    if x == M:
        return yh, yl
    if x == 0:
        return M, yl
    if M == 0:
        return INF, yl
    if M / x == INF:
        return M, yl
    r, e = math.frexp(M / x)
    if M_LN2 * float(-e) > 1. + DBL_MAX / x:
        return INF, yl
    N = 128
    i = int(math.floor((r - 0.5) * (2 * N) + 0.5))
    f = math.floor(1024.0 / (0.5 + i / (2.0 * N)) + 0.5)
    try:
        fg = math.ldexp(f, -(e + 10))
    except OverflowError:
        fg = INF
    if fg == INF:
        return fg, yl

    def add1(d: float) -> None:
        nonlocal yh, yl
        d1 = math.floor(d + 0.5)
        d2 = d - d1
        yh += d1
        yl += d2

    add1(-x * log1pmx((M * fg - x) / x))
    if fg == 1:
        return yh, yl
    for j in range(4):
        add1(x * _BD0_SCALE[i][j])
        add1(-x * _BD0_SCALE[0][j] * e)
        if not math.isfinite(yh):
            return INF, 0.0
    add1(M)
    add1(-M * fg)
    return yh, yl


def dpois_raw(x: float, lam: float, give_log: bool) -> float:
    if lam == 0:
        return (0. if give_log else 1.) if x == 0 else (-INF if give_log else 0.)
    if not math.isfinite(lam) or x < 0:
        return -INF if give_log else 0.
    if x <= lam * DBL_MIN:
        return -lam if give_log else _exp(-lam)
    if lam < x * DBL_MIN:
        if not math.isfinite(x):
            return -INF if give_log else 0.
        v = -lam + x * _log(lam) - lgammafn(x + 1)
        return v if give_log else _exp(v)
    yh, yl = ebd0(x, lam)
    yl += stirlerr(x)
    lrg = x >= x_LRG
    r = M_SQRT_2PI * math.sqrt(x) if lrg else M_2PI * x
    if give_log:
        return -yl - yh - (_log(r) if lrg else 0.5 * _log(r))
    return _exp(-yl) * _exp(-yh) / (r if lrg else math.sqrt(r))


# ---- pnorm.c pnorm_both, dnorm.c ------------------------------------------------

_PA = (2.2352520354606839287, 161.02823106855587881, 1067.6894854603709582,
       18154.981253343561249, 0.065682337918207449113)
_PB = (47.20258190468824187, 976.09855173777669322, 10260.932208618978205, 45507.789335026729956)
_PC = (0.39894151208813466764, 8.8831497943883759412, 93.506656132177855979,
       597.27027639480026226, 2494.5375852903726711, 6848.1904505362823326,
       11602.651437647350124, 9842.7148383839780218, 1.0765576773720192317e-8)
_PD = (22.266688044328115691, 235.38790178262499861, 1519.377599407554805,
       6485.558298266760755, 18615.571640885098091, 34900.952721145977266,
       38912.003286093271411, 19685.429676859990727)
_PP = (0.21589853405795699, 0.1274011611602473639, 0.022235277870649807,
       0.001421619193227893466, 2.9112874951168792e-5, 0.02307344176494017303)
_PQ = (1.28426009614491121, 0.468238212480865118, 0.0659881378689285515,
       0.00378239633202758244, 7.29751555083966205e-5)


def pnorm_both(x: float, i_tail: int, log_p: bool) -> tuple[float, float]:
    """Returns (cum, ccum); only the requested tail(s) are meaningful."""
    cum = ccum = math.nan
    if math.isnan(x):
        return x, x
    eps = DBL_EPSILON * 0.5
    lower, upper = i_tail != 1, i_tail != 0
    y = abs(x)

    def do_del(X: float, temp: float):
        xsq = math.ldexp(math.trunc(math.ldexp(X, 4)), -4)
        dl = (X - xsq) * (X + xsq)
        if log_p:
            c = (-xsq * math.ldexp(xsq, -1)) - math.ldexp(dl, -1) + _log(temp)
            cc = math.nan
            if (lower and x > 0.) or (upper and x <= 0.):
                cc = math.log1p(-_exp(-xsq * math.ldexp(xsq, -1)) * _exp(-math.ldexp(dl, -1)) * temp)
            return c, cc
        c = _exp(-xsq * math.ldexp(xsq, -1)) * _exp(-math.ldexp(dl, -1)) * temp
        return c, 1.0 - c

    def swap(c, cc):
        if x > 0.:
            temp = c
            if lower:
                c = cc
            cc = temp
        return c, cc

    if y <= 0.67448975:
        if y > eps:
            xsq = x * x
            xnum = _PA[4] * xsq
            xden = xsq
            for i in range(3):
                xnum = (xnum + _PA[i]) * xsq
                xden = (xden + _PB[i]) * xsq
        else:
            xnum = xden = 0.0
        temp = x * (xnum + _PA[3]) / (xden + _PB[3])
        if lower:
            cum = 0.5 + temp
        if upper:
            ccum = 0.5 - temp
        if log_p:
            if lower:
                cum = _log(cum)
            if upper:
                ccum = _log(ccum)
    elif y <= M_SQRT_32:
        xnum = _PC[8] * y
        xden = y
        for i in range(7):
            xnum = (xnum + _PC[i]) * y
            xden = (xden + _PD[i]) * y
        temp = (xnum + _PC[7]) / (xden + _PD[7])
        cum, ccum = swap(*do_del(y, temp))
    elif ((log_p and y < 1e170) or (lower and -38.4674 < x < 8.2924)
          or (upper and -8.2924 < x < 38.4674)):
        xsq = 1.0 / (x * x)
        xnum = _PP[5] * xsq
        xden = xsq
        for i in range(4):
            xnum = (xnum + _PP[i]) * xsq
            xden = (xden + _PQ[i]) * xsq
        temp = xsq * (xnum + _PP[4]) / (xden + _PQ[4])
        temp = (M_1_SQRT_2PI - temp) / y
        cum, ccum = swap(*do_del(x, temp))
    else:
        one, zero = (0., -INF) if log_p else (1., 0.)
        cum, ccum = (one, zero) if x > 0 else (zero, one)
    return cum, ccum


def pnorm(x: float, lower_tail: bool, log_p: bool) -> float:
    """pnorm5(x, 0, 1, lower_tail, log_p)."""
    if math.isnan(x):
        return x
    if not math.isfinite(x):
        lo = x < 0
        zero, one = (-INF, 0.) if log_p else (0., 1.)
        return (zero if lower_tail else one) if lo else (one if lower_tail else zero)
    c, cc = pnorm_both(x, 0 if lower_tail else 1, log_p)
    return c if lower_tail else cc


def dnorm(x: float, give_log: bool) -> float:
    """dnorm4(x, 0, 1, give_log)."""
    if math.isnan(x):
        return x
    if not math.isfinite(x):
        return -INF if give_log else 0.
    x = abs(x)
    if x >= 2 * math.sqrt(DBL_MAX):
        return -INF if give_log else 0.
    if give_log:
        return -(M_LN_SQRT_2PI + 0.5 * x * x + _log(1.0))
    if x < 5:
        return M_1_SQRT_2PI * _exp(-0.5 * x * x) / 1.0
    if x > math.sqrt(-2 * M_LN2 * (-1021 + 1 - 53)):
        return 0.
    x1 = math.ldexp(round(math.ldexp(x, 16)), -16)   # R_forceint = nearbyint (ties even)
    x2 = x - x1
    return M_1_SQRT_2PI / 1.0 * (_exp(-0.5 * x1 * x1) * _exp((-0.5 * x2 - x1) * x2))


# ---- pgamma.c --------------------------------------------------------------------

def _dpois_wrap(x_plus_1: float, lam: float, give_log: bool) -> float:
    if not math.isfinite(lam):
        return -INF if give_log else 0.
    if x_plus_1 > 1:
        return dpois_raw(x_plus_1 - 1, lam, give_log)
    if lam > abs(x_plus_1 - 1) * _M_CUTOFF:
        v = -lam - lgammafn(x_plus_1)
        return v if give_log else _exp(v)
    d = dpois_raw(x_plus_1, lam, give_log)
    return d + _log(x_plus_1 / lam) if give_log else d * (x_plus_1 / lam)


def _pgamma_smallx(x: float, alph: float, lower_tail: bool, log_p: bool) -> float:
    sum_, c, n = 0.0, alph, 0.0
    while True:
        n += 1
        c *= -x / n
        term = c / (alph + n)
        sum_ += term
        if not abs(term) > DBL_EPSILON * abs(sum_):
            break
    if lower_tail:
        f1 = math.log1p(sum_) if log_p else 1 + sum_
        if alph > 1:
            f2 = dpois_raw(alph, x, log_p)
            f2 = f2 + x if log_p else f2 * _exp(x)
        elif log_p:
            f2 = alph * _log(x) - lgamma1p(alph)
        else:
            f2 = math.pow(x, alph) / _exp(lgamma1p(alph))
        return f1 + f2 if log_p else f1 * f2
    lf2 = alph * _log(x) - lgamma1p(alph)
    if log_p:
        return _log1_exp(math.log1p(sum_) + lf2)
    f1m1 = sum_
    f2m1 = math.expm1(lf2)
    return -(f1m1 + f2m1 + f1m1 * f2m1)


def _pd_upper_series(x: float, y: float, log_p: bool) -> float:
    term = x / y
    sum_ = term
    while True:
        y += 1
        term *= x / y
        sum_ += term
        if not term > sum_ * DBL_EPSILON:
            break
    return _log(sum_) if log_p else sum_


def _pd_lower_cf(y: float, d: float) -> float:
    f = 0.0
    if y == 0:
        return 0
    f0 = y / d
    if abs(y - 1) < abs(d) * DBL_EPSILON:
        return f0
    if f0 > 1.:
        f0 = 1.
    c2, c4 = y, d
    a1, b1, a2, b2 = 0.0, 1.0, y, d
    while b2 > _SCALEFACTOR:
        a1 /= _SCALEFACTOR; b1 /= _SCALEFACTOR; a2 /= _SCALEFACTOR; b2 /= _SCALEFACTOR
    i, of = 0.0, -1.
    while i < 200000:
        i += 1; c2 -= 1; c3 = i * c2; c4 += 2
        a1 = c4 * a2 + c3 * a1
        b1 = c4 * b2 + c3 * b1
        i += 1; c2 -= 1; c3 = i * c2; c4 += 2
        a2 = c4 * a1 + c3 * a2
        b2 = c4 * b1 + c3 * b2
        if b2 > _SCALEFACTOR:
            a1 /= _SCALEFACTOR; b1 /= _SCALEFACTOR; a2 /= _SCALEFACTOR; b2 /= _SCALEFACTOR
        if b2 != 0:
            f = a2 / b2
            if abs(f - of) <= DBL_EPSILON * _fmax2(f0, abs(f)):
                return f
            of = f
    return f


def _pd_lower_series(lam: float, y: float) -> float:
    term, sum_ = 1.0, 0.0
    while y >= 1 and term > sum_ * DBL_EPSILON:
        term *= y / lam
        sum_ += term
        y -= 1
    if y != math.floor(y):
        f = _pd_lower_cf(y, lam + 1 - y)
        sum_ += term * f
    return sum_


def _dpnorm(x: float, lower_tail: bool, lp: float) -> float:
    if x < 0:
        x = -x
        lower_tail = not lower_tail
    if x > 10 and not lower_tail:
        term = 1 / x
        sum_ = term
        x2 = x * x
        i = 1.0
        while True:
            term *= -i / x2
            sum_ += term
            i += 2
            if not abs(term) > DBL_EPSILON * sum_:
                break
        return 1 / sum_
    return dnorm(x, False) / _exp(lp)


_COEFS_A = (-1e99, 2 / 3., -4 / 135., 8 / 2835., 16 / 8505., -8992 / 12629925.,
            -334144 / 492567075., 698752 / 1477701225.)
_COEFS_B = (-1e99, 1 / 12., 1 / 288., -139 / 51840., -571 / 2488320., 163879 / 209018880.,
            5246819 / 75246796800., -534703531 / 902961561600.)


def _ppois_asymp(x: float, lam: float, lower_tail: bool, log_p: bool) -> float:
    dfm = lam - x
    pt_ = -log1pmx(dfm / x)
    s2pt = math.sqrt(2 * x * pt_)
    if dfm < 0:
        s2pt = -s2pt
    res12 = 0.0
    res1_ig = res1_term = math.sqrt(x)
    res2_ig = res2_term = s2pt
    for i in range(1, 8):
        res12 += res1_ig * _COEFS_A[i]
        res12 += res2_ig * _COEFS_B[i]
        res1_term *= pt_ / i
        res2_term *= 2 * pt_ / (2 * i + 1)
        res1_ig = res1_ig / x + res1_term
        res2_ig = res2_ig / x + res2_term
    elfb = x
    elfb_term = 1.0
    for i in range(1, 8):
        elfb += elfb_term * _COEFS_B[i]
        elfb_term /= x
    if not lower_tail:
        elfb = -elfb
    f = res12 / elfb
    np_ = pnorm(s2pt, not lower_tail, log_p)
    if log_p:
        return np_ + math.log1p(f * _dpnorm(s2pt, not lower_tail, np_))
    return np_ + f * dnorm(s2pt, log_p)


def pgamma_raw(x: float, alph: float, lower_tail: bool, log_p: bool) -> float:
    zero, one = (-INF, 0.) if log_p else (0., 1.)
    if x <= 0.:
        return zero if lower_tail else one          # R_P_bounds_01
    if x >= INF:
        return one if lower_tail else zero
    if x < 1:
        res = _pgamma_smallx(x, alph, lower_tail, log_p)
    elif x <= alph - 1 and x < 0.8 * (alph + 50):
        sum_ = _pd_upper_series(x, alph, log_p)
        d = _dpois_wrap(alph, x, log_p)
        if not lower_tail:
            res = _log1_exp(d + sum_) if log_p else 1 - d * sum_
        else:
            res = sum_ + d if log_p else sum_ * d
    elif alph - 1 < x and alph < 0.8 * (x + 50):
        d = _dpois_wrap(alph, x, log_p)
        if alph < 1:
            if x * DBL_EPSILON > 1 - alph:
                sum_ = one
            else:
                f = _pd_lower_cf(alph, x - (alph - 1)) * x / alph
                sum_ = _log(f) if log_p else f
        else:
            sum_ = _pd_lower_series(x, alph - 1)
            sum_ = math.log1p(sum_) if log_p else 1 + sum_
        if not lower_tail:
            res = sum_ + d if log_p else sum_ * d
        else:
            res = _log1_exp(d + sum_) if log_p else 1 - d * sum_
    else:
        res = _ppois_asymp(alph - 1, x, not lower_tail, log_p)
    if not log_p and res < DBL_MIN / DBL_EPSILON:
        return _exp(pgamma_raw(x, alph, lower_tail, True))
    return res


def pgamma(x: float, alph: float, scale: float, lower_tail: bool = True,
           log_p: bool = False) -> float:
    if math.isnan(x) or math.isnan(alph) or math.isnan(scale):
        return x + alph + scale
    if alph < 0. or scale <= 0.:
        return math.nan
    x /= scale
    if math.isnan(x):
        return x
    if alph == 0.:
        zero, one = (-INF, 0.) if log_p else (0., 1.)
        return (zero if lower_tail else one) if x <= 0 else (one if lower_tail else zero)
    return pgamma_raw(x, alph, lower_tail, log_p)


def pchisq(x: float, df: float, lower_tail: bool = True, log_p: bool = False) -> float:
    """R ``pchisq(x, df, lower.tail, log.p)`` (pchisq.c: pgamma(x, df/2, 2))."""
    x, df = float(x), float(df)
    return pgamma(x, df / 2., 2.0, lower_tail, log_p)
