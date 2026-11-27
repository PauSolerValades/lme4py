"""R's ``qchisq`` (nmath qgamma.c, qchisq.c, dgamma.c; R 4.5.3), for profile()'s
cutoff ``sqrt(qchisq(1 - alphamax, nptot))`` (Track O). Same operation order as
the C (R builds nmath without FMA contraction, see lme4python/pchisq.py); libm
calls go to the same glibc. lower_tail = TRUE, log_p = FALSE only (all profile()
needs)."""
from __future__ import annotations

import math

from .pchisq import (DBL_MIN, M_LN2, _exp, _log, dpois_raw, lgamma1p, lgammafn, pgamma,
                     pgamma_raw)
from .rrng import qnorm


def dgamma(x: float, shape: float, scale: float, give_log: bool) -> float:
    if math.isnan(x) or math.isnan(shape) or math.isnan(scale):
        return x + shape + scale
    if shape < 0 or scale <= 0:
        return math.nan
    if x < 0:
        return -math.inf if give_log else 0.
    if shape == 0:
        return math.inf if x == 0 else (-math.inf if give_log else 0.)
    if x == 0:
        if shape < 1:
            return math.inf
        if shape > 1:
            return -math.inf if give_log else 0.
        return -_log(scale) if give_log else 1 / scale
    if shape < 1:
        pr = dpois_raw(shape, x / scale, give_log)
        if give_log:
            return pr + (_log(shape / x) if math.isfinite(shape / x) else _log(shape) - _log(x))
        return pr * shape / x
    pr = dpois_raw(shape - 1, x / scale, give_log)
    return pr - _log(scale) if give_log else pr / scale


def qchisq_appr(p: float, nu: float, g: float, tol: float) -> float:
    """qgamma.c qchisq_appr, lower_tail = TRUE, log_p = FALSE."""
    if math.isnan(p) or math.isnan(nu):
        return p + nu
    if p < 0 or p > 1 or nu <= 0:
        return math.nan
    alpha = 0.5 * nu
    c = alpha - 1
    p1 = _log(p)                                     # R_DT_log(p)
    if nu < (-1.24) * p1:
        lgam1pa = lgamma1p(alpha) if alpha < 0.5 else _log(alpha) + g
        ch = _exp((lgam1pa + p1) / alpha + M_LN2)
    elif nu > 0.32:
        x = qnorm(p, 0., 1.)
        p1 = 2. / (9 * nu)
        ch = nu * math.pow(x * math.sqrt(p1) + 1 - p1, 3)
        if ch > 2.2 * nu + 6:
            ch = -2 * (math.log1p(-p) - c * _log(0.5 * ch) + g)   # R_DT_Clog(p)
    else:
        ch = 0.4
        a = math.log1p(-p) + g + c * M_LN2
        while True:
            q = ch
            p1 = 1. / (1 + ch * (4.67 + ch))
            p2 = ch * (6.73 + ch * (6.66 + ch))
            t = -0.5 + (4.67 + 2 * ch) * p1 - (6.73 + ch * (13.32 + 3 * ch)) / p2
            ch -= (1 - _exp(a + 0.5 * ch) * p2 * p1) / t
            if not abs(q - ch) > tol * abs(ch):
                break
    return ch


_I420, _I2520, _I5040 = 1. / 420., 1. / 2520., 1. / 5040


def qgamma(p: float, alpha: float, scale: float) -> float:
    """qgamma.c qgamma(p, alpha, scale, lower_tail = TRUE, log_p = FALSE)."""
    if math.isnan(p) or math.isnan(alpha) or math.isnan(scale):
        return p + alpha + scale
    if p < 0 or p > 1:                               # R_Q_P01_boundaries(p, 0, Inf)
        return math.nan
    if p == 0:
        return 0.
    if p == 1:
        return math.inf
    if alpha < 0 or scale <= 0:
        return math.nan
    if alpha == 0:
        return 0.
    max_it_Newton = 7 if alpha < 1e-10 else 1
    p_ = p
    g = lgammafn(alpha)
    ch = qchisq_appr(p, 2 * alpha, g, 1e-2)
    if not math.isfinite(ch):
        max_it_Newton = 0
    elif ch < 5e-7:
        max_it_Newton = 20
    elif p_ > (1 - 1e-14) or p_ < 1e-100:
        max_it_Newton = 20
    else:
        c = alpha - 1
        s6 = (120 + c * (346 + 127 * c)) * _I5040
        ch0 = ch
        for _ in range(1000):
            q = ch
            p1 = 0.5 * ch
            p2 = p_ - pgamma_raw(p1, alpha, True, False)
            if not math.isfinite(p2) or ch <= 0:
                ch = ch0
                max_it_Newton = 27
                break
            t = p2 * _exp(alpha * M_LN2 + g + p1 - c * _log(ch))
            b = t / ch
            a = 0.5 * t - b * c
            s1 = (210 + a * (140 + a * (105 + a * (84 + a * (70 + 60 * a))))) * _I420
            s2 = (420 + a * (735 + a * (966 + a * (1141 + 1278 * a)))) * _I2520
            s3 = (210 + a * (462 + a * (707 + 932 * a))) * _I2520
            s4 = (252 + a * (672 + 1182 * a) + c * (294 + a * (889 + 1740 * a))) * _I5040
            s5 = (84 + 2264 * a + c * (1175 + 606 * a)) * _I2520
            ch += t * (1 + 0.5 * t * s1 - b * c * (s1 - b * (s2 - b * (s3 - b * (s4 - b * (s5 - b * s6))))))
            if abs(q - ch) < 5e-7 * ch:
                break
            if abs(q - ch) > 0.1 * ch:
                ch = 0.9 * q if ch < q else 1.1 * q
    # END: final Newton step(s) on the log scale
    x = 0.5 * scale * ch
    if max_it_Newton:
        p = _log(p)
        if x == 0:
            x = DBL_MIN
            p_ = pgamma(x, alpha, scale, True, True)
            if p_ > p * (1. + 1e-7):
                return 0.
        else:
            p_ = pgamma(x, alpha, scale, True, True)
        if p_ == -math.inf:
            return 0
        for i in range(1, max_it_Newton + 1):
            p1 = p_ - p
            if abs(p1) < abs(1e-15 * p):
                break
            g = dgamma(x, alpha, scale, True)
            if g == -math.inf:
                break
            t = p1 * _exp(p_ - g)
            t = x - t
            p_ = pgamma(t, alpha, scale, True, True)
            if abs(p_ - p) > abs(p1) or (i > 1 and abs(p_ - p) == abs(p1)):
                break
            x = t
    return x


def qchisq(p: float, df: float) -> float:
    """R ``qchisq(p, df)`` (lower.tail = TRUE, log.p = FALSE)."""
    return qgamma(float(p), 0.5 * float(df), 2.0)
