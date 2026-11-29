"""R 4.5.3 nmath ``pt``, ``qt``, ``dt``, ``pbeta`` and TOMS 708 ``bratio``
(src/nmath/pt.c, qt.c, dt.c, bd0.c, pbeta.c, toms708.c), ported line by line for
summary.lm / confint.lm in ``lmList`` (Track Z2). Plain Python floats: R's
nmath is compiled without FMA (DESIGN D28); exp/log/pow/sqrt are libm through
``math``. Warnings R prints from nmath (MATHLIB_WARNING) are not reproduced.
"""
from __future__ import annotations

import math

from .pchisq import M_LN2, _exp, _log, pnorm, stirlerr

DBL_EPSILON = 2.220446049250313e-16
DBL_MIN = 2.2250738585072014e-308
DBL_MAX = 1.7976931348623157e308
INF = math.inf
M_PI = math.pi
M_PI_2 = math.pi / 2
M_SQRT_PI = 1.772453850905516027298167483341
M_1_SQRT_2PI = 0.398942280401432677939946059934
M_LN_SQRT_2PI = 0.918938533204672741780329736406
M_SQRT2 = 1.41421356237309504880168872421
ML_NAN = -math.nan        # C's 0.0/0.0 on x86-64: the default NaN has the sign bit set


def _pow(x: float, y: float) -> float:
    try:
        return math.pow(x, y)
    except OverflowError:
        return INF
    except ValueError:
        return ML_NAN


def _log1p(x: float) -> float:
    if x > -1:
        return math.log1p(x)
    return -INF if x == -1 else ML_NAN


def _sqrt(x: float) -> float:
    return math.sqrt(x) if x >= 0 else ML_NAN


def _log1_exp(x: float) -> float:                      # R_Log1_Exp in toms708.c (rexpm1)
    return _log(-rexpm1(x)) if x > -M_LN2 else _log1p(-_exp(x))


def logspace_add(lx: float, ly: float) -> float:
    return max(lx, ly) + _log1p(_exp(-abs(lx - ly)))


# ---- toms708.c ------------------------------------------------------------------------

def bratio(a: float, b: float, x: float, y: float, log_p: bool) -> tuple[float, float, int]:
    """TOMS 708 bratio: (w, w1, ierr) = (I_x(a, b), 1 - I_x(a, b), status)."""
    eps = 2. * (DBL_EPSILON / 2)
    w = w1 = -INF if log_p else 0.
    if math.isnan(x) or math.isnan(y) or math.isnan(a) or math.isnan(b):
        return w, w1, 9
    if a < 0. or b < 0.:
        return w, w1, 1
    if a == 0. and b == 0.:
        return w, w1, 2
    if x < 0. or x > 1.:
        return w, w1, 3
    if y < 0. or y > 1.:
        return w, w1, 4
    z = x + y - 0.5 - 0.5
    if abs(z) > eps * 3.:
        return w, w1, 5
    ierr = 0
    D0, D1 = (-INF, 0.) if log_p else (0., 1.)
    if x == 0.:
        return (w, w1, 6) if a == 0. else (D0, D1, 0)
    if y == 0.:
        return (w, w1, 7) if b == 0. else (D1, D0, 0)
    if a == 0.:
        return D1, D0, 0
    if b == 0.:
        return D0, D1, 0
    eps = max(eps, 1e-15)
    a_lt_b = a < b
    if (b if a_lt_b else a) < eps * .001:
        if log_p:
            if a_lt_b:
                return _log1p(-a / (a + b)), _log(a / (a + b)), 0
            return _log(b / (a + b)), _log1p(-b / (a + b)), 0
        return b / (a + b), a / (a + b), 0

    def end(w, w1, do_swap):
        return (w1, w, ierr) if do_swap else (w, w1, ierr)

    def from_w(w, do_swap):
        if log_p:
            return end(_log(w), _log1p(-w), do_swap)
        return end(w, 0.5 - w + 0.5, do_swap)

    def from_w1(w1, do_swap):
        if log_p:
            return end(_log1p(-w1), _log(w1), do_swap)
        return end(0.5 - w1 + 0.5, w1, do_swap)

    def w_bpser(a0, b0, x0, do_swap):
        w = bpser(a0, b0, x0, eps, log_p)
        return end(w, _log1_exp(w) if log_p else 0.5 - w + 0.5, do_swap)

    def w1_bpser(a0, b0, y0, do_swap):
        w1 = bpser(b0, a0, y0, eps, log_p)
        return end(_log1_exp(w1) if log_p else 0.5 - w1 + 0.5, w1, do_swap)

    if min(a, b) <= 1.:
        do_swap = x > 0.5
        a0, x0, b0, y0 = (b, y, a, x) if do_swap else (a, x, b, y)
        if b0 < min(eps, eps * a0):
            w = fpser(a0, b0, x0, eps, log_p)
            return end(w, _log1_exp(w) if log_p else 0.5 - w + 0.5, do_swap)
        if a0 < min(eps, eps * b0) and b0 * x0 <= 1.:
            return from_w1(apser(a0, b0, x0, eps), do_swap)
        did_bup = False
        n = 0
        if max(a0, b0) > 1.:
            if b0 <= 1.:
                return w_bpser(a0, b0, x0, do_swap)
            if x0 >= 0.29:
                return w1_bpser(a0, b0, y0, do_swap)
            if x0 < 0.1 and _pow(x0 * b0, a0) <= 0.7:
                return w_bpser(a0, b0, x0, do_swap)
            if b0 > 15.:
                w1 = 0.
                skip_bup = True
            else:
                skip_bup = False
        else:
            if a0 >= min(0.2, b0):
                return w_bpser(a0, b0, x0, do_swap)
            if _pow(x0, a0) <= 0.9:
                return w_bpser(a0, b0, x0, do_swap)
            if x0 >= 0.3:
                return w1_bpser(a0, b0, y0, do_swap)
            skip_bup = False
        if not skip_bup:
            n = 20
            w1 = bup(b0, a0, y0, x0, n, eps, False)
            did_bup = True
            b0 += n
        w1, ierr1 = bgrat(b0, a0, y0, x0, w1, 15 * eps, False)
        if w1 == 0 or (0 < w1 < DBL_MIN):
            if did_bup:
                w1 = bup(b0 - n, a0, y0, x0, n, eps, True)
            else:
                w1 = -INF
            w1, ierr1 = bgrat(b0, a0, y0, x0, w1, 15 * eps, True)
            if ierr1:
                ierr = 10 + ierr1
            if log_p:
                return end(_log1_exp(w1), w1, do_swap)
            return end(-math.expm1(w1), _exp(w1), do_swap)
        if ierr1:
            ierr = 10 + ierr1
        return from_w1(w1, do_swap)

    # both a, b > 1
    lam = (((a + b) * y - b if a > b else a - (a + b) * x) if math.isfinite(a + b)
           else a * y - b * x)
    do_swap = lam < 0.
    if do_swap:
        lam = -lam
        a0, x0, b0, y0 = b, y, a, x
    else:
        a0, x0, b0, y0 = a, x, b, y
    go = None
    if b0 < 40.:
        go = "bpser" if (b0 * x0 <= 0.7 or (log_p and lam > 650.)) else "L140"
    elif a0 > b0:
        if b0 <= 100. or lam > b0 * 0.03:
            go = "bfrac"
    elif a0 <= 100.:
        go = "bfrac"
    elif lam > a0 * 0.03:
        go = "bfrac"
    if go is None:
        w = basym(a0, b0, lam, eps * 100., log_p)
        return end(w, _log1_exp(w) if log_p else 0.5 - w + 0.5, do_swap)
    if go == "bpser":
        return w_bpser(a0, b0, x0, do_swap)
    if go == "bfrac":
        w = bfrac(a0, b0, x0, y0, lam, eps * 15., log_p)
        return end(w, _log1_exp(w) if log_p else 0.5 - w + 0.5, do_swap)
    # L140
    n = int(b0)
    b0 -= n
    if b0 == 0.:
        n -= 1
        b0 = 1.
    w = bup(b0, a0, y0, x0, n, eps, False)
    if w < DBL_MIN and log_p:
        b0 += n
        return w_bpser(a0, b0, x0, do_swap)
    if x0 <= 0.7:
        w += bpser(a0, b0, x0, eps, False)
        return from_w(w, do_swap)
    if a0 <= 15.:
        n = 20
        w += bup(a0, b0, x0, y0, n, eps, False)
        a0 += n
    w, ierr1 = bgrat(a0, b0, x0, y0, w, 15 * eps, False)
    if ierr1:
        ierr = 10 + ierr1
    return from_w(w, do_swap)


def fpser(a: float, b: float, x: float, eps: float, log_p: bool) -> float:
    if log_p:
        ans = a * _log(x)
    elif a > eps * 0.001:
        t = a * _log(x)
        if t < exparg(1):
            return 0.
        ans = _exp(t)
    else:
        ans = 1.
    if log_p:
        ans += _log(b) - _log(a)
    else:
        ans *= b / a
    tol = eps / a
    an = a + 1.
    t = x
    s = t / an
    while True:
        an += 1.
        t = x * t
        c = t / an
        s += c
        if not abs(c) > tol:
            break
    if log_p:
        ans += _log1p(a * s)
    else:
        ans *= a * s + 1.
    return ans


def apser(a: float, b: float, x: float, eps: float) -> float:
    g = .577215664901533
    bx = b * x
    t = x - bx
    if b * eps <= 0.02:
        c = _log(x) + psi(b) + g + t
    else:
        c = _log(bx) + g + t
    tol = eps * 5. * abs(c)
    j = 1.
    s = 0.
    while True:
        j += 1.
        t *= x - bx / j
        aj = t / j
        s += aj
        if not abs(aj) > tol:
            break
    return -a * (c + s)


def bpser(a: float, b: float, x: float, eps: float, log_p: bool) -> float:
    if x == 0.:
        return -INF if log_p else 0.
    a0 = min(a, b)
    if a0 >= 1.:
        z = a * _log(x) - betaln(a, b)
        ans = z - _log(a) if log_p else _exp(z) / a
    else:
        b0 = max(a, b)
        if b0 < 8.:
            if b0 <= 1.:
                if log_p:
                    ans = a * _log(x)
                else:
                    ans = _pow(x, a)
                    if ans == 0.:
                        return ans
                apb = a + b
                if apb > 1.:
                    u = a + b - 1.
                    z = (gam1(u) + 1.) / apb
                else:
                    z = gam1(apb) + 1.
                c = (gam1(a) + 1.) * (gam1(b) + 1.) / z
                if log_p:
                    ans += _log(c * (b / apb))
                else:
                    ans *= c * (b / apb)
            else:
                u = gamln1(a0)
                m = int(b0 - 1.)
                if m >= 1:
                    c = 1.
                    for _ in range(m):
                        b0 += -1.
                        c *= b0 / (a0 + b0)
                    u += _log(c)
                z = a * _log(x) - u
                b0 += -1.
                apb = a0 + b0
                if apb > 1.:
                    u = a0 + b0 - 1.
                    t = (gam1(u) + 1.) / apb
                else:
                    t = gam1(apb) + 1.
                if log_p:
                    ans = z + _log(a0 / a) + _log1p(gam1(b0)) - _log(t)
                else:
                    ans = _exp(z) * (a0 / a) * (gam1(b0) + 1.) / t
        else:
            u = gamln1(a0) + algdiv(a0, b0)
            z = a * _log(x) - u
            ans = z + _log(a0 / a) if log_p else a0 / a * _exp(z)
    if ans == (-INF if log_p else 0.) or (not log_p and a <= eps * 0.1):
        return ans
    tol = eps / a
    n = 0.
    s = 0.
    c = 1.
    while True:
        n += 1.
        c *= (0.5 - b / n + 0.5) * x
        w = c / (a + n)
        s += w
        if not (n < 1e7 and abs(w) > tol):
            break
    if log_p:
        ans = ans + _log1p(a * s) if a * s > -1. else -INF
    elif a * s > -1.:
        ans *= (a * s + 1.)
    else:
        ans = 0.
    return ans


def bup(a: float, b: float, x: float, y: float, n: int, eps: float, give_log: bool) -> float:
    apb = a + b
    ap1 = a + 1.
    if n > 1 and a >= 1. and apb >= ap1 * 1.1:
        mu = int(abs(exparg(1)))
        k = int(exparg(0))
        if mu > k:
            mu = k
        d = _exp(-float(mu))
    else:
        mu = 0
        d = 1.
    ret = (brcmp1(mu, a, b, x, y, True) - _log(a) if give_log
           else brcmp1(mu, a, b, x, y, False) / a)
    if n == 1 or (give_log and ret == -INF) or (not give_log and ret == 0.):
        return ret
    nm1 = n - 1
    w = d
    k = 0
    if b > 1.:
        if y > 1e-4:
            r = (b - 1.) * x / y - a
            if r >= 1.:
                k = int(r) if r < nm1 else nm1
        else:
            k = nm1
        for i in range(k):
            l = float(i)
            d *= (apb + l) / (ap1 + l) * x
            w += d
    for i in range(k, nm1):
        l = float(i)
        d *= (apb + l) / (ap1 + l) * x
        w += d
        if d <= eps * w:
            break
    if give_log:
        ret += _log(w)
    else:
        ret *= w
    return ret


def bfrac(a: float, b: float, x: float, y: float, lam: float, eps: float,
          log_p: bool) -> float:
    if not math.isfinite(lam):
        return ML_NAN
    brc = brcomp(a, b, x, y, log_p)
    if math.isnan(brc):
        return ML_NAN
    if not log_p and brc == 0.:
        return 0.
    c = lam + 1.
    c0 = b / a
    c1 = 1. / a + 1.
    yp1 = y + 1.
    n = 0.
    p = 1.
    s = a + 1.
    an = 0.
    bn = 1.
    anp1 = 1.
    bnp1 = c / c1
    r = c1 / c
    while True:
        n += 1.
        w = n * x * (b - n)
        rescale = not math.isfinite(w)
        if rescale:
            w = n * x * math.ldexp(b - n, -20)
        t = n / a
        e = a / s
        alpha = p * (p + c0) * e * e * (w * x)
        e = (t + 1.) / (c1 + t + t)
        beta = w / s + (math.ldexp(n + e * (c + n * yp1), -20) if rescale
                        else n + e * (c + n * yp1))
        p = t + 1.
        s += 2.
        t = alpha * an + beta * anp1
        an = anp1
        anp1 = t
        t = alpha * bn + beta * bnp1
        bn = bnp1
        bnp1 = t
        r0 = r
        r = anp1 / bnp1
        if abs(r - r0) <= eps * r:
            break
        an /= bnp1
        bn /= bnp1
        anp1 = r
        bnp1 = 1.
        if not n < 1000:
            break
    return brc + _log(r) if log_p else brc * r


def _lnx_lny(x: float, y: float) -> tuple[float, float]:
    if x <= .375:
        return _log(x), alnrel(-x)
    if y > .375:
        return _log(x), _log(y)
    return alnrel(-y), _log(y)


def brcomp(a: float, b: float, x: float, y: float, log_p: bool) -> float:
    if x == 0. or y == 0.:
        return -INF if log_p else 0.
    a0 = min(a, b)
    if a0 < 8.:
        lnx, lny = _lnx_lny(x, y)
        z = a * lnx + b * lny
        if a0 >= 1.:
            z -= betaln(a, b)
            return z if log_p else _exp(z)
        b0 = max(a, b)
        if b0 >= 8.:
            u = gamln1(a0) + algdiv(a0, b0)
            return _log(a0) + (z - u) if log_p else a0 * _exp(z - u)
        if b0 <= 1.:
            e_z = z if log_p else _exp(z)
            if not log_p and e_z == 0.:
                return 0.
            apb = a + b
            if apb > 1.:
                z = (gam1(apb - 1.) + 1.) / apb
            else:
                z = gam1(apb) + 1.
            c = (gam1(a) + 1.) * (gam1(b) + 1.) / z
            return (e_z + _log(a0 * c) - _log1p(a0 / b0) if log_p
                    else e_z * (a0 * c) / (a0 / b0 + 1.))
        u = gamln1(a0)
        n = int(b0 - 1.)
        if n >= 1:
            c = 1.
            for _ in range(n):
                b0 += -1.
                c *= b0 / (a0 + b0)
            u = _log(c) + u
        z -= u
        b0 += -1.
        apb = a0 + b0
        if apb > 1.:
            u = a0 + b0 - 1.
            t = (gam1(u) + 1.) / apb
        else:
            t = gam1(apb) + 1.
        return (_log(a0) + z + _log1p(gam1(b0)) - _log(t) if log_p
                else a0 * _exp(z) * (gam1(b0) + 1.) / t)
    const = .398942280401433
    apb = a + b
    lam = ((a - apb * x if a <= b else apb * y - b) if math.isfinite(apb)
           else a * y - b * x)
    if a <= b:
        h = a / b
        x0 = h / (h + 1.)
        y0 = 1. / (h + 1.)
    else:
        h = b / a
        x0 = 1. / (h + 1.)
        y0 = h / (h + 1.)
    e = -lam / a
    u = e - _log(x / x0) if abs(e) > .6 else rlog1(e)
    e = lam / b
    v = rlog1(e) if abs(e) <= .6 else e - _log(y / y0)
    z = -(a * u + b * v) if log_p else _exp(-(a * u + b * v))
    return (-M_LN_SQRT_2PI + .5 * _log(b * x0) + z - bcorr(a, b) if log_p
            else const * _sqrt(b * x0) * z * _exp(-bcorr(a, b)))


def brcmp1(mu: int, a: float, b: float, x: float, y: float, give_log: bool) -> float:
    a0 = min(a, b)
    if a0 < 8.:
        lnx, lny = _lnx_lny(x, y)
        z = a * lnx + b * lny
        if a0 >= 1.:
            z -= betaln(a, b)
            return esum(mu, z, give_log)
        b0 = max(a, b)
        if b0 >= 8.:
            u = gamln1(a0) + algdiv(a0, b0)
            return (_log(a0) + esum(mu, z - u, True) if give_log
                    else a0 * esum(mu, z - u, False))
        if b0 <= 1.:
            ans = esum(mu, z, give_log)
            if ans == (-INF if give_log else 0.):
                return ans
            apb = a + b
            if apb > 1.:
                z = (gam1(apb - 1.) + 1.) / apb
            else:
                z = gam1(apb) + 1.
            c = (_log1p(gam1(a)) + _log1p(gam1(b)) - _log(z) if give_log
                 else (gam1(a) + 1.) * (gam1(b) + 1.) / z)
            return (ans + _log(a0) + c - _log1p(a0 / b0) if give_log
                    else ans * (a0 * c) / (a0 / b0 + 1.))
        u = gamln1(a0)
        n = int(b0 - 1.)
        if n >= 1:
            c = 1.
            for _ in range(n):
                b0 += -1.
                c *= b0 / (a0 + b0)
            u += _log(c)
        z -= u
        b0 += -1.
        apb = a0 + b0
        if apb > 1.:
            t = (gam1(apb - 1.) + 1.) / apb
        else:
            t = gam1(apb) + 1.
        return (_log(a0) + esum(mu, z, True) + _log1p(gam1(b0)) - _log(t) if give_log
                else a0 * esum(mu, z, False) * (gam1(b0) + 1.) / t)
    const = .398942280401433
    apb = a + b
    lam = ((a - apb * x if a <= b else apb * y - b) if math.isfinite(apb)
           else a * y - b * x)
    if a > b:
        h = b / a
        x0 = 1. / (h + 1.)
        y0 = h / (h + 1.)
    else:
        h = a / b
        x0 = h / (h + 1.)
        y0 = 1. / (h + 1.)
    lx0 = -_log1p(b / a)
    e = -lam / a
    u = e - _log(x / x0) if abs(e) > 0.6 else rlog1(e)
    e = lam / b
    v = e - _log(y / y0) if abs(e) > 0.6 else rlog1(e)
    z = esum(mu, -(a * u + b * v), give_log)
    return (_log(const) + (_log(b) + lx0) / 2. + z - bcorr(a, b) if give_log
            else const * _sqrt(b * x0) * z * _exp(-bcorr(a, b)))


def bgrat(a: float, b: float, x: float, y: float, w: float, eps: float,
          log_w: bool) -> tuple[float, int]:
    """Returns (w, ierr): w := w + I_x(a, b) (log scale if log_w)."""
    nterms = 30
    c = [0.] * nterms
    d = [0.] * nterms
    bm1 = b - 0.5 - 0.5
    nu = a + bm1 * 0.5
    lnx = _log(x) if y > 0.375 else alnrel(-y)
    z = -nu * lnx
    if b * z == 0.:
        return w, 1
    log_r = _log(b) + _log1p(gam1(b)) + b * _log(z) + nu * lnx
    log_u = log_r - (algdiv(b, a) + b * _log(nu))
    u = _exp(log_u)
    if log_u == -INF:
        return w, 2
    u_0 = u == 0.
    if log_w:
        l = 0. if w == -INF else _exp(w - log_u)
    else:
        l = 0. if w == 0. else _exp(_log(w) - log_u)
    q_r = grat_r(b, z, log_r, eps)
    v = 0.25 / (nu * nu)
    t2 = lnx * 0.25 * lnx
    j = q_r
    s_ = j
    t = 1.
    cn = 1.
    n2 = 0.
    ierr = 0
    for n in range(1, nterms + 1):
        bp2n = b + n2
        j = (bp2n * (bp2n + 1.) * j + (z + bp2n + 1.) * t) * v
        n2 += 2.
        t *= t2
        cn /= n2 * (n2 + 1.)
        nm1 = n - 1
        c[nm1] = cn
        s = 0.
        if n > 1:
            coef = b - n
            for i in range(1, nm1 + 1):
                s += coef * c[i - 1] * d[nm1 - i]
                coef += b
        d[nm1] = bm1 * cn + s / n
        dj = d[nm1] * j
        s_ += dj
        if s_ <= 0.:
            return w, 3
        if abs(dj) <= eps * (s_ + l):
            ierr = 0
            break
        elif n == nterms:
            ierr = 4
    if log_w:
        w = logspace_add(w, log_u + _log(s_))
    else:
        w += (_exp(log_u + _log(s_)) if u_0 else u * s_)
    return w, ierr


def grat_r(a: float, x: float, log_r: float, eps: float) -> float:
    if a * x == 0.:
        return _exp(-log_r) if x <= a else 0.
    if a == 0.5:
        if x < 0.25:
            p = erf__(_sqrt(x))
            return (0.5 - p + 0.5) * _exp(-log_r)
        sx = _sqrt(x)
        return erfc1(1, sx) / sx * M_SQRT_PI
    if x < 1.1:
        an = 3.
        c = x
        s = x / (a + 3.)
        tol = eps * 0.1 / (a + 1.)
        while True:
            an += 1.
            c *= -(x / an)
            t = c / (a + an)
            s += t
            if not abs(t) > tol:
                break
        j = a * x * ((s / 6. - 0.5 / (a + 2.)) * x + 1. / (a + 1.))
        z = a * _log(x)
        h = gam1(a)
        g = h + 1.
        if (x >= 0.25 and (a < x / 2.59)) or (z > -0.13394):
            l = rexpm1(z)
            q = ((l + 0.5 + 0.5) * j - l) * g - h
            return 0. if q <= 0. else q * _exp(-log_r)
        p = _exp(z) * g * (0.5 - j + 0.5)
        return (0.5 - p + 0.5) * _exp(-log_r)
    a2n_1 = 1.
    a2n = 1.
    b2n_1 = x
    b2n = x + (1. - a)
    c = 1.
    while True:
        a2n_1 = x * a2n + c * a2n_1
        b2n_1 = x * b2n + c * b2n_1
        am0 = a2n_1 / b2n_1
        c += 1.
        c_a = c - a
        a2n = a2n_1 + c_a * a2n
        b2n = b2n_1 + c_a * b2n
        an0 = a2n / b2n
        if not abs(an0 - am0) >= eps * an0:
            break
    return an0


def basym(a: float, b: float, lam: float, eps: float, log_p: bool) -> float:
    num = 20
    e0 = 1.12837916709551
    e1 = .353553390593274
    ln_e0 = 0.120782237635245
    a0 = [0.] * (num + 1)
    b0 = [0.] * (num + 1)
    c = [0.] * (num + 1)
    d = [0.] * (num + 1)
    f = a * rlog1(-lam / a) + b * rlog1(lam / b)
    if log_p:
        t = -f
    else:
        t = _exp(-f)
        if t == 0.:
            return 0
    z0 = _sqrt(f)
    z = z0 / e1 * 0.5
    z2 = f + f
    if a < b:
        h = a / b
        r0 = 1. / (h + 1.)
        r1 = (b - a) / b
        w0 = 1. / _sqrt(a * (h + 1.))
    else:
        h = b / a
        r0 = 1. / (h + 1.)
        r1 = (b - a) / a
        w0 = 1. / _sqrt(b * (h + 1.))
    a0[0] = r1 * .66666666666666663
    c[0] = a0[0] * -0.5
    d[0] = -c[0]
    j0 = 0.5 / e0 * erfc1(1, z0)
    j1 = e1
    s_ = j0 + d[0] * w0 * j1
    s = 1.
    h2 = h * h
    hn = 1.
    w = w0
    znm1 = z
    zn = z2
    for n in range(2, num + 1, 2):
        hn *= h2
        a0[n - 1] = r0 * 2. * (h * hn + 1.) / (n + 2.)
        np1 = n + 1
        s += hn
        a0[np1 - 1] = r1 * 2. * s / (n + 3.)
        for i in range(n, np1 + 1):
            r = (i + 1.) * -0.5
            b0[0] = r * a0[0]
            for m in range(2, i + 1):
                bsum = 0.
                for jj in range(1, m):
                    mmj = m - jj
                    bsum += (jj * r - mmj) * a0[jj - 1] * b0[mmj - 1]
                b0[m - 1] = r * a0[m - 1] + bsum / m
            c[i - 1] = b0[i - 1] / (i + 1.)
            dsum = 0.
            for jj in range(1, i):
                dsum += d[i - jj - 1] * c[jj - 1]
            d[i - 1] = -(dsum + c[i - 1])
        j0 = e1 * znm1 + (n - 1.) * j0
        j1 = e1 * zn + n * j1
        znm1 = z2 * znm1
        zn = z2 * zn
        w *= w0
        t0 = d[n - 1] * w * j0
        w *= w0
        t1 = d[np1 - 1] * w * j1
        s_ += t0 + t1
        if abs(t0) + abs(t1) <= eps * s_:
            break
    if log_p:
        return ln_e0 + t - bcorr(a, b) + _log(s_)
    u = _exp(-bcorr(a, b))
    return e0 * t * u * s_


def exparg(l: int) -> float:
    lnb = .69314718055995
    m = 1024 if l == 0 else -1021 - 1                  # i1mach(16), i1mach(15) - 1
    return m * lnb * .99999


def esum(mu: int, x: float, give_log: bool) -> float:
    if give_log:
        return x + float(mu)
    if x > 0.:
        if mu > 0:
            return _exp(float(mu)) * _exp(x)
        w = mu + x
        if w < 0.:
            return _exp(float(mu)) * _exp(x)
    else:
        if mu < 0:
            return _exp(float(mu)) * _exp(x)
        w = mu + x
        if w > 0.:
            return _exp(float(mu)) * _exp(x)
    return _exp(w)


def rexpm1(x: float) -> float:
    p1, p2 = 9.14041914819518e-10, .0238082361044469
    q1, q2, q3, q4 = -.499999999085958, .107141568980644, -.0119041179760821, 5.95130811860248e-4
    if abs(x) <= 0.15:
        return x * (((p2 * x + p1) * x + 1.) / ((((q4 * x + q3) * x + q2) * x + q1) * x + 1.))
    w = _exp(x)
    if x > 0.:
        return w * (0.5 - 1. / w + 0.5)
    return w - 0.5 - 0.5


def alnrel(a: float) -> float:
    if abs(a) > 0.375:
        return _log(1. + a)
    p1, p2, p3 = -1.29418923021993, .405303492862024, -.0178874546012214
    q1, q2, q3 = -1.62752256355323, .747811014037616, -.0845104217945565
    t = a / (a + 2.)
    t2 = t * t
    w = (((p3 * t2 + p2) * t2 + p1) * t2 + 1.) / (((q3 * t2 + q2) * t2 + q1) * t2 + 1.)
    return t * 2. * w


def rlog1(x: float) -> float:
    a, b = .0566749439387324, .0456512608815524
    p0, p1, p2 = .333333333333333, -.224696413112536, .00620886815375787
    q1, q2 = -1.27408923933623, .354508718369557
    if x < -0.39 or x > 0.57:
        w = x + 0.5 + 0.5
        return x - _log(w)
    if x < -0.18:
        h = x + .3
        h /= .7
        w1 = a - h * .3
    elif x > 0.18:
        h = x * .75 - .25
        w1 = b + h / 3.
    else:
        h = x
        w1 = 0.
    r = h / (h + 2.)
    t = r * r
    w = ((p2 * t + p1) * t + p0) / ((q2 * t + q1) * t + 1.)
    return t * 2. * (1. / (1. - r) - r * w) + w1


_ERF_A = (7.7105849500132e-5, -.00133733772997339, .0323076579225834, .0479137145607681,
          .128379167095513)
_ERF_B = (.00301048631703895, .0538971687740286, .375795757275549)
_ERF_P = (-1.36864857382717e-7, .564195517478974, 7.21175825088309, 43.1622272220567,
          152.98928504694, 339.320816734344, 451.918953711873, 300.459261020162)
_ERF_Q = (1., 12.7827273196294, 77.0001529352295, 277.585444743988, 638.980264465631,
          931.35409485061, 790.950925327898, 300.459260956983)
_ERF_R = (2.10144126479064, 26.2370141675169, 21.3688200555087, 4.6580782871847,
          .282094791773523)
_ERF_S = (94.153775055546, 187.11481179959, 99.0191814623914, 18.0124575948747)


def _poly_pq(ax: float):
    p, q = _ERF_P, _ERF_Q
    top = ((((((p[0] * ax + p[1]) * ax + p[2]) * ax + p[3]) * ax + p[4]) * ax
            + p[5]) * ax + p[6]) * ax + p[7]
    bot = ((((((q[0] * ax + q[1]) * ax + q[2]) * ax + q[3]) * ax + q[4]) * ax
            + q[5]) * ax + q[6]) * ax + q[7]
    return top, bot


def erf__(x: float) -> float:
    c = .564189583547756
    a, b, r, s = _ERF_A, _ERF_B, _ERF_R, _ERF_S
    ax = abs(x)
    if ax <= 0.5:
        t = x * x
        top = (((a[0] * t + a[1]) * t + a[2]) * t + a[3]) * t + a[4] + 1.
        bot = ((b[0] * t + b[1]) * t + b[2]) * t + 1.
        return x * (top / bot)
    if ax <= 4.:
        top, bot = _poly_pq(ax)
        R = 0.5 - _exp(-x * x) * top / bot + 0.5
        return -R if x < 0 else R
    if ax >= 5.8:
        return 1. if x > 0 else -1.
    x2 = x * x
    t = 1. / x2
    top = (((r[0] * t + r[1]) * t + r[2]) * t + r[3]) * t + r[4]
    bot = (((s[0] * t + s[1]) * t + s[2]) * t + s[3]) * t + 1.
    t = (c - top / (x2 * bot)) / ax
    R = 0.5 - _exp(-x2) * t + 0.5
    return -R if x < 0 else R


def erfc1(ind: int, x: float) -> float:
    c = .564189583547756
    a, b, r, s = _ERF_A, _ERF_B, _ERF_R, _ERF_S
    ax = abs(x)
    if ax <= 0.5:
        t = x * x
        top = (((a[0] * t + a[1]) * t + a[2]) * t + a[3]) * t + a[4] + 1.
        bot = ((b[0] * t + b[1]) * t + b[2]) * t + 1.
        ret = 0.5 - x * (top / bot) + 0.5
        if ind != 0:
            ret = _exp(t) * ret
        return ret
    if ax <= 4.:
        top, bot = _poly_pq(ax)
        ret = top / bot
    else:
        if x <= -5.6:
            return _exp(x * x) * 2. if ind != 0 else 2.
        if ind == 0 and (x > 100. or x * x > -exparg(1)):
            return 0.
        t = 1. / (x * x)
        top = (((r[0] * t + r[1]) * t + r[2]) * t + r[3]) * t + r[4]
        bot = (((s[0] * t + s[1]) * t + s[2]) * t + s[3]) * t + 1.
        ret = (c - t * top / bot) / ax
    if ind != 0:
        if x < 0.:
            ret = _exp(x * x) * 2. - ret
    else:
        w = x * x
        t = w
        e = w - t
        ret = (0.5 - e + 0.5) * _exp(-t) * ret
        if x < 0.:
            ret = 2. - ret
    return ret


def gam1(a: float) -> float:
    d = a - 0.5
    t = d - 0.5 if d > 0. else a
    if t < 0.:
        r = (-.422784335098468, -.771330383816272, -.244757765222226, .118378989872749,
             9.30357293360349e-4, -.0118290993445146, .00223047661158249, 2.66505979058923e-4,
             -1.32674909766242e-4)
        s1, s2 = .273076135303957, .0559398236957378
        top = (((((((r[8] * t + r[7]) * t + r[6]) * t + r[5]) * t + r[4]) * t + r[3]) * t
                + r[2]) * t + r[1]) * t + r[0]
        bot = (s2 * t + s1) * t + 1.
        w = top / bot
        if d > 0.:
            return t * w / a
        return a * (w + 0.5 + 0.5)
    if t == 0:
        return 0.
    p = (.577215664901533, -.409078193005776, -.230975380857675, .0597275330452234,
         .0076696818164949, -.00514889771323592, 5.89597428611429e-4)
    q = (1., .427569613095214, .158451672430138, .0261132021441447, .00423244297896961)
    top = (((((p[6] * t + p[5]) * t + p[4]) * t + p[3]) * t + p[2]) * t + p[1]) * t + p[0]
    bot = (((q[4] * t + q[3]) * t + q[2]) * t + q[1]) * t + 1.
    w = top / bot
    if d > 0.:
        return t / a * (w - 0.5 - 0.5)
    return a * w


def gamln1(a: float) -> float:
    if a < 0.6:
        p0, p1, p2, p3 = .577215664901533, .844203922187225, -.168860593646662, -.780427615533591
        p4, p5, p6 = -.402055799310489, -.0673562214325671, -.00271935708322958
        q1, q2, q3 = 2.88743195473681, 3.12755088914843, 1.56875193295039
        q4, q5, q6 = .361951990101499, .0325038868253937, 6.67465618796164e-4
        w = ((((((p6 * a + p5) * a + p4) * a + p3) * a + p2) * a + p1) * a + p0) / \
            ((((((q6 * a + q5) * a + q4) * a + q3) * a + q2) * a + q1) * a + 1.)
        return -a * w
    r0, r1, r2, r3 = .422784335098467, .848044614534529, .565221050691933, .156513060486551
    r4, r5 = .017050248402265, 4.97958207639485e-4
    s1, s2, s3, s4, s5 = (1.24313399877507, .548042109832463, .10155218743983, .00713309612391,
                          1.16165475989616e-4)
    x = a - 0.5 - 0.5
    w = (((((r5 * x + r4) * x + r3) * x + r2) * x + r1) * x + r0) / \
        (((((s5 * x + s4) * x + s3) * x + s2) * x + s1) * x + 1.)
    return x * w


def psi(x: float) -> float:
    piov4 = .785398163397448
    dx0 = 1.461632144968362341262659542325721325
    p1 = (.0089538502298197, 4.77762828042627, 142.441585084029, 1186.45200713425,
          3633.51846806499, 4138.10161269013, 1305.60269827897)
    q1 = (44.8452573429826, 520.752771467162, 2210.0079924783, 3641.27349079381,
          1908.310765963, 6.91091682714533e-6)
    p2 = (-2.12940445131011, -7.01677227766759, -4.48616543918019, -.648157123766197)
    q2 = (32.2703493791143, 89.2920700481861, 54.6117738103215, 7.77788548522962)
    xmax1 = float(2147483647)
    d2 = 0.5 / (DBL_EPSILON / 2)
    if xmax1 > d2:
        xmax1 = d2
    xsmall = 1e-9
    aug = 0.
    if x < 0.5:
        if abs(x) <= xsmall:
            if x == 0.:
                return 0.
            aug = -1. / x
        else:
            w = -x
            sgn = piov4
            if w <= 0.:
                w = -w
                sgn = -sgn
            if w >= xmax1:
                return 0.
            nq = int(w)
            w -= float(nq)
            nq = int(w * 4.)
            w = (w - float(nq) * 0.25) * 4.
            n = nq // 2
            if n + n != nq:
                w = 1. - w
            z = piov4 * w
            m = n // 2
            if m + m != n:
                sgn = -sgn
            n = (nq + 1) // 2
            m = n // 2
            m += m
            if m == n:
                if z == 0.:
                    return 0.
                aug = sgn * (math.cos(z) / math.sin(z) * 4.)
            else:
                aug = sgn * (math.sin(z) / math.cos(z) * 4.)
        x = 1. - x
    if x <= 3.:
        den = x
        upper = p1[0] * x
        for i in range(1, 6):
            den = (den + q1[i - 1]) * x
            upper = (upper + p1[i]) * x
        den = (upper + p1[6]) / (den + q1[5])
        xmx0 = x - dx0
        return den * xmx0 + aug
    if x < xmax1:
        w = 1. / (x * x)
        den = w
        upper = p2[0] * w
        for i in range(1, 4):
            den = (den + q2[i - 1]) * w
            upper = (upper + p2[i]) * w
        aug = upper / (den + q2[3]) - 0.5 / x + aug
    return aug + _log(x)


def betaln(a0: float, b0: float) -> float:
    a = min(a0, b0)
    b = max(a0, b0)
    if a < 8.:
        if a < 1.:
            if b < 8.:
                return gamln(a) + (gamln(b) - gamln(a + b))
            return gamln(a) + algdiv(a, b)
        if a < 2.:
            if b <= 2.:
                return gamln(a) + gamln(b) - gsumln(a, b)
            if b < 8.:
                w = 0.
                return _betaln_L40(a, b, w)
            return gamln(a) + algdiv(a, b)
        if b <= 1e3:
            n = int(a - 1.)
            w = 1.
            for _ in range(n):
                a += -1.
                h = a / b
                w *= h / (h + 1.)
            w = _log(w)
            if b >= 8.:
                return w + gamln(a) + algdiv(a, b)
            return _betaln_L40(a, b, w)
        n = int(a - 1.)
        w = 1.
        for _ in range(n):
            a += -1.
            w *= a / (a / b + 1.)
        return _log(w) - n * _log(b) + (gamln(a) + algdiv(a, b))
    e = .918938533204673
    w = bcorr(a, b)
    h = a / b
    u = -(a - 0.5) * _log(h / (h + 1.))
    v = b * alnrel(h)
    if u > v:
        return _log(b) * -0.5 + e + w - v - u
    return _log(b) * -0.5 + e + w - u - v


def _betaln_L40(a: float, b: float, w: float) -> float:
    n = int(b - 1.)
    z = 1.
    for _ in range(n):
        b += -1.
        z *= b / (a + b)
    return w + _log(z) + (gamln(a) + (gamln(b) - gsumln(a, b)))


def gsumln(a: float, b: float) -> float:
    x = a + b - 2.
    if x <= 0.25:
        return gamln1(x + 1.)
    if x <= 1.25:
        return gamln1(x) + alnrel(x)
    return gamln1(x - 1.) + _log(x * (x + 1.))


_C = (.0833333333333333, -.00277777777760991, 7.9365066682539e-4, -5.9520293135187e-4,
      8.37308034031215e-4, -.00165322962780713)


def bcorr(a0: float, b0: float) -> float:
    c0, c1, c2, c3, c4, c5 = _C
    a = min(a0, b0)
    b = max(a0, b0)
    h = a / b
    c = h / (h + 1.)
    x = 1. / (h + 1.)
    x2 = x * x
    s3 = x + x2 + 1.
    s5 = x + x2 * s3 + 1.
    s7 = x + x2 * s5 + 1.
    s9 = x + x2 * s7 + 1.
    s11 = x + x2 * s9 + 1.
    t = 1. / b
    t *= t
    w = ((((c5 * s11 * t + c4 * s9) * t + c3 * s7) * t + c2 * s5) * t + c1 * s3) * t + c0
    w *= c / b
    t = 1. / a
    t *= t
    return (((((c5 * t + c4) * t + c3) * t + c2) * t + c1) * t + c0) / a + w


def algdiv(a: float, b: float) -> float:
    c0, c1, c2, c3, c4, c5 = _C
    if a > b:
        h = b / a
        c = 1. / (h + 1.)
        x = h / (h + 1.)
        d = a + (b - 0.5)
    else:
        h = a / b
        c = h / (h + 1.)
        x = 1. / (h + 1.)
        d = b + (a - 0.5)
    x2 = x * x
    s3 = x + x2 + 1.
    s5 = x + x2 * s3 + 1.
    s7 = x + x2 * s5 + 1.
    s9 = x + x2 * s7 + 1.
    s11 = x + x2 * s9 + 1.
    t = 1. / (b * b)
    w = ((((c5 * s11 * t + c4 * s9) * t + c3 * s7) * t + c2 * s5) * t + c1 * s3) * t + c0
    w *= c / b
    u = d * alnrel(a / b)
    v = a * (_log(b) - 1.)
    if u > v:
        return w - v - u
    return w - u - v


def gamln(a: float) -> float:
    d = .418938533204673
    c0, c1, c2, c3, c4, c5 = _C
    if a <= 0.8:
        return gamln1(a) - _log(a)
    if a <= 2.25:
        return gamln1(a - 0.5 - 0.5)
    if a < 10.:
        n = int(a - 1.25)
        t = a
        w = 1.
        for _ in range(n):
            t += -1.
            w *= t
        return gamln1(t - 1.) + _log(w)
    t = 1. / (a * a)
    w = (((((c5 * t + c4) * t + c3) * t + c2) * t + c1) * t + c0) / a
    return d + w + (a - 0.5) * (_log(a) - 1.)


# ---- pbeta.c, pt.c, bd0.c, dt.c, qt.c -------------------------------------------------

def pbeta(x: float, a: float, b: float, lower_tail: bool = True, log_p: bool = False) -> float:
    if math.isnan(x) or math.isnan(a) or math.isnan(b):
        return x + a + b
    if a < 0 or b < 0:
        return ML_NAN
    D0, D1 = (-INF, 0.) if log_p else (0., 1.)
    DT0, DT1 = (D0, D1) if lower_tail else (D1, D0)
    if x >= 1:
        return DT1
    if a == 0 or b == 0 or not math.isfinite(a) or not math.isfinite(b):
        if a == 0 and b == 0:
            return -M_LN2 if log_p else 0.5
        if a == 0 or a / b == 0:
            return DT1
        if b == 0 or b / a == 0:
            return DT0
        return DT0 if x < 0.5 else DT1
    if x <= 0:
        return DT0
    x1 = 0.5 - x + 0.5
    w, wc, _ = bratio(a, b, x, x1, log_p)
    return w if lower_tail else wc


def lbeta(a: float, b: float) -> float:
    raise NotImplementedError("lbeta (pt for x^2 > 1e100 n) not ported")


def pt(x: float, n: float, lower_tail: bool = True, log_p: bool = False) -> float:
    """R ``pt(x, df, lower.tail, log.p)``."""
    if math.isnan(x) or math.isnan(n):
        return x + n
    if n <= 0.0:
        return ML_NAN
    D0, D1 = (-INF, 0.) if log_p else (0., 1.)
    if not math.isfinite(x):
        return (D0 if lower_tail else D1) if x < 0 else (D1 if lower_tail else D0)
    if not math.isfinite(n):
        return pnorm(x, lower_tail, log_p)
    nx = 1 + (x / n) * x
    if nx > 1e100:
        lval = -0.5 * n * (2 * _log(abs(x)) - _log(n)) - lbeta(0.5 * n, 0.5) - _log(0.5 * n)
        val = lval if log_p else _exp(lval)
    else:
        val = (pbeta(x * x / (n + x * x), 0.5, n / 2., False, log_p) if n > x * x
               else pbeta(1. / nx, n / 2., 0.5, True, log_p))
    if x <= 0.:
        lower_tail = not lower_tail
    if log_p:
        return _log1p(-0.5 * _exp(val)) if lower_tail else val - M_LN2
    val /= 2.
    return 0.5 - val + 0.5 if lower_tail else val


def bd0(x: float, np_: float) -> float:
    if not math.isfinite(x) or not math.isfinite(np_) or np_ == 0.0:
        return ML_NAN
    if abs(x - np_) < 0.1 * (x + np_):
        d = x - np_
        v = d / (x + np_)
        if d != 0.0 and v == 0.0:
            x_, n_ = math.ldexp(x, -2), math.ldexp(np_, -2)
            v = (x_ - n_) / (x_ + n_)
        s = math.ldexp(d, -1) * v
        if abs(math.ldexp(s, 1)) < DBL_MIN:
            return math.ldexp(s, 1)
        ej = x * v
        v *= v
        for j in range(1, 1000):
            ej *= v
            s_ = s
            s += ej / ((j << 1) + 1)
            if s == s_:
                return math.ldexp(s, 1)
    lg = _log(x / np_) if math.isfinite(x / np_) else _log(x) - _log(np_)
    return x * (lg - 1.) + np_ if x > np_ else x * lg + np_ - x


def dt(x: float, n: float, give_log: bool = False) -> float:
    """R ``dt(x, df, log)``."""
    from .pchisq import dnorm
    if math.isnan(x) or math.isnan(n):
        return x + n
    if n <= 0:
        return ML_NAN
    if not math.isfinite(x):
        return -INF if give_log else 0.
    if not math.isfinite(n):
        return dnorm(x, give_log)
    t = -bd0(n / 2., (n + 1) / 2.) + stirlerr((n + 1) / 2.) - stirlerr(n / 2.)
    x2n = x * x / n
    ax = 0.
    lrg = x2n > 1. / DBL_EPSILON
    if lrg:
        ax = abs(x)
        l_x2n = _log(ax) - _log(n) / 2.
        u = n * l_x2n
    elif x2n > 0.2:
        l_x2n = _log(1 + x2n) / 2.
        u = n * l_x2n
    else:
        l_x2n = _log1p(x2n) / 2.
        u = -bd0(n / 2., (n + x * x) / 2.) + x * x / 2.
    if give_log:
        return t - u - (M_LN_SQRT_2PI + l_x2n)
    I_sqrt = _sqrt(n) / ax if lrg else _exp(-l_x2n)
    return _exp(t - u) * M_1_SQRT_2PI * I_sqrt


def _tanpi(x: float) -> float:
    if math.isnan(x):
        return x
    if not math.isfinite(x):
        return ML_NAN
    x = math.fmod(x, 1.)
    if x <= -0.5:
        x += 1
    elif x > 0.5:
        x -= 1
    if x == 0.:
        return 0.
    if x == 0.5:
        return ML_NAN
    if x == 0.25:
        return 1.
    if x == -0.25:
        return -1.
    return math.tan(M_PI * x)


def qt(p: float, ndf: float, lower_tail: bool = True, log_p: bool = False) -> float:
    """R ``qt(p, df, lower.tail)`` (log_p = FALSE only)."""
    from .rrng import qnorm
    if log_p:
        raise NotImplementedError("qt(log.p = TRUE) not ported")
    eps = 1.e-12
    if math.isnan(p) or math.isnan(ndf):
        return p + ndf
    if p < 0 or p > 1:
        return ML_NAN
    if p == 0:
        return -INF if lower_tail else INF
    if p == 1:
        return INF if lower_tail else -INF
    if ndf <= 0:
        return ML_NAN
    if ndf < 1:
        accu, Eps = 1e-13, 1e-11
        it = 0
        p = p if lower_tail else 0.5 - p + 0.5
        if p > 1 - DBL_EPSILON:
            return INF
        pp = min(1 - DBL_EPSILON, p * (1 + Eps))
        ux = 1.
        while ux < DBL_MAX and pt(ux, ndf, True, False) < pp:
            ux *= 2
        pp = p * (1 - Eps)
        lx = -1.
        while lx > -DBL_MAX and pt(lx, ndf, True, False) > pp:
            lx *= 2
        while True:
            nx = 0.5 * (lx + ux)
            if pt(nx, ndf, True, False) > p:
                ux = nx
            else:
                lx = nx
            it += 1
            rel = (ux - lx) / abs(nx) if nx != 0 else INF       # C: x/0 = Inf
            if not (rel > accu and it < 1000):
                break
        return 0.5 * (lx + ux)
    if ndf > 1e20:
        return qnorm(p if lower_tail else 0.5 - p + 0.5)
    P = p
    neg = (not lower_tail or P < 0.5) and (lower_tail or P > 0.5)
    if neg:
        P = 2 * (p if lower_tail else 0.5 - p + 0.5)
    else:
        P = 2 * ((0.5 - p + 0.5) if lower_tail else p)
    if abs(ndf - 2) < eps:
        if P > DBL_MIN:
            if 3 * P < DBL_EPSILON:
                q = 1 / _sqrt(P)
            elif P > 0.9:
                q = (1 - P) * _sqrt(2 / (P * (2 - P)))
            else:
                q = _sqrt(2 / (P * (2 - P)) - 2)
        else:
            q = INF
    elif ndf < 1 + eps:
        if P == 1.:
            q = 0
        elif P > 0:
            q = 1 / _tanpi(P / 2.)
        else:
            q = INF
    else:
        x = 0.
        a = 1 / (ndf - 0.5)
        b = 48 / (a * a)
        c = ((20700 * a / b - 98) * a - 16) * a + 96.36
        d = ((94.5 / (b + c) - 3) / b + 1) * _sqrt(a * M_PI_2) * ndf
        P_ok1 = True                                   # P > DBL_MIN || !log_p
        y = _pow(d * P, 2.0 / ndf)
        P_ok = y >= DBL_EPSILON
        if not P_ok:
            log_P2 = _log(p) if neg == lower_tail else _log1p(-p)   # R_D_log / R_D_LExp
            x = (_log(d) + M_LN2 + log_P2) / ndf
            y = _exp(2 * x)
        if (ndf < 2.1 and P > 0.5) or y > 0.05 + a:
            if P_ok:
                x = qnorm(0.5 * P)
            else:
                raise NotImplementedError("qt: qnorm(log.p = TRUE) branch not ported")
            y = x * x
            if ndf < 5:
                c += 0.3 * (ndf - 4.5) * (x + 0.6)
            c = (((0.05 * d * x - 5) * x - 7) * x - 2) * x + b + c
            y = (((((0.4 * y + 6.3) * y + 36) * y + 94.5) / c - y - 3) / b + 1) * x
            y = math.expm1(a * y * y)
            q = _sqrt(ndf * y)
        elif not P_ok and x < -M_LN2 * 53:
            q = _sqrt(ndf) * _exp(-x)
        else:
            y = ((1 / (((ndf + 6) / (ndf * y) - 0.089 * d - 0.822) * (ndf + 2) * 3)
                  + 0.5 / (ndf + 4)) * y - 1) * (ndf + 1) / (ndf + 2) + 1 / y
            q = _sqrt(ndf * y)
        if P_ok1:
            M = abs(_sqrt(DBL_MAX / 2.) - ndf)
            it = 0
            while True:
                it += 1
                if not it - 1 < 10:
                    break
                y = dt(q, ndf, False)
                if not y > 0:
                    break
                x = (pt(q, ndf, False, False) - P / 2) / y
                if not (math.isfinite(x) and abs(x) > 1e-14 * abs(q)):
                    break
                F = (q * (ndf + 1) / (2 * (q * q + ndf)) if abs(q) < M
                     else (ndf + 1) / (2 * (q + ndf / q)))
                del_q = x * (1. + x * F)
                if math.isfinite(del_q) and math.isfinite(q + del_q):
                    q += del_q
                elif math.isfinite(x) and math.isfinite(q + x):
                    q += x
                else:
                    break
    return -q if neg else q
