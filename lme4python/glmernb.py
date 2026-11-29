"""Track Y4: ``glmer.nb`` — negative binomial GLMMs (lme4 2.0-6 R/nbinom.R).

``glmer_nb(formula, data, ...)`` = R ``glmer.nb``: a poisson ``glmer`` fit, a
moment/ML start for theta (``MASS::theta.ml``, MASS 7.3-65), a negative binomial
``glmer`` fit at that theta, then R's ``optimize()`` (Brent ``fmin``, R 4.5.3
src/library/stats/src/optimize.c) over ``log(theta)``, each evaluation a
``refit()`` of the previous fit with the new theta (``refitNB``).

Ported bit for bit: ``digamma``/``trigamma`` (R 4.5.3 src/nmath/polygamma.c
``dpsifn``, the ``m = 1, kode = 1`` case R uses), R's ``sum`` (long double
accumulation), ``Brent_fmin`` and ``optimize``'s final ``f(val)`` call.
"""
from __future__ import annotations

import math
import sys
import warnings

import numpy as np

_LD = np.longdouble           # R's sum(): LDOUBLE accumulation (summary.c rsum)
_DBL_EPSILON = 2.220446049250313e-16
_BVALUES = (                  # Bernoulli numbers, polygamma.c dpsifn
    1.00000000000000000e+00, -5.00000000000000000e-01, 1.66666666666666667e-01,
    -3.33333333333333333e-02, 2.38095238095238095e-02, -3.33333333333333333e-02,
    7.57575757575757576e-02, -2.53113553113553114e-01, 1.16666666666666667e+00,
    -7.09215686274509804e+00, 5.49711779448621554e+01, -5.29124242424242424e+02,
    6.19212318840579710e+03, -8.65802531135531136e+04, 1.42551716666666667e+06,
    -2.72982310678160920e+07, 6.01580873900642368e+08, -1.51163157670921569e+10,
    4.29614643061166667e+11, -1.37116552050883328e+13, 4.88332318973593167e+14,
    -1.92965793419400681e+16)
_N_MAX = 100


def _r_sum(x) -> float:
    s = _LD(0)
    for v in np.asarray(x, dtype=np.float64).ravel():
        s += v
    return float(s)


def _dpsifn1(x: float, n: int) -> float:
    """R nmath ``dpsifn(x, n, kode=1, m=1, &ans, ...)`` for ``x > 0``: returns
    ``ans`` = (-1)^(n+1)/n! * psi(n, x). (shortcut: x <= 0 (reflection) and m > 1
    are not ported; theta.ml only needs x > 0, n in {0, 1}.)"""
    if not x > 0.0:
        raise NotImplementedError("dpsifn for x <= 0 not ported")
    xln = math.log(x)
    lrg = 1 / (2. * _DBL_EPSILON)
    if n == 0 and x * xln > lrg:
        return -xln
    elif n >= 1 and x > n * lrg:
        return math.exp(-n * xln) / n
    nx = 1021                                      # imin2(-i1mach(15), i1mach(16))
    r1m5 = 0.301029995663981195213738894724       # d1mach(5) = M_LOG10_2
    wdtol = max(_DBL_EPSILON * 0.5, 0.5e-18)
    elim = 2.302 * (nx * r1m5 - 3.0)
    rln = min(r1m5 * 53, 18.06)
    fln = max(rln, 3.0) - 3.0
    yint = 3.50 + 0.40 * fln
    slope = 0.21 + fln * (0.0006038 * fln + 0.008677)
    mm = 1
    nn = n + mm - 1
    fn = nn
    t = (fn + 1) * xln
    series = False
    if abs(t) > elim:
        if t <= 0.0:
            return math.nan                        # ierr=2: ML_TREAT_psigam -> NaN
        return 0.0                                 # nz++, mm-- -> ans[0] = 0
    if x < wdtol:
        from .rrng import _R_pow_di
        return _R_pow_di(x, -n - 1)
    xm = yint + slope * fn
    mx = int(xm) + 1
    xmin = float(mx)
    if n != 0:
        xm = -2.302 * rln - min(0.0, xln)
        arg = min(0., xm / n)
        eps = math.exp(arg)
        xm = -arg if abs(arg) < 1.0e-3 else 1. - eps
        fln = x * xm / eps
        xm = xmin - x
        if xm > 7.0 and fln < 15.0:
            series = True
    if series:
        nn = int(fln) + 1
        np_ = n + 1
        t1 = (n + 1) * xln
        t = math.exp(-t1)
        s = t
        den = x
        for _ in range(nn):
            den += 1.
            s += math.pow(den, float(-np_))
        return s
    xdmy = x
    xdmln = xln
    xinc = 0.0
    if x < xmin:
        nx = int(x)
        xinc = xmin - nx
        xdmy = x + xinc
        xdmln = math.log(xdmy)
    t = fn * xdmln
    t1 = xdmln + xdmln
    t2 = t + xdmln
    tk = max(abs(t), max(abs(t1), abs(t2)))
    if tk > elim:
        return 0.0                                 # underflow: nz++, mm-- -> ans[0] = 0
    # L10
    tss = math.exp(-t)
    tt = 0.5 / xdmy
    t1 = tt
    tst = wdtol * tt
    if nn != 0:
        t1 = tt + 1.0 / fn
    rxsq = 1.0 / (xdmy * xdmy)
    ta = 0.5 * rxsq
    t = (fn + 1) * ta
    s = t * _BVALUES[2]
    if abs(s) >= tst:
        tk = 2.0
        for k in range(4, 23):
            t = t * ((tk + fn + 1) / (tk + 1.0)) * ((tk + fn) / (tk + 2.0)) * rxsq
            trm = t * _BVALUES[k - 1]
            if abs(trm) < tst:
                break
            s += trm
            tk += 2.
    s = (s + t1) * tss
    if xinc != 0.0:
        nx = int(xinc)
        np_ = nn + 1
        if nx > _N_MAX:
            return math.nan                        # ierr=3
        if nn == 0:
            for i in range(1, nx + 1):             # L20: PR#13714 order
                s += 1. / (x + (nx - i))
            return s - xdmln                       # L30
        xm = xinc - 1.0
        fx = x + xm
        for _ in range(nx):
            s += math.pow(fx, float(-np_))
            xm -= 1.
            fx = x + xm
    if fn == 0:
        return s - xdmln                           # L30
    return s                                       # ans[mm-1] = s; mm == 1: no lower derivs


def digamma(x: float) -> float:
    """R ``digamma(x)`` (nmath, x > 0)."""
    if math.isnan(x):
        return x
    return -_dpsifn1(x, 0)


def trigamma(x: float) -> float:
    """R ``trigamma(x)`` (nmath, x > 0)."""
    if math.isnan(x):
        return x
    return _dpsifn1(x, 1)


def _vlog(x: np.ndarray) -> np.ndarray:
    return np.array([math.log(v) for v in x])        # libm log, as R (not numpy's SIMD log)


class ThetaML(float):
    """R ``theta.ml``'s value: a number with attributes ``SE`` (and ``warn``)."""
    SE: float
    warn: str | None


def theta_ml(y, mu, n=None, weights=None, limit: int = 10,
             eps: float = _DBL_EPSILON ** 0.25, trace: bool = False) -> ThetaML:
    """``MASS::theta.ml(y, mu, n = sum(weights), weights, limit, eps, trace)``
    (MASS 7.3-65): Newton-Raphson for the negative binomial theta. Elementwise
    arithmetic in R's order; ``sum`` in long double."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    w = np.ones(y.size) if weights is None else np.asarray(weights, dtype=np.float64)
    if n is None:
        n = _r_sum(w)

    def score(th):
        terms = (np.array([digamma(th + v) for v in y]) - digamma(th) + math.log(th) + 1
                 - _vlog(th + mu) - (y + th) / (mu + th))
        return _r_sum(w * terms)

    def info(th):
        mt = mu + th
        terms = (-np.array([trigamma(th + v) for v in y]) + trigamma(th) - 1 / th
                 + 2 / mt - (y + th) / (mt * mt))
        return _r_sum(w * terms)

    t0 = n / _r_sum(w * ((y / mu - 1) * (y / mu - 1)))
    it = 0
    dl = 1.0
    i = math.nan
    if trace:
        print(f"theta.ml: iter {it} 'theta = {_signif6(t0):f}'", file=sys.stderr, end="\n")
    while True:
        it += 1
        if not (it < limit and abs(dl) > eps):
            break
        t0 = abs(t0)
        i = info(t0)
        dl = score(t0) / i
        t0 = t0 + dl
        if trace:
            print(f"theta.ml: iter{it} theta ={_as_char(_signif6(t0))}", file=sys.stderr)
    out_warn = None
    if t0 < 0:
        t0 = 0.0
        warnings.warn("estimate truncated at zero")
        out_warn = "estimate truncated at zero"
    if it == limit:
        warnings.warn("iteration limit reached")
        out_warn = "iteration limit reached"
    res = ThetaML(t0)
    res.SE = math.sqrt(1 / i)
    res.warn = out_warn
    return res


def _signif6(x: float) -> float:
    """R ``signif(x)`` (6 digits). shortcut: C printf rounding, not nmath fprec;
    they can differ on exact decimal ties; only used for trace text."""
    return float(f"{x:.6g}")


def _as_char(x: float) -> str:
    """R ``as.character(<double>)``: 15 significant digits."""
    return f"{x:.15g}"
