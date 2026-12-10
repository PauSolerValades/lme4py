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

import dataclasses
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
        _message(f"theta.ml: iter {it} 'theta = {_signif6(t0):f}'")
    while True:
        it += 1
        if not (it < limit and abs(dl) > eps):
            break
        t0 = abs(t0)
        i = info(t0)
        dl = score(t0) / i
        t0 = t0 + dl
        if trace:
            _message(f"theta.ml: iter{it} theta ={_as_char(_signif6(t0))}")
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


def _message(msg: str) -> None:
    from .driver import log
    log.info(msg)                                    # R message()


def _signif6(x: float) -> float:
    """R ``signif(x)`` (6 digits). shortcut: C printf rounding, not nmath fprec;
    they can differ on exact decimal ties; only used for trace text."""
    return float(f"{x:.6g}")


def _as_char(x: float) -> str:
    """R ``as.character(<double>)``: 15 significant digits."""
    return f"{x:.15g}"


# ---- R optimize(): Brent fmin (R 4.5.3 src/library/stats/src/optimize.c) ----------

_DBL_MAX = sys.float_info.max


def _fcn1(f, x: float) -> float:
    """optimize.c ``fcn1``: a non-finite value becomes +-DBL_MAX with R's warning."""
    v = float(f(x))
    if not math.isfinite(v):
        if v == -math.inf:
            warnings.warn("-Inf replaced by maximally negative value")
            return -_DBL_MAX
        warnings.warn(f"{'NA/NaN' if math.isnan(v) else 'Inf'} replaced by maximum positive value")
        return _DBL_MAX
    return v


def Brent_fmin(ax: float, bx: float, f, tol: float) -> float:
    """R ``Brent_fmin(ax, bx, f, info, tol)``, statement for statement."""
    c = (3. - math.sqrt(5.)) * .5
    eps = math.sqrt(_DBL_EPSILON)
    a, b = ax, bx
    v = a + c * (b - a)
    w = x = v
    d = e = 0.
    fx = f(x)
    fv = fw = fx
    tol3 = tol / 3.
    while True:
        xm = (a + b) * .5
        tol1 = eps * abs(x) + tol3
        t2 = tol1 * 2.
        if abs(x - xm) <= t2 - (b - a) * .5:
            break
        p = q = r = 0.
        if abs(e) > tol1:                            # fit parabola
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.
            if q > 0.:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) >= abs(q * .5 * r) or p <= q * (a - x) or p >= q * (b - x):
            e = b - x if x < xm else a - x           # golden-section step
            d = c * e
        else:                                        # parabolic-interpolation step
            d = p / q
            u = x + d
            if u - a < t2 or b - u < t2:
                d = tol1
                if x >= xm:
                    d = -d
        if abs(d) >= tol1:
            u = x + d
        elif d > 0.:
            u = x + tol1
        else:
            u = x - tol1
        fu = f(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    return x


def optimize(f, interval, tol: float = _DBL_EPSILON ** 0.25) -> dict:
    """R ``optimize(f, interval, tol)`` (minimum): ``do_fmin`` then one more
    ``f(val)`` for the objective (stats/R/nlm.R)."""
    lower, upper = float(min(interval)), float(max(interval))
    if not math.isfinite(lower):
        raise ValueError("invalid 'xmin' value")
    if not math.isfinite(upper):
        raise ValueError("invalid 'xmax' value")
    if lower >= upper:
        raise ValueError("'xmin' not less than 'xmax'")
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError("invalid 'tol' value")
    val = Brent_fmin(lower, upper, lambda x: _fcn1(f, x), tol)
    return {"minimum": val, "objective": f(val)}


# ---- refit() for a GLMM (lme4 2.0-6 R/lmer.R refit.merMod, haveGLMM branch) -------

def _pp_copy(pp):
    """R ``object@pp$copy()``: every field copied, then ``merPredD$new`` (Ut = Zt + 0,
    LamtUt = Lambdat %*% Ut) and ``initializePtr`` (setTheta, updateXwts, updateDecomp)."""
    from ._capi import merPredDPtr
    from .modular import MerPredD, _csc_copy, _csc_matmul
    Lambdat, Ut = _csc_copy(pp.Lambdat), _csc_copy(pp.Zt)
    c = lambda a: np.array(a, dtype=a.dtype, order="F")     # noqa: E731
    new = MerPredD(X=c(pp.X), Lambdat=Lambdat, LamtUt=_csc_matmul(Lambdat, Ut),
                   Lind=c(pp.Lind), RZX=c(pp.RZX), Ut=Ut, Utr=c(pp.Utr), V=c(pp.V),
                   VtV=c(pp.VtV), Vtr=c(pp.Vtr), Xwts=c(pp.Xwts), Zt=_csc_copy(pp.Zt),
                   beta0=c(pp.beta0), delb=c(pp.delb), delu=c(pp.delu), theta=c(pp.theta),
                   u0=c(pp.u0))
    ptr = merPredDPtr(new)
    ptr.initializePtr()
    return new, ptr


def refit_glmm(m, control=None, maxit: int = 100, newresp=None, na_attr=None):
    """R ``refit(object, newresp, control = control)`` for a ``glmer`` fit: same
    model, the fit's (theta, beta) as the start, the fit's optimizer (or
    ``control.optimizer[-1]``), PIRLS restarted from the fit's ``pp`` state.
    ``newresp``: a vector, or an n x 2 matrix for a two-column binomial response
    (Track Z1); ``na_attr`` = attr(newresp, "na.action").
    (shortcut: newweights and factor responses not ported; mustart/etastart from
    the frame not reused -- add when a GLMM refit with them is needed.)"""
    from . import driver
    from .driver import Rho
    from .glmer import GHrule, _mk_glm_resp, _mkdevfun, _mkGlmerMod
    from ._capi import glmFamilyPtr, glmerAGQ, glmerLaplace
    from .modular import mkMkPar, mkMkTheta
    from .compare import _getLower, _getUpper
    ctrl_arg = control
    if ctrl_arg is not None:
        if not ctrl_arg.optCtrl:                         # use the object's optimizer control
            ctrl_arg = dataclasses.replace(ctrl_arg, optCtrl={
                k: v for k, v in m.optinfo.control.items() if k not in ("xst", "xt")})
        control = ctrl_arg
    else:
        control = driver.glmerControl()
    nAGQ = int(m.devcomp.dims["nAGQ"])
    pp, ppPtr = _pp_copy(m.pp.pp)
    fam = m.family                                       # family(object)
    lf = m.lf
    famPtr = glmFamilyPtr(fam.family, fam.link, fam.theta if fam.theta is not None else 1.0)
    frame = m.frame
    if newresp is not None:                              # Track Z1
        from .rformula import RFactor, RMatrix
        if isinstance(newresp, (RFactor, str)) or np.asarray(newresp).dtype.kind not in "biuf":
            raise NotImplementedError("refit(<glmer>, newresp = <factor>) not implemented")
        newresp = np.array(newresp.x if isinstance(newresp, RMatrix) else newresp, dtype=np.float64)
        from .compare import refit_newresp_rows        # lme4 2.1-0 row check
        newresp = refit_newresp_rows(m, newresp, na_attr, len(m.resp.y))
        rcol = next(iter(frame))                         # object@frame[[rcol]] <- newresp
        old = frame[rcol]
        frame = dict(frame)
        frame[rcol] = (RMatrix(newresp.copy(), old.colnames) if isinstance(old, RMatrix)
                       else newresp.copy())
        lf = dataclasses.replace(lf, y=newresp)
    rr = _mk_glm_resp(fam, famPtr, lf.y, lf.weights, lf.offset, None, None)
    if newresp is not None:
        if fam.family == "binomial" and newresp.ndim == 2 and newresp.shape[1] == 2:
            ntot = newresp[:, 0] + newresp[:, 1]         # rowSums (exact for 2 columns)
            newresp = newresp[:, 0] / ntot
            # rr$setWeights(ntot): weights, sqrtrwt, ldW. shortcut: equal to mkRespMod's
            # prior weights * n unless prior weights were given (needs lm_setWeights, C API)
            if bits_differ(rr.weights, ntot):
                raise NotImplementedError("refit of a two-column binomial response with "
                                          "prior weights (rr$setWeights) not implemented")
        if newresp.ravel().size != rr.y.size:
            raise ValueError("length(newresp <- as.numeric(as.vector(newresp))) == "
                             "length(rr$y) is not TRUE")
    GQmat = GHrule(nAGQ)
    fac = (list(m.flist.values())[0].codes + 1).astype(np.int32)
    # lme4 2.1-0: the refit control's disp_method/maxPhiIter (qEff: the default NA)
    dispProfile, maxPhiIter = control.disp_method == "moment", int(control.maxPhiIter)
    if nAGQ <= 1:                                        # glmerPwrssUpdate, compDev
        glmerLaplace(ppPtr, rr.ptr, GQmat.shape[0], control.tol_pwrss, maxit, 0,
                     dispProfile, maxPhiIter)
    else:
        glmerAGQ(ppPtr, rr.ptr, control.tol_pwrss, maxit, GQmat, fac, 0,
                 dispProfile, maxPhiIter)
    reCovs = m.reCovs
    rho = Rho(pp, rr, ppPtr, rr.ptr, mkMkPar(reCovs), mkMkTheta(reCovs))
    rho.tolPwrss = m.devcomp.cmp["tolPwrss"]
    rho.compDev = m.devcomp.dims["compDev"]
    dims = m.devcomp.dims       # lme4 2.1-0: the fit's settings; NA -> R's defaults
    na = lambda k: dims.get(k, math.nan) != dims.get(k, math.nan)
    rho.dispProfile = True if na("dispProfile") else bool(dims["dispProfile"])
    rho.maxPhiIter = 100 if na("maxPhiIter") else int(dims["maxPhiIter"])
    rho.qEff = math.nan if na("qEff") else float(dims["qEff"])
    rho.nAGQ = nAGQ
    rho.lp0 = ppPtr.linPred(1.0)
    rho.baseOffset = np.array(m.resp.offset, dtype=np.float64)   # forceCopy
    rho.GQmat = GQmat
    rho.fac = fac
    rho.verbose = 0
    rho.maxit = int(maxit)
    lower, upper = _getLower(m), _getUpper(m)
    rho.npar = lower.size
    rho.dpars = np.arange(lower.size)
    ff = _mkdevfun(rho, nAGQ)
    x0 = rho.mkPar(pp.theta.copy())
    if nAGQ > 0:
        nb = len(m.beta)
        x0 = np.concatenate([x0, np.asarray(m.beta, dtype=np.float64)])
        lower = np.concatenate([lower, np.full(nb, -np.inf)])
        upper = np.concatenate([upper, np.full(nb, np.inf)])
    rho.lower, rho.upper = lower, upper

    def rec(par):
        d = ff(par)
        tr = driver._TRACE.get()
        if tr is not None:
            tr.append((driver._PHASE.get(), np.array(par, dtype=np.float64), d, nAGQ))
        return d
    rec.rho = rho
    optimizer = m.optinfo.optimizer
    if ctrl_arg is not None and ctrl_arg.optimizer is not None:
        newopt = ctrl_arg.optimizer
        optimizer = newopt if isinstance(newopt, str) else newopt[-1]
    opt = driver.optwrap(optimizer, rec, x0, lower=lower, upper=upper,
                         control=control.optCtrl, calc_derivs=m.optinfo.derivs is not None)
    cc = driver.checkConv(opt["derivs"], opt["par"], ctrl=control, lbound=lower, ubound=upper)
    if nAGQ > 0:
        rr.ptr.setOffset(rho.baseOffset)
    out = _mkGlmerMod(rho, opt, lf, lme4conv=cc)
    out.frame, out.call = frame, dict(m.call)
    return out


def bits_differ(a, b) -> bool:
    return np.asarray(a, "<f8").tobytes() != np.asarray(b, "<f8").tobytes()


# ---- glmer.nb (lme4 2.0-6 R/nbinom.R) ----------------------------------------------

def getNBdisp(m) -> float:
    """lme4 ``getNBdisp(object)``: the family's theta."""
    return m.family.theta


def setNBdisp(m, theta: float):
    """lme4 ``setNBdisp(object, theta)``: the fit with family
    ``negative.binomial(theta)``. R also builds a glmResp from the old fields at
    the new theta; refit() discards it (it builds its own from the frame), so only
    the family is carried."""
    import copy
    from .glmer import negative_binomial
    out = copy.copy(m)
    out.family = negative_binomial(theta, m.family.link)
    return out


def refitNB(m, theta: float, control=None):
    """lme4 ``refitNB(object, theta, control)``."""
    return refit_glmm(setNBdisp(m, theta), control=control)


def _all_equal(target: float, current: float, tolerance: float = 1.5e-8) -> bool:
    """R ``isTRUE(all.equal(target, current))`` for two numbers."""
    xy = abs(target - current)
    xn = abs(target)
    if math.isfinite(xn) and xn > tolerance:
        xy = xy / xn
    return xy <= tolerance


def optTheta(m, interval=(-5, 5), tol: float = _DBL_EPSILON ** 0.25, verbose: bool = False,
             control=None):
    """lme4 ``optTheta``: ``optimize()`` of ``-2*logLik(refitNB(lastfit, exp(t)))``
    over ``t = log(theta)``, each refit starting from the previous one."""
    state = {"lastfit": m, "it": 0, "warnings": []}

    def NBfun(t: float) -> float:
        # factory(refitNB, types = c("message", "warning")): keep the last fit's
        # warnings, re-issued at the end. shortcut: messages are not captured.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            state["lastfit"] = refitNB(state["lastfit"], theta=math.exp(t), control=control)
        state["warnings"] = [str(w.message) for w in caught]
        lf = state["lastfit"]
        dev = -2 * lf.logLik
        state["it"] += 1
        if verbose:
            sys.stdout.write("%2d: th=%#15.10g, dev=%#14.8f, beta[1]=%#14.8f\n"
                             % (state["it"], math.exp(t), dev, lf.beta[0]))
        return dev
    optval = optimize(NBfun, interval=interval, tol=tol)
    lastfit = state["lastfit"]
    if not _all_equal(optval["minimum"], math.log(getNBdisp(lastfit))):
        raise AssertionError("all.equal(optval$minimum, log(getNBdisp(lastfit))) is not TRUE")
    lastfit.nevals = state["it"]
    from .glmer import negative_binomial
    lastfit.call = dict(lastfit.call)
    lastfit.call["family"] = negative_binomial(math.exp(optval["minimum"]), lastfit.family.link)
    for w in state["warnings"]:
        warnings.warn(w)
    return lastfit


def est_theta(m, limit: int = 20, eps: float = _DBL_EPSILON ** 0.25, trace: bool = False):
    """lme4 ``est_theta``: ``theta.ml`` from the response, the fitted means and
    the prior weights of a (poisson) fit."""
    return theta_ml(np.asarray(m.lf.y, dtype=np.float64), np.asarray(m.resp.mu, dtype=np.float64),
                    weights=m.resp.weights, limit=limit, eps=eps, trace=trace)


def glmer_nb(formula: str, data, interval=None, tol: float = 5e-5, verbose: bool = False,
             nb_control=None, initCtrl=None, **kw):
    """R ``glmer.nb(formula, data, ..., interval = log(th) + c(-3, 3), tol = 5e-5,
    verbose = FALSE, nb.control = NULL, initCtrl = list(limit = 20, eps = 2*tol,
    trace = verbose, theta = NULL))``. ``kw`` are glmer()'s arguments (control,
    nAGQ, weights, offset, ...); ``family`` is ignored, as in R."""
    from .glmer import glmer, negative_binomial
    from .rformat import format_num
    kw.pop("family", None)
    ic = {"limit": 20, "eps": 2 * tol, "trace": verbose, "theta": None}
    ic.update(initCtrl or {})               # DESIGN (Y4): missing keys take the defaults
    th = ic["theta"]
    if th is None:
        g0 = glmer(formula, data, family="poisson", verbose=int(verbose >= 2), **kw)
        th = est_theta(g0, limit=ic["limit"], eps=ic["eps"], trace=ic["trace"])
        if verbose:
            sys.stdout.write(f"th := est_theta(glmer(..)) = {format_num(float(th))[()]}")
        v1 = int(verbose >= 2)                 # mc$verbose <- (verbose >= 2)
        g1 = glmer(formula, data, family=negative_binomial(float(th)), verbose=v1, **kw)
    else:
        # R evaluates `mc` here, whose function is still glmer.nb (only the branch
        # above sets mc[[1]] <- lme4::glmer): a full glmer.nb() fit with initCtrl
        # removed, which estimates its own theta (its family= is replaced by
        # poisson). initCtrl$theta then only sets the default interval below.
        g1 = glmer_nb(formula, data, interval=interval, tol=tol, verbose=verbose,
                      nb_control=nb_control, **kw)
    if verbose:
        sys.stdout.write(f" --> dev.= -2*logLik(.) = {format_num(-2 * g1.logLik)[()]} \n")
    if interval is None:
        interval = (math.log(th) - 3, math.log(th) + 3)
    control = kw.get("control")
    return optTheta(g1, interval=interval, tol=tol, verbose=verbose,
                    control=control if control is not None else nb_control)
