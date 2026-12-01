"""Track N1: ``nlmer()`` (lme4 2.1-0 R/lmer.R ``nlmer``, ``mkdevfun``'s nlsResp branch;
R/utilities.R ``nlformula``, ``mkRespMod``'s nlmer branch, ``chck1``, ``mkMerMod``;
R/lmerControl.R ``nlmerControl``; R/AllClass.R ``nlsResp``) over the C core's
``nlsResp`` / ``nlmerLaplace`` (C API v11). Module name ``nlmm``, not ``nlmer`` (pitfall 22).

The model (DESIGN D39, D40): the formula's middle part is a call ``f(arg, ...)``.
``f`` is one of R's ten selfStart models (``lme4python.nlmodels``), evaluated as R
evaluates the call in ``nlenv`` (arguments matched to the formals, gradient columns
named by the actual parameter arguments), or a Python callable given in
``models={"f": callable}``: ``callable(params, data) -> (value, gradient)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from . import driver
from ._capi import merPredDPtr, nlmerLaplace, nlsRespPtr
from .driver import (LmerMod, Devcomp, OptConv, OptInfo, Rho, _TRACE, getConv, getMsg,
                     optwrap)
from .modular import CSC, LFormula, MerPredD, _csc_copy, _csc_matmul, mkMkPar, mkMkTheta, \
    mkReTrms, parse_formula, upReCovs
from .nlmodels import SELF_START
from .rformula import (Call, Num, Sym, _Eval, _symbols, _take, data_column, deparse,
                       fixed_part, parse)


# ---- nlmerControl (lmerControl.R) -------------------------------------------------------

@dataclass
class NlmerControl:
    """R ``nlmerControl(optimizer = "Nelder_Mead", tolPwrss = 1e-10, optCtrl = list())``;
    ``optimizer`` holds R's two entries (one name is replicated)."""
    optimizer: tuple = ("Nelder_Mead", "Nelder_Mead")
    tolPwrss: float = 1e-10
    optCtrl: dict = field(default_factory=dict)


def nlmerControl(optimizer="Nelder_Mead", tolPwrss: float = 1e-10,
                 optCtrl: Mapping | None = None) -> NlmerControl:
    if optCtrl is None:
        optCtrl = {}
    if not isinstance(optCtrl, Mapping):
        raise ValueError("is.list(optCtrl) is not TRUE")
    if isinstance(optimizer, str) or optimizer is None:
        optimizer = (optimizer, optimizer)              # replicate(2, optimizer)
    elif len(optimizer) == 1:
        optimizer = (optimizer[0], optimizer[0])
    return NlmerControl(tuple(optimizer), tolPwrss, dict(optCtrl))


# ---- the model call (R: eval(nlmod, nlenv)) ----------------------------------------------

def _stop(cond: str, plural: bool = False) -> ValueError:
    """R's stopifnot() message for a failed condition."""
    return ValueError(f"{cond} {'are not all TRUE' if plural else 'is not TRUE'}")


def _all_vars(e) -> list[str]:
    """R ``all.vars``: symbols (not call heads), unique, in order of appearance."""
    return list(dict.fromkeys(_symbols(e)))


class _ModelCall:
    """``nlmod`` = the call ``f(args)``. ``eval(env)`` -> (value, gradient or None,
    gradient column names), as R's ``eval(nlmod, nlenv)`` with its attribute."""

    def __init__(self, nlmod, models: Mapping[str, Callable] | None, pnames: list[str]):
        self.nlmod, self.pnames = nlmod, pnames
        fn = nlmod.fn
        if models and fn in models:
            self.kind, self.fun = "callable", models[fn]
        elif fn in SELF_START:
            self.kind, ss = "selfStart", SELF_START[fn]
            self.ss = ss
            # match.call(): exact names, then positions (shortcut: R's partial matching
            # of argument names is not ported)
            pos = [a for n, a in nlmod.args if n is None]
            named = {n: a for n, a in nlmod.args if n is not None}
            for n in named:
                if n not in ss.formals:
                    raise ValueError(f"unused argument ({n} = {deparse(named[n])})")
            free = [f for f in ss.formals if f not in named]
            if len(pos) > len(free):
                raise ValueError(f"unused argument ({deparse(pos[len(free)])})")
            self.actual = {**dict(zip(free, pos)), **named}
            missing = [f for f in ss.formals if f not in self.actual]
            if missing:
                raise ValueError(f'argument "{missing[0]}" is missing, with no default')
        else:
            raise NotImplementedError(
                f"nonlinear model function '{fn}' not available: use one of R's selfStart "
                f"models ({', '.join(sorted(SELF_START))}) or pass models={{'{fn}': f}} "
                "with f(params, data) -> (value, gradient) (DESIGN D40)")

    def eval(self, env: Mapping[str, Any], data: Mapping[str, Any]):
        if self.kind == "callable":
            value, grad = self.fun({p: env[p] for p in self.pnames}, dict(data))
            return value, grad, (list(self.pnames) if grad is not None else None)
        ev = _Eval(env)
        args = [ev(self.actual[f]) for f in self.ss.formals]
        value, grad = self.ss.fn(*args)
        acts = [self.actual[p] for p in self.ss.pnames]
        if not all(isinstance(a, Sym) for a in acts):       # R: no "gradient" attribute
            return value, None, None
        return value, grad, [a.name for a in acts]


# ---- nlformula / mkRespMod (utilities.R) ----------------------------------------------

@dataclass
class NlsResp:
    """R ``nlsResp`` fields (``nls_Create`` arguments) and ``pnames``; the core maps and
    writes the arrays. ``ptr`` is created at the first devfun call (R's lazy ptr())."""
    y: np.ndarray
    weights: np.ndarray
    offset: np.ndarray
    mu: np.ndarray
    sqrtXwt: np.ndarray
    sqrtrwt: np.ndarray
    wtres: np.ndarray
    gam: np.ndarray
    pnames: list[str]
    model: Callable = None             # lp -> (value, gradient): R's nlmod in nlenv
    _ptr: nlsRespPtr = None

    def ptr(self) -> nlsRespPtr:
        if self._ptr is None:
            self._ptr = nlsRespPtr(self, self.model, len(self.pnames))
        return self._ptr

    @property
    def resp(self):                    # accessors read m.resp.resp.y (as lmerRespPtr)
        return self


@dataclass
class NlFormula:
    respMod: NlsResp
    frame: dict
    X: np.ndarray
    X_colnames: list[str]
    reTrms: Any
    pnames: list[str]
    fx: Any                            # the frame's rows (rformula.FixedPart)


def _is_scalar_number(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _nlpars(start):
    """``start <- eval(mc$start); if (is.numeric(start)) start <- list(nlpars = start);
    nlpars <- start$nlpars``. A dict of numbers is R's named numeric vector, a dict
    with ``"nlpars"`` R's list; a sequence of numbers an unnamed vector."""
    if start is None:
        return None
    if isinstance(start, Mapping):
        if len(start) and all(_is_scalar_number(v) for v in start.values()):
            return dict(start)
        nl = start.get("nlpars")
        if isinstance(nl, Mapping):
            return dict(nl) if all(_is_scalar_number(v) for v in nl.values()) else None
        return list(nl) if _is_numeric_seq(nl) else None
    return list(start) if _is_numeric_seq(start) else None


def _is_numeric_seq(v) -> bool:
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "iuf"
    return isinstance(v, (list, tuple)) and all(_is_scalar_number(x) for x in v)


def _chck1(expr) -> None:
    """R ``chck1``: a literal 1 anywhere in the random-effects part is an error."""
    if isinstance(expr, Num):
        if expr.value == 1:
            raise ValueError("1 is not meaningful in a nonlinear model formula")
        return
    if isinstance(expr, Call):
        for _, a in expr.args:
            _chck1(a)


def _plus_operands(e) -> list:
    """Top-level ``+`` operands of the random-effects part (``(...)`` around a sum
    is looked through, as findbars does); bars keep their parentheses."""
    if isinstance(e, Call) and e.fn == "(" and not (isinstance(e.arg(0), Call)
                                                    and e.arg(0).fn in ("|", "||")):
        return _plus_operands(e.arg(0))
    if isinstance(e, Call) and e.fn == "+" and len(e.args) == 2:
        return _plus_operands(e.arg(0)) + _plus_operands(e.arg(1))
    if isinstance(e, Call) and e.fn in ("|", "||"):
        return [Call("(", ((None, e),))]
    return [e]


def nlformula(formula: str, data: Mapping[str, Any], start, subset=None, weights=None,
              na_action: str = "na.omit", offset=None,
              models: Mapping[str, Callable] | None = None) -> NlFormula:
    """R ``nlformula(mc)``: the model frame, ``nlenv``, the response module (the model
    evaluated at the start values), X (fixed effects of the stacked frame) and reTrms."""
    nlpars = _nlpars(start)
    if nlpars is None:
        raise _stop("is.numeric(nlpars <- start$nlpars)")
    if not isinstance(nlpars, dict):
        raise _stop("length(pnames <- names(nlpars)) == length(nlpars)")
    pnames = list(nlpars)
    form = parse(formula)
    if not (isinstance(form, Call) and form.fn == "~" and len(form.args) == 2):
        raise _stop("length(form <- as.formula(mc$formula)) == 3L")
    nlform = form.arg(0)
    if not (isinstance(nlform, Call) and nlform.fn == "~"):
        raise _stop('is(nlform <- eval(form[[2]]), "formula")')
    nlmod = nlform.arg(len(nlform.args) - 1)
    if not isinstance(nlmod, Call):
        raise NotImplementedError("the nonlinear model must be a call f(...) (R: as.call)")
    if not all(p in _all_vars(nlmod) for p in pnames):
        raise _stop("pnames %in% all.vars(nlmod <- as.call(nlform[[lnl <- length(nlform)]]))",
                    plural=True)
    if len(nlform.args) != 2:
        raise NotImplementedError("one-sided nonlinear model formula not implemented")
    # nlform[[lnl]] <- <the formula's variables but the parameters, joined by +>;
    # model.frame(nlform, data, subset, weights, na.action, offset, drop.unused.levels)
    resp = deparse(nlform.arg(0))
    fvars = [v for v in _all_vars(form) if v not in pnames]
    rhs = [v for v in fvars if v != resp]
    # shortcut: rformula.fixed_part also builds model.matrix(nlform) (discarded); R only
    # builds the frame (a one-level factor would fail here, not in R)
    fx = fixed_part(f"{resp} ~ {' + '.join(rhs) if rhs else '1'}", data, subset=subset,
                    weights=weights, offset=offset, na_action=na_action)
    n = fx.n
    frame = {v: _take(data_column(data, v), fx.rows) for v in fvars}
    nlenv = {**frame, **{p: np.full(n, float(nlpars[p])) for p in pnames}}

    mcall = _ModelCall(nlmod, models, pnames)
    respMod = mkRespMod_nl(fx, n, nlenv, frame, mcall)

    meform = form.arg(1)
    _chck1(meform)
    ops = _plus_operands(meform)
    # formula <- ~0 + (pnames) + (meform); X <- model.matrix(nobars(.), frE) where frE
    # stacks s copies of the frame with each parameter as a 0/1 indicator
    s = len(pnames)
    stack = np.tile(np.arange(n), s)
    frE = {v: _take(col, stack) for v, col in frame.items()}
    for p in pnames:
        frE[p] = np.repeat(np.array([float(p == q) for q in pnames]), n)
    ftext = f"{resp} ~ 0 + ({' + '.join(pnames)}) + " + " + ".join(deparse(o) for o in ops)
    fxE = fixed_part(ftext, frE)
    X = np.asfortranarray(fxE.X)
    # random terms: findbars of the same formula, each (x | f) -> (0 + (x) | f)
    bars = parse_formula(ftext).bars
    for b in bars:
        b.intercept = False
    names = list(dict.fromkeys(v for b in bars for t in b.vars + b.group for v in _symbols(parse(t))))
    reTrms = mkReTrms(bars, {k: frE[k] for k in names}, n * s)
    return NlFormula(respMod, frame, X, fxE.X_colnames, reTrms, pnames, fx)


def mkRespMod_nl(fx, n: int, nlenv: dict, frame: dict, mcall: _ModelCall) -> NlsResp:
    """R ``mkRespMod(fr, nlenv = nlenv, nlmod = nlmod)`` (utilities.R:160) + ``nlsResp``'s
    initialize (AllClass.R)."""
    y = fx.y
    if not np.all(np.isfinite(y)):
        raise ValueError("NA/NaN/Inf in 'y'")
    val, gr, gnames = mcall.eval(nlenv, frame)
    val = np.asarray(val)
    if not (val.dtype.kind in "iuf"):
        raise _stop("is.numeric(val <- eval(nlmod, nlenv))")
    if val.size != n:
        raise _stop("length(val) == n")
    if gr is None:
        raise _stop('is.matrix(gr <- attr(val, "gradient"))')
    gr = np.asarray(gr, dtype=np.float64)
    if gr.ndim != 2 or gr.shape[0] != n:
        raise _stop("nrow(gr) == n")
    N = gr.size
    pnames = list(gnames)
    offset = fx.offset
    if offset is not None:
        offset = np.asarray(offset, dtype=np.float64)
        if offset.size == 1:
            offset = np.full(N, offset.item())
        elif offset.size != N:
            raise _stop("length(offset) == N")
        offset = np.array(offset, dtype=np.float64)
    else:
        offset = np.zeros(N)
    weights = fx.weights
    if weights is not None:
        weights = np.array(weights, dtype=np.float64)
        if weights.size != n:
            raise _stop("length(weights) == n")
        if not np.all(weights >= 0):
            raise _stop("all(weights >= 0)")
    else:
        weights = np.ones(n)
    gam = np.concatenate([np.asarray(nlenv[p], dtype=np.float64) for p in pnames])
    if gam.size != offset.size:
        raise _stop("length(ll$gam) == length(offset)")
    y = np.array(y, dtype=np.float64)
    mu = np.array(val, dtype=np.float64)
    sqrtrwt = np.sqrt(weights)
    resp = NlsResp(y=y, weights=weights, offset=offset, mu=mu,
                   sqrtXwt=np.array(gr.ravel(order="F")), sqrtrwt=sqrtrwt,
                   wtres=sqrtrwt * (y - mu), gam=gam, pnames=pnames)

    def model(lp: np.ndarray):
        # R (nlsResp::updateMu): block p of lp into nlenv[[pnames[p]]], eval(nlmod, nlenv)
        for k, p in enumerate(pnames):
            nlenv[p] = lp[k * n:(k + 1) * n]
        value, grad, _ = mcall.eval(nlenv, frame)
        if grad is None:
            raise ValueError("Not a matrix.")         # Rcpp: NumericMatrix of NULL
        return value, grad
    resp.model = model
    return resp


# ---- merPredD$new for n != N (AllClass.R) ------------------------------------------------

def _Ut_stacked(Zt: CSC, n: int) -> CSC:
    """``Zt %*% sparseMatrix(i = seq_len(N), j = gl(n, 1, N), x = 1)``: column j sums
    Zt's columns j, j + n, ... (in that order); the symbolic pattern is kept."""
    q, N = Zt.shape
    xs, is_, ps = [], [], [0]
    for j in range(n):
        acc: dict[int, float] = {}
        for c in range(j, N, n):
            for k in range(Zt.p[c], Zt.p[c + 1]):
                r = int(Zt.i[k])
                acc[r] = acc[r] + Zt.x[k] * 1.0 if r in acc else 0.0 + Zt.x[k] * 1.0
        rows = sorted(acc)
        is_ += rows
        xs += [acc[r] for r in rows]
        ps.append(len(is_))
    return CSC(np.array(xs, np.float64), np.array(is_, np.int32), np.array(ps, np.int32), (q, n))


def _merPredD_nl(X: np.ndarray, rt, n: int, Xwts: np.ndarray, beta0: np.ndarray) -> MerPredD:
    """R ``merPredD$new(Zt, theta, Lambdat, Lind, X, n, Xwts, beta0)`` (AllClass.R) with
    N = nrow(X) = n * s. ``Xwts`` is the response's ``sqrtXwt`` itself (R passes the same
    vector: as.numeric() does not copy)."""
    N, p = X.shape
    q = rt.Zt.shape[0]
    Lambdat = _csc_copy(rt.Lambdat)
    Ut = _Ut_stacked(rt.Zt, n) if n != N else _csc_copy(rt.Zt)
    return MerPredD(
        X=np.array(X, np.float64, order="F"), Lambdat=Lambdat, LamtUt=_csc_matmul(Lambdat, Ut),
        Lind=np.array(rt.Lind, np.int32), RZX=np.zeros((q, p), order="F"), Ut=Ut,
        Utr=np.zeros(q), V=np.zeros((n, p), order="F"), VtV=np.zeros((p, p), order="F"),
        Vtr=np.zeros(p), Xwts=Xwts, Zt=_csc_copy(rt.Zt), beta0=beta0, delb=np.zeros(p),
        delu=np.zeros(q), theta=np.array(rt.theta, np.float64), u0=np.zeros(q))


def _qr_coef(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``qr.coef(qr(X), y)``: LINPACK dqrdc2 (tol 1e-7) then dqrcf (= dqrsl job 100 per
    column: its qty and b are those of job 1110); pivoted back; NA (nan) if aliased."""
    from .linpack import dqrdc2
    from .lmfit import _dqrsl_1110
    qr, k, qraux, pivot = dqrdc2(X, 1e-7)
    n, p = qr.shape
    coef = np.full(p, np.nan)
    if k > 0:
        xf = qr.reshape(-1, order="F")
        b = _dqrsl_1110(xf, n, k, qraux, np.asarray(y, np.float64))[1]
        coef[pivot[:k] - 1] = b
    return coef


def _rankMatrix(X: np.ndarray) -> int:
    """Matrix ``rankMatrix(X)`` (method "tolNorm2"): singular values >= max(dim) * eps *
    the largest. shortcut: numpy's SVD (R: LAPACK dgesdd via svd()); a borderline
    singular value may decide differently."""
    if X.size == 0:
        return 0
    sv = np.linalg.svd(X, compute_uv=False)
    return int(np.sum(sv >= max(X.shape) * np.finfo(float).eps * sv[0]))


# ---- mkdevfun's nlsResp branch (lmer.R:358) ------------------------------------------------

_PHASE_STAGE = {0: 1, 1: 2}


def mkdevfun_nl(rho: Rho, nAGQ: int, maxit: int = 300) -> Callable:
    """R ``mkdevfun(rho, nAGQ)`` for an nlsResp: nAGQ 0 (theta; u and beta by PRSS) or
    1 (theta and beta; u by PRSS). ``rho.u0`` / ``rho.beta0`` (stage 1) are the
    predictor's own buffers, as R's ``rho$u0 <- rho$pp$u0`` (the core updates them in
    place, so every call starts from the previous call's u0 and beta0)."""
    if nAGQ > 1:
        raise NotImplementedError("nAGQ > 1  not yet implemented for nlmer models")
    rho.tolPwrss = rho.control.tolPwrss
    rho.maxit = maxit
    ppPtr, resp = rho.ppPtr, rho.resp
    if nAGQ == 0:
        def devfun(par) -> float:
            par = np.asarray(par, dtype=np.float64)
            d = nlmerLaplace(ppPtr, resp.ptr(), par, rho.u0, rho.beta0, rho.verbose, False,
                             rho.tolPwrss, rho.maxit)
            _record(par, d, 0)
            return d
    else:
        def devfun(pars) -> float:
            pars = np.asarray(pars, dtype=np.float64)
            npar = len(rho.dpars)
            d = nlmerLaplace(ppPtr, resp.ptr(), pars[:npar], rho.u0, pars[npar:], rho.verbose,
                             True, rho.tolPwrss, rho.maxit)
            _record(pars, d, 1)
            return d
    devfun.rho = rho
    return devfun


def _record(par: np.ndarray, d: float, stage: int) -> None:
    """driver.TRACE (D10 C5): (phase, par, deviance, stage)."""
    tr = _TRACE.get()
    if tr is not None:
        tr.append((driver._PHASE.get(), np.array(par, dtype=np.float64), d, stage))


# ---- nlmer (lmer.R:217) ------------------------------------------------------------------

def nlmer(formula: str, data: Mapping[str, Any], control: NlmerControl | None = None,
          start=None, verbose: int = 0, nAGQ: int = 1, subset=None, weights=None,
          na_action: str = "na.omit", offset=None, contrasts=None,
          devFunOnly: bool = False, models: Mapping[str, Callable] | None = None):
    """R ``nlmer(formula, data, control, start, verbose, nAGQ, subset, weights, na.action,
    offset, contrasts, devFunOnly)`` (R's argument order). ``formula``: R's three-part
    formula as a string, ``"y ~ SSlogis(x, Asym, xmid, scal) ~ Asym | g"``; ``start``: a
    dict of numbers (R's named vector) or ``{"nlpars": {...}}``; ``models``: Python
    callables for model functions that are not R selfStart models (DESIGN D40).
    ``contrasts`` is accepted and unused, as in R (nlformula does not pass it)."""
    control_arg = control             # R's call$control: NULL unless given (pitfall 121)
    control = control if control is not None else nlmerControl()
    verbose = int(verbose)
    vals = nlformula(formula, data, start, subset=subset, weights=weights,
                     na_action=na_action, offset=offset, models=models)
    X = vals.X
    p = X.shape[1]
    rankX = _rankMatrix(X)
    if rankX < p:
        raise ValueError(f"rank of X = {rankX} < ncol(X) = {p}")
    respMod, rt = vals.respMod, vals.reTrms
    n = respMod.mu.size
    gstart = np.concatenate([np.full(n, float(_nlpars(start)[q])) for q in vals.pnames])
    pp = _merPredD_nl(X, rt, n, respMod.sqrtXwt, _qr_coef(X, gstart))
    ppPtr = merPredDPtr(pp)
    ppPtr.initializePtr()
    rho = Rho(pp, respMod, ppPtr, None, mkMkPar(rt.reCovs), mkMkTheta(rt.reCovs))
    rho.verbose, rho.control = verbose, control
    rho.u0 = pp.u0                    # aliased, as R's rho$u0 <- rho$pp$u0
    rho.beta0 = pp.beta0
    devfun = mkdevfun_nl(rho, 0)
    if devFunOnly and not nAGQ:
        return devfun
    driver._set_phase("init")
    devfun(rho.mkPar(pp.theta))       # initial evaluation (R: "to get u0 and beta0")
    rho.u0, rho.beta0 = pp.u0, pp.beta0
    rho.nAGQ = nAGQ
    optCtrl = dict(control.optCtrl)
    lower, upper = np.asarray(rt.lower, float), np.asarray(rt.upper, float)
    lwr, upr = optCtrl.pop("lower", None), optCtrl.pop("upper", None)
    if lwr is not None:
        lower = np.asarray(lwr, float)[:lower.size]
    if upr is not None:
        upper = np.asarray(upr, float)[:upper.size]
    rho.lower, rho.upper = lower, upper
    opt = optwrap(control.optimizer[0], devfun, rho.mkPar(pp.theta), lower=lower,
                  upper=upper, control=optCtrl, adj=False)
    if nAGQ > 0:
        pb = pp.beta0.size
        lower = (np.asarray(lwr, float) if lwr is not None
                 else np.concatenate([lower, np.full(pb, -np.inf)]))
        upper = (np.asarray(upr, float) if upr is not None
                 else np.concatenate([upper, np.full(pb, np.inf)]))
        rho.dpars = np.arange(lower.size - pb)
        rho.u0 = pp.u0
        rho.beta0 = np.minimum(upper[lower.size - pb:],
                               np.maximum(pp.beta0, lower[lower.size - pb:]))
        if nAGQ > 1:
            if len(rt.flist) != 1 or len(rt.cnms[0][1]) != 1:
                raise ValueError("nAGQ > 1 is only available for models with a single, "
                                 "scalar random-effects term")
            rho.fac = list(rt.flist.values())[0]
        devfun = mkdevfun_nl(rho, nAGQ)
        if devFunOnly:
            return devfun
        rho.lower, rho.upper = lower, upper
        opt = optwrap(control.optimizer[1], devfun,
                      np.concatenate([rho.mkPar(pp.theta), rho.beta0]), lower=lower,
                      upper=upper, control=optCtrl, adj=True, verbose=verbose)
    m = mkMerMod_nl(rho, opt, vals)
    m.call = {"formula": formula, "data": data, "start": start, "nAGQ": nAGQ}
    m.call.update({k: v for k, v in (("control", control_arg),
                                     ("subset", subset), ("weights", weights),
                                     ("offset", offset), ("contrasts", contrasts),
                                     ("models", models)) if v is not None})
    if verbose:
        m.call["verbose"] = verbose
    if na_action != "na.omit":
        m.call["na_action"] = na_action
    return m


def mkMerMod_nl(rho: Rho, opt: dict, vals: NlFormula) -> LmerMod:
    """R ``mkMerMod(rho, opt, reTrms, fr, mc)`` for an nlsResp (utilities.R:479):
    ``fac = 0`` (u0, beta0), beta = opt$par[-npar] when nAGQ > 0, no checkConv."""
    pp, resp, rt = rho.ppPtr, rho.resp, vals.reTrms
    n, p = rho.pp.V.shape
    nan = math.nan
    # compDev: rho$compDev is NULL for nlmer, and c(..., compDev = NULL) drops it
    dims = {"N": rho.pp.X.shape[0], "n": n, "p": p, "nmp": n - p, "q": rho.pp.Zt.shape[0],
            "nth": len(rho.pp.theta), "nAGQ": int(rho.nAGQ), "useSc": 1,
            "reTrms": len(rt.cnms), "spFe": 0, "REML": 0, "GLMM": 0, "NLMM": 1,
            "npar": len(rt.lower), "dispProfile": nan, "maxPhiIter": nan, "qEff": nan}
    sqrLenU = pp.sqrL(0.0)
    wrss = resp.ptr().wrss()
    pwrss = wrss + sqrLenU
    beta = pp.beta(0.0)
    pars = np.asarray(opt["par"], float)
    expected = dims["npar"] + (dims["p"] if dims["nAGQ"] > 0 else 0)
    if not np.any(np.isnan(pars)) and pars.size != expected:
        raise RuntimeError(f"unexpected parameter vector length: length(pars)={pars.size}, "
                           f"npar={dims['npar']}, nAGQ={dims['nAGQ']}; (expected "
                           "length(pars)==npar iff nAGQ==0)")
    if dims["nAGQ"] > 0:
        beta = pars[dims["npar"]:]
    sigmaML = pwrss / n
    cmp = {"ldL2": pp.ldL2(), "ldRX2": pp.ldRX2(), "wrss": wrss, "ussq": sqrLenU,
           "pwrss": pwrss, "drsum": nan, "REML": nan, "dev": opt["fval"],
           "sigmaML": math.sqrt(sigmaML), "sigmaREML": nan, "tolPwrss": rho.tolPwrss}
    optinfo = OptInfo(optimizer=opt["optimizer"], control=opt["control"],
                      derivs=opt["derivs"], conv=OptConv(opt=getConv(opt), lme4=None),
                      feval=opt.get("feval"), message=getMsg(opt), warnings=opt["warnings"],
                      val=opt["par"])
    lf = LFormula(vals.X, vals.X_colnames, resp.y, rt, False, None, vals.fx.weights,
                  vals.fx.rows, vals.fx.row_names, vals.fx.na_action)
    u = pp.u(0.0)
    m = LmerMod(fixef=dict(zip(vals.X_colnames, np.asarray(beta, float).tolist())),
                theta=rho.pp.theta.copy(), sigma=cmp["sigmaML"], logLik=nan,
                devcomp=Devcomp(cmp, dims), optinfo=optinfo, REML=False,
                cnms=rt.cnms, flist=rt.flist, b=pp.b(0.0), y=resp.y.copy(),
                mu=resp.mu.copy(), pp=pp, resp=resp, lf=lf,
                reCovs=upReCovs(rt.reCovs, rho.pp.theta), beta=np.array(beta, float),
                na_action=vals.fx.na_action, row_names=vals.fx.row_names)
    m.u = u                           # R m@u = pp$u(0)
    m._u_slot = u.copy()              # getME(m, "u"/"b") read R's object@u (Track N2)
    m.frame = dict(vals.frame)
    m.logLik = -driver.devCrit(m) / 2   # logLik.merMod: -devCrit(m, REML = FALSE)/2
    return m


# ---- R 2.1-0's errors after an nlmer fit (D39 3, Track N2) ----------------------------

_MM_MISMATCH = "model frame and formula mismatch in model.matrix()"
_SOLVE_B = ("error in evaluating the argument 'b' in selecting a method for function 'solve': "
            "error in evaluating the argument 'b' in selecting a method for function 'solve': "
            "non-conformable arguments")
NLMM_ERRORS = {   # what -> R's conditionMessage (tools/gen_fixture_nlmer_post.R, errors/)
    "simulate": _MM_MISMATCH, "bootMer": _MM_MISMATCH, "profile": "object 'dpars' not found",
    "refit": "'refit.merMod' does not yet support nonlinear mixed models; try "
             "'update.merMod' instead",
    "hatvalues": _SOLVE_B, "cooks.distance": _SOLVE_B,
}


def is_nlmm(m) -> bool:
    dc = getattr(m, "devcomp", None)
    return bool(dc is not None and dc.dims.get("NLMM"))


def check_nlmm(m, what: str) -> None:
    """Raise R's error for ``what`` on an nlmer fit (NotImplementedError: lme4 2.1-0
    cannot do it; the message is R's, an artefact of its evaluation where R has none)."""
    if is_nlmm(m):
        raise NotImplementedError(NLMM_ERRORS[what])
