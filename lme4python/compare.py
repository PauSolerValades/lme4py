"""Model comparison (Track M, WP-CMP), ported from R: lme4 2.0-6 and stats 4.5.3.

Sources (lme4 2.0-6 tarball):
  R/lmer.R     anovaLmer / anova.merMod (510-640), drop1.merMod (800-880),
               refit.merMod (1348-1565), refitML.merMod (1567-1611)
  R/methods.R  update.merMod (265-300)
  stats        print.anova, printCoefmat, format.pval, symnum (R 4.5.3)
Findings and DESIGN choices (M*): docs/tracks/TRACK_M_NOTES.md.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from . import rformat
from .driver import LmerMod, log
from .pchisq import pchisq


# ---- R's anova data frame and its print method -----------------------------------

@dataclass
class AnovaTable:
    """R ``anova`` data frame (class ``c("anova", "data.frame")``): ``columns``
    = R's column names -> float arrays (R ``NA`` -> ``nan``), ``row_names``,
    ``heading`` (R's attribute, one string per line). ``str(a)`` is R's printed
    text (print.anova); ``pandas.DataFrame(a.columns, index=a.row_names)``
    rebuilds R's frame."""
    columns: dict[str, np.ndarray]
    row_names: list[str]
    heading: list[str]

    def __str__(self) -> str:
        return print_anova(self)


def _format_na(x, digits: int) -> list[str]:
    """``format(x, digits)`` of a double vector whose ``nan`` are R ``NA``
    (formatReal: NA width R_print.na.width = 2)."""
    a = np.asarray(x, dtype=np.float64)
    na = np.isnan(a)
    w, d, e = rformat.formatReal(a[~na], digits)
    if na.any():
        w = max(w, 2)
    return ["NA".rjust(w) if n else rformat.encodeReal(v, w, d, e) for v, n in zip(a, na)]


def format_pval(pv, digits: int, eps: float = 2.220446049250313e-16) -> list[str]:
    """base ``format.pval(pv, digits, eps)`` for NA-free ``pv``."""
    pv = np.asarray(pv, dtype=np.float64)
    is0 = pv < eps
    r = [""] * len(pv)
    rr: list[str] = []
    if (~is0).any():
        idx = np.flatnonzero(~is0)
        p = pv[idx]
        expo = np.floor(np.log10(np.where(p > 0, p, 1e-50)))
        fixp = (expo >= -3) | ((expo == -4) & (digits > 1))
        rr = [""] * len(p)
        for sel in (fixp, ~fixp):                 # two separate format() calls
            if sel.any():
                for k, s in zip(np.flatnonzero(sel), rformat.format_num(p[sel], digits)):
                    rr[k] = s
        for k, s in zip(idx, rr):
            r[k] = s
    if is0.any():
        digits = max(1, digits - 2)
        if (~is0).any():
            nc = max(len(s) for s in rr)
            if digits > 1 and digits + 6 > nc:
                digits = max(1, nc - 7)
            sep = "" if digits == 1 and nc <= 6 else " "
        else:
            sep = "" if digits == 1 else " "
        s = "<" + sep + rformat.format_num([eps], digits)[0]
        for k in np.flatnonzero(is0):
            r[k] = s
    return r


# symnum(cutpoints = c(0, .001, .01, .05, .1, 1)) legend; sQuote() gives curly
# quotes in R's UTF-8 locale (the fixtures' locale; DESIGN M3)
_SIGNIF_LEGEND = "0 \u2018***\u2019 0.001 \u2018**\u2019 0.01 \u2018*\u2019 0.05 \u2018.\u2019 0.1 \u2018 \u2019 1"


def _stars(p: float) -> str:
    if math.isnan(p):
        return ""
    for cut, s in ((0.001, "***"), (0.01, "**"), (0.05, "*"), (0.1, "."), (1.0, " ")):
        if p <= cut:
            return s
    return ""


def print_anova(a: AnovaTable, digits: int = 5, signif_stars: bool = True) -> str:
    """stats ``print.anova`` -> ``printCoefmat(x, digits, signif.stars,
    has.Pvalue, P.values = has.Pvalue, cs.ind = NULL, zap.ind, tst.ind,
    na.print = "")`` as a string (R defaults: digits = 5)."""
    out = "".join(h + "\n" for h in a.heading)
    cn = list(a.columns)
    nc = len(cn)
    has_p = cn[-1].startswith(("P(", "Pr("))
    tst = [j for j, c in enumerate(cn) if c[1:7] == " value"]
    tst += [j for j, c in enumerate(cn) if c in ("F", "Cp", "Chisq")]
    zap = [j for j in range(nc - 1 if has_p else nc) if j not in tst and not cn[j].endswith("Df")]
    xm = np.column_stack([np.asarray(v, dtype=np.float64) for v in a.columns.values()])
    nr = xm.shape[0]
    Cf = [["" for _ in range(nc)] for _ in range(nr)]
    ina = np.isnan(xm)
    ok = ~ina
    for j in zap:
        xm[:, j] = rformat.zapsmall(xm[:, j], digits)
    dig_tst = max(1, min(5, digits - 1))
    for j in tst:
        for i, s in enumerate(_format_na(rformat.rround(xm[:, j], dig_tst), digits)):
            Cf[i][j] = s
    for j in range(nc):
        if j not in tst and not (has_p and j == nc - 1):
            for i, s in enumerate(_format_na(xm[:, j], digits)):
                Cf[i][j] = s
    ok[:, tst] = False
    okP = ok[:, :-1] if has_p else ok
    cells = [(i, j) for j in range(okP.shape[1]) for i in range(nr) if okP[i, j]]   # column-major
    bad = [(i, j) for i, j in cells if (xm[i, j] == 0) != (float(Cf[i][j]) == 0)]
    if bad:
        for (i, j), s in zip(bad, _format_na([xm[i, j] for i, j in bad], max(1, digits - 1))):
            Cf[i][j] = s
    for i in range(nr):
        for j in range(nc):
            if ina[i, j]:
                Cf[i][j] = ""                     # na.print = ""
    colnames = list(cn)
    stars = False
    if has_p:
        okp = ok[:, nc - 1]
        if okp.any():
            pv = xm[:, nc - 1]
            for i, s in zip(np.flatnonzero(okp), format_pval(pv[okp], dig_tst)):
                Cf[i][nc - 1] = s
            stars = signif_stars and bool((pv[okp] < 0.1).any())
            if stars:
                sig = rformat.format_str([_stars(p) for p in pv])
                for i in range(nr):
                    Cf[i].append(sig[i])
                colnames.append("")
    out += rformat.print_matrix(Cf, a.row_names, colnames, right=True)
    if stars:
        out += "---\nSignif. codes:  " + _SIGNIF_LEGEND + "\n"
    return out


# ---- anova(m1, m2, ...) -----------------------------------------------------------

def _formula_text(m: LmerMod) -> str:
    """deparse1(formula of m@call): lFormula's expandDoubleVerts form."""
    from .inference import _deparse, expand_double_verts
    return _deparse(expand_double_verts(m.call["formula"]))


def anova(*models: LmerMod, refit: bool = True, model_names: list[str] | None = None):
    """R ``anova(object, ..., refit = TRUE, model.names = NULL)`` (anovaLmer).
    Several models: the likelihood-ratio table (REML fits are first refitted
    with ML by ``refitML`` when ``refit``). Python cannot see the argument
    names R prints, so rows are R's fallback names ``MODEL1, MODEL2, ...``
    unless ``model_names`` is given (DESIGN M2). One model: the sequential F
    table."""
    from .inference import AIC, BIC, isREML, logLik, nobs
    if not models:
        raise TypeError("anova() needs at least one model")
    if len(models) == 1:
        return _anova_single(models[0])
    mods = list(models)
    if len({nobs(m) for m in mods}) > 1:
        raise ValueError("models were not all fitted to the same size of dataset")
    if model_names is None:
        names = [f"MODEL{i + 1}" for i in range(len(mods))]
    else:
        names = [str(s) for s in model_names]
        if (any(s[:4] == "new(" for s in names) or len(set(names)) < len(names)
                or max(len(s) for s in names) > 200):
            warnings.warn("failed to find model names, assigning generic names")
            names = [f"MODEL{i + 1}" for i in range(len(mods))]
    if len(names) != len(mods):
        raise ValueError("model names vector and model list have different lengths")
    reml = [isREML(m) for m in mods]
    if refit:
        if any(reml):
            log.info("refitting model(s) with ML (instead of REML)")
        mods = [refitML(m) if r else m for m, r in zip(mods, reml)]
    elif any(reml) and not all(reml):
        warnings.warn("some models fit with REML = TRUE, some not")
    llks = [logLik(m) for m in mods]
    npar = [float(ll.df) for ll in llks]
    ii = sorted(range(len(mods)), key=lambda k: npar[k])          # order(): stable
    mods, llks, npar, names = ([v[k] for k in ii] for v in (mods, llks, npar, names))
    data = [m.call.get("data") for m in mods]
    if not all(d is data[0] for d in data):
        raise ValueError("all models must be fit to the same data object")
    llk = np.array([float(ll) for ll in llks])
    chisq = np.r_[math.nan, [2 * max(0.0, d) for d in np.diff(llk)]]
    dfc = np.r_[math.nan, np.diff(npar)]
    pr = np.array([math.nan if (math.isnan(d) or d == 0) else pchisq(c, d, False)
                   for c, d in zip(chisq, dfc)])
    cols = {"npar": np.array(npar),
            "AIC": np.array([AIC(m) for m in mods]), "BIC": np.array([BIC(m) for m in mods]),
            "logLik": llk, "-2*log(L)": -2 * llk, "Chisq": chisq, "Df": dfc, "Pr(>Chisq)": pr}
    subset = [m.call.get("subset") for m in mods]
    same = lambda a, b: (a is b if a is None or b is None else  # noqa: E731  identical()
                         a == b if isinstance(a, str) or isinstance(b, str) else
                         np.array_equal(a, b))
    if not all(same(s, subset[0]) for s in subset):
        raise ValueError("all models must use the same subset")
    # header: R's "Data: <name>" line is omitted (DESIGN H6), so is the "Subset:" line of a
    # subset given as an array (no R expression, DESIGN Q3)
    heading = ["Models:"] + [f"{n}: {_formula_text(m)}" for n, m in zip(names, mods)]
    if isinstance(subset[0], str):                     # abbrDeparse(subset[[1]]) (Track T)
        from .inference import deparse_lines
        ln = deparse_lines(subset[0])
        heading.insert(0, "Subset: " + (ln[0] + " ..." if len(ln) > 1 else ln[0]))
    return AnovaTable(cols, names, heading)


# ---- refitML ------------------------------------------------------------------------

def _getLower(m: LmerMod) -> np.ndarray:
    return m.lf.reTrms.lower.copy()


def _getUpper(m: LmerMod) -> np.ndarray:
    up = m.lf.reTrms.upper
    return up.copy() if up is not None else np.full(len(m.lf.reTrms.lower), np.inf)


def _mkdevfun(pp, resp, reCovs):
    """lme4 ``mkdevfun(rho)`` for an lmerResp: ``devfun(par) = lmer_Deviance(pp$ptr(),
    resp$ptr(), mkTheta(par))``. R initialises the C objects lazily inside the
    first call; we do it here (same bits, DESIGN D10 C8). Returns (devfun, rho)."""
    from . import driver
    from ._capi import lmer_Deviance, lmerRespPtr, merPredDPtr
    from .modular import mkMkPar, mkMkTheta
    ppPtr, respPtr = merPredDPtr(pp), lmerRespPtr(resp)
    ppPtr.initializePtr()
    respPtr.initializePtr()
    rho = driver.Rho(pp, resp, ppPtr, respPtr, mkMkPar(reCovs), mkMkTheta(reCovs))

    def devfun(par) -> float:
        d = lmer_Deviance(ppPtr, respPtr, rho.mkTheta(np.array(par, dtype=np.float64)))
        if driver.TRACE is not None:
            driver.TRACE.append((driver._phase, pp.theta.copy(), d))
        return d

    devfun.rho = rho
    return devfun, rho


def refitML(m: LmerMod, optimizer: str = "bobyqa") -> LmerMod:
    """R ``refitML(x, optimizer = "bobyqa")`` (refitML.merMod): an ML fit is
    returned as is; a REML fit is refitted with ML from its theta, with minqa's
    bobyqa (lme4python.minqa) and derivatives, no convergence checks, as R."""
    from . import driver
    from .inference import isREML
    from .modular import merPredD, mkRespMod, upReCovs
    if not isREML(m):
        return m
    rr = m.resp.resp
    resp = mkRespMod(rr.y, REML=0, offset=rr.offset, weights=rr.weights)
    xpp = m.pp.pp
    n = xpp.X.shape[0]
    pp = merPredD(xpp.X, xpp.Zt, xpp.Lambdat, xpp.Lind, xpp.theta, n=n)
    reCovs = m.lf.reTrms.reCovs
    devfun, rho = _mkdevfun(pp, resp, reCovs)
    lower, upper = _getLower(m), _getUpper(m)
    calc = {"calc_derivs": True} if optimizer == "bobyqa" else {}
    opt = driver.optwrap(optimizer, devfun, rho.mkPar(pp.theta.copy()), lower=lower,
                         upper=upper, **calc)
    pP, rP = rho.ppPtr, rho.respPtr
    p = xpp.X.shape[1]
    dims = {"N": n, "n": n, "p": p, "nmp": n - p, "q": pp.Zt.shape[0], "nth": len(pp.theta),
            "useSc": 1, "reTrms": len(m.cnms), "spFe": 0, "REML": 0, "GLMM": 0, "NLMM": 0}
    wrss = rP.wrss()
    ussq = pP.sqrL(1.0)
    pwrss = wrss + ussq
    cmp = {"ldL2": pP.ldL2(), "ldRX2": pP.ldRX2(), "wrss": wrss, "ussq": ussq, "pwrss": pwrss,
           "drsum": math.nan, "dev": opt["fval"], "REML": math.nan,
           "sigmaML": math.sqrt(pwrss / n), "sigmaREML": math.sqrt(pwrss / (n - p))}
    optinfo = driver.OptInfo(optimizer=opt["optimizer"], control=opt["control"],
                             derivs=opt["derivs"],
                             conv=driver.OptConv(opt=driver.getConv(opt), lme4=None),
                             feval=opt.get("feval"), message=driver.getMsg(opt),
                             warnings=opt["warnings"], val=opt["par"])
    out = driver.LmerMod(
        fixef=dict(zip(m.fixef, pp.delb.tolist())), theta=pp.theta.copy(),
        sigma=cmp["sigmaML"], logLik=math.nan, devcomp=driver.Devcomp(cmp, dims),
        optinfo=optinfo, REML=False, cnms=m.cnms, flist=m.flist, b=pP.b(1.0),
        y=resp.y.copy(), mu=resp.mu.copy(), reCovs=upReCovs(reCovs, pp.theta),
        pp=pP, resp=rP, lf=m.lf, frame=m.frame, call={**m.call, "REML": False},
        na_action=m.na_action, row_names=m.row_names)   # R: frame = x@frame, its na.action
    out.logLik = -driver.devCrit(out) / 2
    return out


# ---- refit -----------------------------------------------------------------------------

def refit_newresp_rows(m, newresp: np.ndarray, na_attr, nrows: int) -> np.ndarray:
    """lme4 2.1-0 refit.merMod: drop the fit's na.action rows from a ``newresp`` (vector or
    matrix rows) without an na.action attribute only when it has one value per original
    row; then it must have nrow(object@frame) rows, else R's error."""
    na = m.na_action                            # attr(object@frame, "na.action")
    nna = len(na.omit) if na is not None else 0
    nr = newresp.shape[0] if newresp.ndim else 1                # NROW(newresp)
    if na is not None and na_attr is None and nr == nrows + nna:
        newresp = np.delete(newresp, na.omit - 1, axis=0)     # newresp[-na.act(, )]
        nr = newresp.shape[0]
    if nr != nrows:
        raise ValueError(
            f"'newresp' has {nr} rows: expected {nrows} (the number of observations used in "
            f"the fit), or {nrows + nna} (also including rows dropped because of missing "
            "values)" if nna > 0 else
            f"'newresp' has {nr} rows: expected {nrows} (the number of observations used in "
            "the fit)")
    return newresp


def refit(m: LmerMod, newresp=None, control=None, verbose: int = 0, **kw) -> LmerMod:
    """R ``refit(object, newresp, control, verbose)`` (refit.merMod) for an lmer
    fit: the same model (structure, optimizer, theta as the start) refitted to
    ``newresp`` (default: the old response). As R: no restart_edge/boundary
    steps; derivatives only if the fit has them; convergence checks with
    ``control`` (default ``lmerControl()``)."""
    from . import driver
    from .modular import merPredD, mkRespMod
    from .nlmm import check_nlmm
    check_nlmm(m, "refit")
    if kw:
        warnings.warn("additional arguments to refit.merMod ignored")
    if verbose:
        raise NotImplementedError("refit(verbose > 0)")
    from .prediction import SimFrame, sim_list
    na_attr = None                              # attr(newresp, "na.action")
    if isinstance(newresp, SimFrame):           # a data.frame is an R list (Track T)
        na_attr, newresp = newresp.na_action, dict(sim_list(newresp))   # (Z1: matrix columns)
    if isinstance(newresp, dict) or (isinstance(newresp, (list, tuple)) and newresp
                                     and np.ndim(newresp[0]) > 0):
        vals = list(newresp.values()) if isinstance(newresp, dict) else list(newresp)
        if len(vals) != 1:
            raise ValueError("refit not implemented for 'newresp' lists of length > 1: "
                             "consider 'lapply(object,refit)'")
        newresp = vals[0]                       # refit(fit, simulate(fit)): one column
    if getattr(m, "GLMM", False):               # Track Z1: refit.merMod's haveGLMM branch
        from .glmernb import refit_glmm
        return refit_glmm(m, control=control, newresp=newresp, na_attr=na_attr)
    if control is not None and not control.optCtrl:   # use the object's optimizer control
        control = driver.LmerControl(**{**control.__dict__, "optCtrl": {
            k: v for k, v in m.optinfo.control.items() if k not in ("xst", "xt")}})
    if control is None:
        control = driver.lmerControl()
    rr = m.resp.resp
    xpp = m.pp.pp
    n = xpp.X.shape[0]
    pp = merPredD(xpp.X, xpp.Zt, xpp.Lambdat, xpp.Lind, xpp.theta, n=n)   # object@pp$copy()
    pp.Xwts[:] = xpp.Xwts                       # the copy keeps the fit's Xwts (sqrt(weights))
    y = rr.y
    if newresp is not None:
        y = refit_newresp_rows(m, np.asarray(newresp, dtype=np.float64), na_attr, rr.y.size)
        y = y.ravel(order="F")
        if y.size != rr.y.size:
            raise ValueError("length(newresp <- as.numeric(as.vector(newresp))) == "
                             "length(rr$y) is not TRUE")
    resp = mkRespMod(y, REML=int(rr.REML[0]), offset=rr.offset, weights=rr.weights)
    devfun, rho = _mkdevfun(pp, resp, m.lf.reTrms.reCovs)
    rho.lower, rho.upper = _getLower(m), _getUpper(m)
    x0 = rho.mkPar(pp.theta.copy())
    opt = driver.optwrap(m.optinfo.optimizer, devfun, x0, lower=rho.lower, upper=rho.upper,
                         control=control.optCtrl, calc_derivs=m.optinfo.derivs is not None)
    cc = driver.checkConv(opt["derivs"], opt["par"], ctrl=control, lbound=rho.lower,
                          ubound=rho.upper)
    out = driver.mkMerMod(rho, opt, m.lf, lme4conv=cc)
    frame = dict(m.frame)
    lhs = m.call["formula"].partition("~")[0].strip()
    if newresp is not None and lhs in frame:
        # shortcut: a response expression (log(y)) keeps its raw column in m.frame (H7)
        frame[lhs] = y.copy()
    out.frame, out.call = frame, dict(m.call)
    return out


# ---- update -----------------------------------------------------------------------------

def _expand_dots(obj, value):
    """stats model.c ExpandDots: replace ``.`` in ``obj`` by ``value``, in
    parentheses where precedence needs it."""
    from .rformula import Call, Sym, _call
    if isinstance(obj, Sym):
        return value if obj.name == "." else obj
    if not isinstance(obj, Call):
        return obj
    op = value.fn if isinstance(value, Call) else None
    a = [x for _, x in obj.args]
    is_dot = lambda e: isinstance(e, Sym) and e.name == "."   # noqa: E731

    def wrap(e, ops):
        x = _expand_dots(e, value)
        return _call("(", x) if is_dot(e) and op in ops else x

    pm = ("+", "-")
    if obj.fn == "+":
        if len(a) not in (1, 2):
            raise ValueError("invalid formula in 'update'")
        new = [_expand_dots(e, value) for e in a]
    elif obj.fn == "-":
        if len(a) not in (1, 2):
            raise ValueError("invalid formula in 'update'")
        new = [wrap(e, pm) for e in a]
    elif obj.fn in ("*", "/"):
        if len(a) != 2:
            raise ValueError("invalid formula in 'update'")
        new = [wrap(a[0], pm), wrap(a[1], pm)]
    elif obj.fn == ":":
        if len(a) != 2:
            raise ValueError("invalid formula in 'update'")
        new = [wrap(a[0], ("+", "-", "*", "/")), wrap(a[1], pm)]
    elif obj.fn == "^":
        if len(a) != 2:
            raise ValueError("invalid formula in 'update'")
        new = [wrap(a[0], ("+", "-", "*", "/", ":")), wrap(a[1], pm)]
    else:
        new = [_expand_dots(e, value) for e in a]
    return Call(obj.fn, tuple((n, x) for (n, _), x in zip(obj.args, new)))


def update_formula(old: str, new: str) -> str:
    """stats ``update.formula(old, new)``: C_updateform (``.`` expansion) then
    ``formula(terms.formula(tmp, simplify = TRUE))`` (labels containing ``|``
    parenthesised, offsets added back, ``- 1`` without intercept), deparsed."""
    from .rformula import Call, deparse, parse, terms_formula
    o, nw = parse(old), parse(new)
    if not (isinstance(o, Call) and o.fn == "~" and isinstance(nw, Call) and nw.fn == "~"):
        raise ValueError("formula expected")
    if len(o.args) == 2:
        lhs, rhs = o.arg(0), o.arg(1)
        if len(nw.args) == 1:
            nw = Call("~", ((None, lhs), nw.args[0]))
        nw = Call("~", ((None, _expand_dots(nw.arg(0), lhs)), (None, _expand_dots(nw.arg(1), rhs))))
    else:
        rhs = o.arg(0)
        k = len(nw.args) - 1
        args = list(nw.args)
        args[k] = (None, _expand_dots(nw.arg(k), rhs))
        nw = Call("~", tuple(args))
    t = terms_formula(nw)
    tmp = [f"( {lab} )" if "|" in lab else lab for lab in t.term_labels]
    tmp += [t.varnames[i] for i in t.offset]
    rhs_s = " + ".join(tmp) if tmp else "1"
    if not t.intercept:
        rhs_s += " - 1"
    if len(nw.args) == 2:
        return deparse(parse(f"{deparse(nw.arg(0))} ~ {rhs_s}"))
    return deparse(parse(f"~ {rhs_s}"))


def update(m: LmerMod, formula: str | None = None, **args) -> LmerMod:
    """R ``update(object, formula., ...)`` (update.merMod): the fit's call with
    ``formula`` updated by ``update_formula(formula(m), formula)`` and the given
    ``lmer`` arguments replaced, evaluated again (a new ``lmer()`` fit)."""
    from .driver import lmer
    from .inference import formula as formula_of
    nlmm = bool(m.devcomp.dims.get("NLMM"))      # update.merMod re-evaluates nlmer's call
    if nlmm and formula is not None:
        raise NotImplementedError("update(<nlmer fit>, formula) not implemented")
    call = dict(m.call)
    if formula is not None:
        call["formula"] = update_formula(formula_of(m), formula)
    call.update(args)
    if nlmm:
        from .nlmm import nlmer
        return nlmer(**call)
    return lmer(**call)


# ---- anova(m): sequential F table ------------------------------------------------------

def _dgemv_n(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """R ``A %*% x`` (array.c matprod, no NA/Inf): BLAS dgemv("N"), from the
    OpenBLAS R uses (as lme4python.linpack does)."""
    import ctypes as C
    from .linpack import _b, _i
    A = np.asfortranarray(A, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    m_, n_ = A.shape
    z = np.zeros(m_)
    P = C.POINTER(C.c_double)
    _b().dgemv_(C.c_char_p(b"N"), _i(m_), _i(n_), C.byref(C.c_double(1.0)),
                A.ctypes.data_as(P), _i(m_), x.ctypes.data_as(P), _i(1),
                C.byref(C.c_double(0.0)), z.ctypes.data_as(P), _i(1), C.c_size_t(1))
    return z


def _anova_single(m: LmerMod) -> AnovaTable:
    """anovaLmer for one model: per fixed-effects term, ``ss`` = sum over its
    columns of ``(RX beta)^2``, ``ms = ss/df``, ``F = ms/sigma^2`` (no p-values,
    as lme4); the intercept row dropped."""
    from .driver import _r_sum
    from .rformula import fixed_part
    if m.devcomp.dims.get("NLMM"):         # R 2.1-0: the nlmer X's terms give one name twice
        warnings.warn("non-unique values when setting 'row.names': ")
        raise ValueError("duplicate 'row.names' are not allowed")
    info: dict = {}
    fixed_part(m.call["formula"], m.call["data"], m.call.get("contrasts"),
               subset=m.call.get("subset"), weights=m.call.get("weights"),
               offset=m.call.get("offset"), na_action=m.call.get("na_action", "na.omit"),
               assign_out=info)            # K+M merge: same rows/levels as the fit
    asgn, labels = info["assign"], info["term_labels"]
    names = list(m.fixef)
    if len(asgn) != len(names):
        raise RuntimeError("length(asgn) == dc$dims[[\"p\"]] is not TRUE")
    v = _dgemv_n(m.pp.RX(), np.array(list(m.fixef.values())))
    ss = v * v
    groups = list(dict.fromkeys(asgn))                  # unique(asgn), split() order sorted
    nmeffects = [labels[a - 1] for a in groups if a > 0]
    if "(Intercept)" in names:
        nmeffects = ["(Intercept)"] + nmeffects
    keys = sorted(set(asgn))                            # split(ss, asgn): factor levels
    ssg = np.array([_r_sum([ss[i] for i in range(len(asgn)) if asgn[i] == k]) for k in keys])
    df = np.array([float(sum(1 for a in asgn if a == k)) for k in keys])
    if len(ssg) != len(nmeffects):
        raise RuntimeError("length(ss) == length(nmeffects) is not TRUE")
    ms = ssg / df
    sig = m.sigma
    f = ms / (sig * sig)
    keep = [i for i, nm in enumerate(nmeffects) if nm != "(Intercept)"]  # table[-match(...), ]
    cols = {"npar": df[keep], "Sum Sq": ssg[keep], "Mean Sq": ms[keep], "F value": f[keep]}
    return AnovaTable(cols, [nmeffects[i] for i in keep], ["Analysis of Variance Table"])


# ---- drop1 ----------------------------------------------------------------------------

def _fixed_terms(m: LmerMod):
    """terms(m) (terms.merMod, fixed.only = TRUE): terms of formula(m, fixed.only)."""
    from .inference import formula as formula_of
    from .rformula import parse, terms_formula
    return terms_formula(parse(formula_of(m, fixed_only=True)), list(m.call["data"].keys()))


def drop_scope(m: LmerMod) -> list[str]:
    """stats ``drop.scope(terms(m))`` (factor.scope): the terms not contained in
    another term (marginality)."""
    t = _fixed_terms(m)
    labels = list(t.term_labels)
    facs = np.asarray(t.factors)[:, :len(labels)] > 0
    if facs.shape[1] > 1:
        f = facs.T.astype(int) @ facs.astype(int)              # crossprod(facs > 0)
        labels = [lab for i, lab in enumerate(labels)
                  if max(f[i, j] for j in range(len(labels)) if j != i) != f[i, i]]
    return labels


def drop1(m: LmerMod, scope=None, scale: float = 0, test: str = "none", k: float = 2,
          trace: bool = False) -> AnovaTable:
    """R ``drop1(object, scope, scale, test = c("none", "Chisq"), k)``
    (drop1.merMod): each droppable fixed term removed by ``update(m, ~ . - term)``,
    compared by ``extractAIC`` (REML fits are refitted with ML, as R)."""
    from .inference import deparse_lines, expand_double_verts, extractAIC, nobs
    if test not in ("none", "Chisq", "user"):
        raise ValueError("'arg' should be one of \"none\", \"Chisq\", \"user\"")
    if test == "user":
        raise NotImplementedError("drop1(test = \"user\", sumFun = ...)")
    if trace:
        raise NotImplementedError("drop1(trace = TRUE)")
    tl = list(_fixed_terms(m).term_labels)
    if scope is None:
        scope = drop_scope(m)
    else:
        if isinstance(scope, str):                  # a formula: its fixed terms
            from .rformula import parse, terms_formula
            from .inference import formula as formula_of
            f = update_formula(formula_of(m), scope)
            scope = list(terms_formula(parse(f)).term_labels)
            scope = [s for s in scope if "|" not in s]
        if not all(s in tl for s in scope):
            raise ValueError("scope is not a subset of term labels")
    ss = extractAIC(m, scale, k)
    rows = [ss]
    n0 = nobs(m)
    for tt in scope:
        nfit = update(m, f"~ . - {tt}")
        rows.append(extractAIC(nfit, scale, k))
        if nobs(nfit) != n0:
            raise ValueError("number of rows in use has changed: remove missing values?")
    ans = np.array(rows, dtype=np.float64)
    dfs = ans[0, 0] - ans[:, 0]
    dfs[0] = math.nan
    cols = {"npar": dfs, "AIC": ans[:, 1].copy()}
    if test == "Chisq":
        dev = ans[:, 1] - k * ans[:, 0]
        dev = dev - dev[0]
        dev[0] = math.nan
        P = dev.copy()
        for i in range(1, len(dev)):                 # safe_pchisq: df <= 0 -> NA
            P[i] = math.nan if not dfs[i] > 0 else pchisq(dev[i], dfs[i], False)
        cols.update({"LRT": dev, "Pr(Chi)": P})
    head = ["Single term deletions", "\nModel:"] + deparse_lines(expand_double_verts(m.call["formula"]))
    if scale > 0:
        head.append(f"\nscale:  {rformat.format_num([scale])[0].strip()} \n")
    return AnovaTable(cols, ["<none>"] + list(scope), head)
