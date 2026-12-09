"""lmer() driver (module name avoids shadowing by the exported function `lmer`),
ported from R: lme4 2.0-6 and nloptr 2.2.1 (DESIGN D6, D10).

Path (as R): ``lmer`` -> ``lFormula`` -> ``mkLmerDevfun`` -> ``optimizeLmer``
-> ``optwrap`` -> ``nloptwrap`` -> ``nloptr`` (-> NLopt 2.11.0, PyPI ``nlopt``)
-> ``deriv12`` -> ``checkConv`` -> ``mkMerMod``.

Sources (line numbers: lme4 2.0-6 / nloptr 2.2.1 tarballs):
  lme4/R/lmer.R        lmer (5-86), getOptfun, optwrap (2512-2627)
  lme4/R/modular.R     mkLmerDevfun (652-708), optimizeLmer (713-786),
                       check.boundary (925-955), getStart (551), doCheck, checkCtrlLevels
  lme4/R/utilities.R   nloptwrap (836-857), getConv/getMsg/.optinfo (434-460),
                       mkMerMod (479-574), getSingTol (974)
  lme4/R/deriv.R       deriv12
  lme4/R/checkConv.R   checkConv, checkHess
  lme4/R/lmerControl.R merControl defaults
  nloptr/R/nloptr.R, R/is.nloptr.R, R/nloptr.add.default.options.R,
  R/nloptr.get.default.options.R, src/nloptr.c (getOptions, NLoptR_Optimize)
Findings, the nloptr option list and DESIGN choices: docs/tracks/TRACK_C_NOTES.md.
"""
from __future__ import annotations

import contextvars
import logging
import math
import sys
import types
import warnings
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Mapping

import nlopt
import numpy as np

from ._capi import lmer_Deviance, lmerRespPtr, merPredDPtr
from .modular import LFormula, lFormula, mkLmerConstruction, mkMkPar, mkMkTheta, upReCovs

# ---- devfun-call trace (test instrumentation; mirrors the trace() points of
# tools/gen_fixture_opt_sleepstudy.R). None = off. Entries: (phase, theta, deviance).
# R message() -> logger "lme4python" at INFO (DESIGN D10, C4, owner). Unlike a bare
# library logger it is visible by default, as R's messages are (e.g. "boundary
# (singular) fit"); silence: logging.getLogger("lme4python").setLevel(logging.WARNING).
class _StderrHandler(logging.StreamHandler):
    """Writes to the *current* sys.stderr (looked up per record, like
    logging.lastResort), so later redirections (redirect_stderr, notebooks,
    pytest) are honoured."""
    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, value):
        pass


log = logging.getLogger("lme4python")
if not log.handlers:
    _h = _StderrHandler()                           # stderr, like R's message()
    _h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False                          # no duplicates via a configured root

PHASES = {"init": 1, "nloptr_x0": 2, "optimizer": 3, "derivs": 4, "reset": 5,
          "restart_edge": 6, "check_boundary": 7}
# Per thread / asyncio task (contextvars, Track U): ``driver.TRACE = []`` and
# ``driver.TRACE`` / ``driver._phase`` read and set the current context's values,
# so fits in other threads neither see nor append to this one's trace.
_TRACE: contextvars.ContextVar = contextvars.ContextVar("lme4python_TRACE", default=None)
_PHASE: contextvars.ContextVar = contextvars.ContextVar("lme4python_phase", default="init")


class _DriverModule(types.ModuleType):
    @property
    def TRACE(self) -> list | None:
        return _TRACE.get()

    @TRACE.setter
    def TRACE(self, value: list | None) -> None:
        _TRACE.set(value)

    @property
    def _phase(self) -> str:
        return _PHASE.get()


sys.modules[__name__].__class__ = _DriverModule


def _set_phase(p: str) -> None:
    _PHASE.set(p)


def getSingTol() -> float:
    return 1e-4          # getOption("lme4.singular.tolerance", 1e-4)


# ---- control (lmerControl.R merControl, mod.type = "lmer") -------------------

def _makeCC(action: str, tol: float, **extra) -> dict:
    return {"action": action, "tol": tol, **extra}


CHECK_RANKX = ("message+drop.cols", "silent.drop.cols", "warn+drop.cols", "stop.deficient", "ignore")
CHECK_SCALEX = ("warning", "stop", "silent.rescale", "message+rescale", "warn+rescale", "ignore")


@dataclass
class LmerControl:
    """R ``lmerControl()``: the fields the lmer path reads. R's dotted names use
    ``_`` (``boundary.tol`` -> ``boundary_tol``); ``optCtrl`` keeps R's name."""
    optimizer: str = "nloptwrap"
    restart_edge: bool = True
    boundary_tol: float = 1e-5
    calc_derivs: bool | None = None
    use_last_params: bool = False
    check_conv_nobsmax: float = 1e4
    check_conv_nparmax: float = 10
    check_conv_grad: dict = field(default_factory=lambda: _makeCC("warning", 2e-3, relTol=None))
    check_conv_singular: dict = field(default_factory=lambda: _makeCC("message", getSingTol()))
    check_conv_hess: dict = field(default_factory=lambda: _makeCC("warning", 1e-6))
    optCtrl: dict = field(default_factory=dict)
    # ---- Track K: checkControl (lmerControl.R merControl defaults; used by lFormula)
    check_nobs_vs_rankZ: str = "ignore"
    check_nobs_vs_nlev: str = "stop"
    check_nlev_gtreq_5: str = "ignore"
    check_nlev_gtr_1: str = "stop"
    check_nobs_vs_nRE: str = "stop"
    check_rankX: str = "message+drop.cols"
    check_scaleX: str = "warning"
    check_formula_LHS: str = "stop"
    # ---- end Track K
    # ---- Track Y2: glmerControl (lmerControl.R merControl, mod.type="glmer")
    tol_pwrss: float = 1e-7
    compDev: bool = True
    nAGQ0initStep: bool = True
    check_response_not_const: str = "stop"
    # lme4 2.1-0 glmerControl (R: absent from lmerControl(); readers use R's %||% defaults)
    disp_method: str = "moment"
    maxPhiIter: int = 100
    disp_dof_correction: bool = True
    # ---- end Track Y2

    def __post_init__(self) -> None:
        for name, kinds in (("check_rankX", CHECK_RANKX), ("check_scaleX", CHECK_SCALEX)):
            if getattr(self, name) not in kinds:          # R: match.arg (exact names here)
                raise ValueError("'arg' should be one of " + ", ".join(f"'{k}'" for k in kinds))
        # R chk.cconv (lmerControl.R:52-60): a bare string such as "stop" is the
        # check's default list with that action (found by Track G).
        defaults = {f.name: f for f in fields(self)}
        for name in ("check_conv_grad", "check_conv_singular", "check_conv_hess"):
            if isinstance(getattr(self, name), str):
                cc = defaults[name].default_factory()
                cc["action"] = getattr(self, name)
                setattr(self, name, cc)


lmerControl = LmerControl


def glmerControl(optimizer=("bobyqa", "Nelder_Mead"), **kw) -> LmerControl:
    """R ``glmerControl()`` (lmerControl.R merControl, mod.type="glmer"): the
    defaults glmer's R-glue reads (optimizer pair, no edge restart, tolPwrss,
    compDev, nAGQ0initStep, check.response.not.const).

    ``nAGQ0initStep`` and the other glmer-only fields are keyword fields of
    ``LmerControl``."""
    if isinstance(optimizer, str):
        optimizer = (optimizer, optimizer)              # replicate(2, optimizer)
    # lme4 2.1-0 merControl (mod.type = "glmer"): disp_method, maxPhiIter, disp_dof_correction
    dm = kw.pop("disp_method", ("moment", "old/buggy"))
    if not isinstance(dm, str):
        dm = dm[0]                                      # match.arg on the default vector
    if dm not in ("moment", "old/buggy"):
        raise ValueError("'arg' should be one of \u201cmoment\u201d, \u201cold/buggy\u201d")
    mpi = kw.pop("maxPhiIter", 100)
    if (isinstance(mpi, bool) or not isinstance(mpi, (int, float, np.integer, np.floating))
            or not mpi >= 1):
        raise ValueError("'maxPhiIter' must be a single positive integer")
    ddc = kw.pop("disp_dof_correction", True)
    if not isinstance(ddc, (bool, np.bool_)):
        raise ValueError("'disp_dof_correction' must be TRUE or FALSE")
    kw.update(disp_method=dm, maxPhiIter=int(mpi), disp_dof_correction=bool(ddc))
    kw.setdefault("check_conv_nparmax", 20)          # formals(glmerControl): 20 (lmer: 10)
    for k, v in (("restart_edge", False), ("boundary_tol", 1e-5), ("tol_pwrss", 1e-7),
                 ("compDev", True), ("nAGQ0initStep", True),
                 ("check_response_not_const", "stop")):   # glmer defaults; the user's win
        kw.setdefault(k, v)
    return LmerControl(optimizer=tuple(optimizer), **kw)


# ---- result (DESIGN D3, D10) ----------------------------------------------------

@dataclass
class Derivs:
    gradient: np.ndarray
    Hessian: np.ndarray


@dataclass
class Lme4Conv:
    """checkConv() result: R ``list(code=, messages=)``; absent entries are None/[]."""
    messages: list[str] = field(default_factory=list)
    code: Any = None


@dataclass
class OptConv:
    opt: int
    lme4: Lme4Conv | None


@dataclass
class OptInfo:
    """R ``m@optinfo`` (utilities.R ``.optinfo``)."""
    optimizer: str
    control: dict
    derivs: Derivs | None
    conv: OptConv
    feval: int | None
    message: str
    warnings: list[str]
    val: np.ndarray


@dataclass
class Devcomp:
    """R ``m@devcomp``: named vectors ``cmp`` (double; R ``NA`` -> nan) and
    ``dims`` (integer) as dicts with R's names and order."""
    cmp: dict[str, float]
    dims: dict[str, int]


_DEVIANCE_REML_WARNING = ("deviance() is deprecated for REML fits; use REMLcrit for the REML "
                          "criterion or deviance(.,REML=FALSE) for deviance calculated at the REML fit")


@dataclass
class LmerMod:
    """R ``lmerMod`` (subset): ``fixef(m)``, ``getME(m, "theta")``, ``sigma(m)``,
    ``logLik(m)``, ``deviance(m)`` (property), ``m@devcomp``, ``m@optinfo``,
    ``isREML(m)`` (``REML``). Other REML/ML criteria: ``REMLcrit``, ``devCrit``."""
    fixef: dict[str, float]
    theta: np.ndarray
    sigma: float
    logLik: float
    devcomp: Devcomp
    optinfo: OptInfo
    REML: bool = False
    # ---- Track E: state the accessors (accessors.py) read, snapshotted at fit time.
    # R reads pp$b(1) / resp$mu / resp$y live from the reference objects (notes E4).
    cnms: list = field(default_factory=list)   # R m@cnms: [(group, columns)], R's term order
    flist: dict = field(default_factory=dict)  # R m@flist: group -> modular.Factor
    b: np.ndarray = None       # pp$b(1)  (ranef)
    y: np.ndarray = None       # resp$y   (residuals)
    mu: np.ndarray = None      # resp$mu  (fitted, residuals)
    reCovs: list = None        # attr(m, "reCovs") (VarCorr; Track J)
    # ---- end Track E
    # ---- Track H: what inference.py reads (vcov, summary, print, getME, ...).
    # R's merMod holds the live pp/resp reference objects; so do we (not snapshots).
    pp: Any = None             # R m@pp:   _capi.merPredDPtr (+ its buffers, .pp)
    resp: Any = None           # R m@resp: _capi.lmerRespPtr (+ its buffers, .resp)
    lf: Any = None             # lFormula() result (X, X_colnames, reTrms)
    frame: dict = None         # R m@frame: the formula's columns, as given (D9 B1)
    call: dict = None          # R m@call: formula (string), REML
    # ---- end Track H
    # ---- Track K (WP-DATA): attr(m@frame, "na.action") (rformula.NaAction; None =
    # R NULL) and row.names(m@frame) (data rows as "1".."N"; DESIGN K2)
    na_action: Any = None
    row_names: list = None
    # ---- end Track K
    # ---- Track Y2: glmerMod. GLMM = R's dims[['GLMM']]; family = R's resp$family
    # (a Family / GlmerFamily); deviance() is sum(residuals(type="deviance")^2)
    # for a GLMM (R deviance.merMod), not opt$fval / resp$resDev().
    GLMM: bool = False
    family: Any = None
    # R m@beta = pp$beta(fac) at fit time; for glmer nAGQ>0 the final pp$beta(1)
    # is not the fitted value, so mkMerMod stores it (getME("beta") reads it).
    beta: np.ndarray = None
    # ---- end Track Y2

    @property
    def deviance(self) -> float:
        """R ``deviance.merMod(m)`` (lmer.R:697): for a GLMM,
        ``sum(residuals(type="deviance")^2)`` (not the C core's ``resDev()``);
        for a REML LMM it warns, as R does, and returns the REML criterion;
        ``devCrit(m, REML=False)`` gives the ML deviance at the REML estimates."""
        if self.GLMM:
            # R deviance.merMod: sum(residuals(type="deviance")^2), residuals.glmResp
            # = sign(y-mu)*sqrt(pmax(0, devResid)) (lmer.R:1654); R's sum order.
            d = np.sqrt(np.maximum(0.0, self.resp.ptr.devResid(len(self.y))))
            r = np.where(self.y > self.mu, d, -d)
            return _r_sum(r * r)
        if self.REML:
            warnings.warn(_DEVIANCE_REML_WARNING)
            return devCrit(self, REML=True)
        return devCrit(self, REML=False)


# ---- mkLmerDevfun (modular.R:652-708) ----------------------------------------

@dataclass
class Rho:
    """R's ``environment(devfun)``."""
    pp: Any
    resp: Any
    ppPtr: merPredDPtr
    respPtr: lmerRespPtr
    mkPar: Callable
    mkTheta: Callable
    lower: np.ndarray = None
    upper: np.ndarray = None


# R's mean()/var()/sum() for the start values below: same accumulation as R's C
# (80-bit LDOUBLE, sequential; numpy longdouble is the same x87 type on x86-64).
# Sources: R 4.5.3 src/main/summary.c (real_mean, integer_mean, rsum),
# src/library/stats/src/cov.c (cov_na_1, MEAN_), stats/R/ave.R.
_LD = np.longdouble


def _r_mean(x: np.ndarray) -> float:
    n = len(x)
    s = _LD(0)
    for v in x:
        s += v if x.dtype.kind == "f" else _LD(int(v))
    if x.dtype.kind != "f":
        return float(s / n)                     # integer_mean: no second pass
    if not math.isfinite(float(s)):
        raise NotImplementedError("mean() of values whose sum overflows")
    s /= n
    if math.isfinite(float(s)):
        t = _LD(0)
        for v in x:
            t += v - s
        s += t / n
    return float(s)


def _r_var(x: np.ndarray) -> float:
    """var(x) for a NA-free vector: cov.c cov_na_1 with MEAN_."""
    x = np.asarray(x, dtype=np.float64)            # coerceVector(x, REALSXP)
    n = len(x)
    if n <= 1:
        return math.nan
    s = _LD(0)
    for v in x:
        s += v
    tmp = s / n
    if math.isfinite(float(tmp)):
        s = _LD(0)
        for v in x:
            s += v - tmp
        tmp = tmp + s / n
    xm = _LD(np.float64(tmp))                       # xxm: LDOUBLE holding xm[i] (a double)
    s = _LD(0)
    for v in x:
        d = v - xm                                 # long double subtraction (Track Z1)
        s += d * d
    return float(s / (n - 1))


def _r_ave(y: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """ave(y, f): each element replaced by its group's mean()."""
    out = np.empty(len(y))
    for k in np.unique(codes):
        idx = np.flatnonzero(codes == k)
        out[idx] = _r_mean(y[idx])
    return out


def _r_sum(x) -> float:
    s = _LD(0)
    for v in x:
        s += v
    return float(s)


def mkLmerDevfun(lf: LFormula, start=None) -> Callable:
    pp, resp = mkLmerConstruction(lf)        # merPredD$new, mkRespMod
    ppPtr, respPtr = merPredDPtr(pp), lmerRespPtr(resp)
    # R initialises both lazily on the first pp$ptr()/resp$ptr(), in this order
    ppPtr.initializePtr()
    respPtr.initializePtr()
    reCovs = lf.reTrms.reCovs                # mkMkPar/mkMkTheta (identity if all us)
    rho = Rho(pp, resp, ppPtr, respPtr, mkMkPar(reCovs), mkMkTheta(reCovs))

    def devfun(par) -> float:
        theta = rho.mkTheta(np.array(par, dtype=np.float64))     # as.double(par)
        d = lmer_Deviance(ppPtr, respPtr, theta)
        trace = _TRACE.get()
        if trace is not None:
            trace.append((_PHASE.get(), pp.theta.copy(), d))
        return d

    devfun.rho = rho                          # R: environment(devfun)
    # start values when all terms are (1|f) and no `start` given (modular.R:690-701)
    rt = lf.reTrms
    if (start is None and all(c == ["(Intercept)"] for _, c in rt.cnms)
            and len(rt.flist) == len(rt.lower)
            and lf.y is not None):
        v = np.array([_r_var(_r_ave(lf.y, f.codes)) for f in rt.flist.values()])
        v_e = _r_var(lf.y) - _r_sum(v)
        if not math.isnan(v_e) and v_e > 0:
            v_rel = v / v_e
            if np.all(v_rel >= rt.lower ** 2):
                ppPtr.setTheta(np.sqrt(v_rel))   # writes pp.theta, as R's buffer
    _set_phase("init")
    if len(resp.y) > 0:
        devfun(rho.mkPar(pp.theta.copy()))    # one evaluation to set all values
    rho.lower = lf.reTrms.lower.copy()
    rho.upper = (lf.reTrms.upper.copy() if lf.reTrms.upper is not None
                 else np.full(len(rho.lower), np.inf))
    return devfun


def _r_deparse_chr(v: list[str]) -> str:
    """deparse() of a character vector (plain names only)."""
    q = [f'"{x}"' for x in v]
    return q[0] if len(q) == 1 else "c(" + ", ".join(q) + ")"


def _is_numeric(v) -> bool:
    """R is.numeric(): a double/integer vector (not logical, character, list)."""
    if isinstance(v, bool) or v is None:
        return False
    if isinstance(v, (int, float, np.integer, np.floating)):
        return True
    if isinstance(v, (list, tuple, np.ndarray)):
        try:
            a = np.asarray(v)
        except ValueError:                   # ragged: an R list
            return False
        if a.ndim > 1:                       # nested sequences: an R list
            return False
        return a.dtype.kind in "iuf" or (a.dtype == object and len(a) > 0 and all(
            isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)
            for x in v))
    return False


def getStart(start, rho: Rho, nAGQ: int = 0) -> np.ndarray:
    """modular.R:551 getStart (Track P). ``start``: None (R NULL), a numeric
    vector (theta/par), or a dict (R named list) with ``theta`` and/or ``par``
    (``fixef``/``beta`` only for nAGQ > 0, i.e. glmer)."""
    par = par0 = rho.mkPar(rho.pp.theta.copy())
    fixef = fixef0 = rho.pp.delb
    if start is None:
        pass
    elif _is_numeric(start):
        par = np.atleast_1d(np.asarray(start, dtype=np.float64))
    elif isinstance(start, Mapping):
        valid = ["par", "theta"] + (["fixef", "beta"] if nAGQ > 0 else [])
        invalid = [k for k in start if k not in valid]          # setdiff keeps order
        invalid = list(dict.fromkeys(invalid))
        if invalid:
            raise ValueError(f"'start' has invalid names {_r_deparse_chr(invalid)}")
        if not all(_is_numeric(v) for v in start.values()):
            raise ValueError("'start' has non-numeric components")
        npar, ntheta = start.get("par") is None, start.get("theta") is None
        if not (npar and ntheta):
            if not (npar or ntheta):
                log.info("ignoring start$theta")                 # R message()
            par = np.atleast_1d(np.asarray(start["theta"] if npar else start["par"],
                                           dtype=np.float64))
        nfixef, nbeta = start.get("fixef") is None, start.get("beta") is None
        if not (nfixef and nbeta):
            if not (nfixef or nbeta):
                log.info("ignoring start$beta")                 # R message()
            fixef = np.atleast_1d(np.asarray(start["beta"] if nfixef else start["fixef"],
                                             dtype=np.float64))
            # R matches named start$fixef against colnames(X); a dict here has no
            # names, so that branch is skipped
            # shortcut: named start$fixef reordering, add if a caller needs it
    elif isinstance(start, (list, tuple)) and len(start) > 0 and not _is_numeric(start):
        raise ValueError("'start' does not have names")          # an unnamed R list
    else:
        raise ValueError("'start' is not NULL, a numeric vector, or a list")
    if len(par) != len(par0):
        raise ValueError(f"starting value of 'par' has length not equal to {len(par0)}")
    if len(fixef) != len(fixef0):
        raise ValueError(f"starting value of 'fixef' has length not equal to {len(fixef0)}")
    return np.concatenate([par, fixef]) if nAGQ > 0 else par


# ---- nloptr 2.2.1 ---------------------------------------------------------------

# nloptr.get.default.options(): name -> default (the options getOptions() reads,
# plus the ones nloptr.R reads). is_termination_condition marked by _TERMINATION.
_NLOPTR_DEFAULTS = {
    "algorithm": None, "stopval": -math.inf, "ftol_rel": 0.0, "ftol_abs": 0.0,
    "xtol_rel": 1.0e-04, "xtol_abs": None,  # rep(0.0, length(x0))
    "maxeval": 100, "maxtime": -1.0, "print_level": 0, "check_derivatives": False,
    "population": 0, "vector_storage": 20, "ranseed": 0,
}
_TERMINATION = ("stopval", "ftol_rel", "ftol_abs", "xtol_rel", "xtol_abs", "maxeval", "maxtime")
_STATUS_MESSAGE = {   # src/nloptr.c convertStatusToMessage
    1: "NLOPT_SUCCESS: Generic success return value.",
    2: "NLOPT_STOPVAL_REACHED: Optimization stopped because stopval (above) was reached.",
    3: "NLOPT_FTOL_REACHED: Optimization stopped because ftol_rel or ftol_abs (above) was reached.",
    4: "NLOPT_XTOL_REACHED: Optimization stopped because xtol_rel or xtol_abs (above) was reached.",
    5: "NLOPT_MAXEVAL_REACHED: Optimization stopped because maxeval (above) was reached.",
    6: "NLOPT_MAXTIME_REACHED: Optimization stopped because maxtime (above) was reached.",
    -1: "NLOPT_FAILURE: Generic failure code.",
    -2: "NLOPT_INVALID_ARGS: Invalid arguments (e.g. lower bounds are bigger than upper bounds, "
        "an unknown algorithm was specified, etcetera).",
    -3: "NLOPT_OUT_OF_MEMORY: Ran out of memory.",
    -4: "NLOPT_ROUNDOFF_LIMITED: Roundoff errors led to a breakdown of the optimization algorithm. "
        "In this case, the returned minimum may still be useful. (e.g. this error occurs in NEWUOA "
        "if one tries to achieve a tolerance too close to machine precision.)",
}


def nloptr_add_default_options(opts_user: Mapping, x0: np.ndarray) -> dict:
    """nloptr.add.default.options: every table option, user value else default.
    Names not in the table are dropped, as in R, but with a warning (deviation
    from R, owner's choice C3: a silent typo is a trap)."""
    unknown = sorted(set(opts_user) - set(_NLOPTR_DEFAULTS))
    if unknown:
        warnings.warn(f"optCtrl: unknown NLopt option(s) {unknown} ignored "
                      f"(R/nloptr drops them silently)")
    if not any(k in opts_user for k in _TERMINATION):
        warnings.warn("No termination criterion specified, using default(relative x-tolerance = 1e-04)")
    opts = {}
    for name, default in _NLOPTR_DEFAULTS.items():
        if opts_user.get(name) is not None:
            opts[name] = opts_user[name]
        elif name == "xtol_abs":
            opts[name] = np.zeros(len(x0))
        else:
            opts[name] = default
    return opts


def _algorithm(name: str) -> int:
    if not (isinstance(name, str) and name.startswith("NLOPT_") and hasattr(nlopt, name[6:])):
        raise ValueError(f"Incorrect algorithm supplied: {name!r}")
    if name[6:8] in ("LD", "GD"):
        raise NotImplementedError(f"gradient-based algorithm {name} (lmer has no gradient)")
    return getattr(nlopt, name[6:])


def NLoptR_Optimize(x0, eval_f, lb, ub, opts) -> dict:
    """src/nloptr.c NLoptR_Optimize + getOptions: same nlopt_set_* calls, same order."""
    n = len(x0)
    o = nlopt.opt(_algorithm(opts["algorithm"]), n)
    o.set_stopval(float(opts["stopval"]))
    o.set_ftol_rel(float(opts["ftol_rel"]))
    o.set_ftol_abs(float(opts["ftol_abs"]))
    o.set_xtol_rel(float(opts["xtol_rel"]))
    # asReal(R_opts_xtol_abs): only the FIRST element, replicated (nloptr.c getOptions)
    o.set_xtol_abs([float(np.ravel(opts["xtol_abs"])[0])] * n)
    o.set_maxeval(int(opts["maxeval"]))                # AS_INTEGER
    o.set_maxtime(float(opts["maxtime"]))
    o.set_population(int(opts["population"]))
    o.set_vector_storage(int(opts["vector_storage"]))
    if int(opts["ranseed"]) > 0:
        nlopt.srand(int(opts["ranseed"]))
    o.set_lower_bounds(np.asarray(lb, dtype=np.float64))
    o.set_upper_bounds(np.asarray(ub, dtype=np.float64))
    count = [0]
    best = [math.inf, np.array(x0, dtype=np.float64)]

    print_level = int(opts["print_level"])          # AS_INTEGER (Track P: verbose)
    out = sys.stdout.write                           # R: Rprintf

    def func_objective(x, grad):
        count[0] += 1
        if print_level >= 1:
            out("iteration: %d\n" % count[0])
        if print_level >= 3:
            out("\tx = %f\n" % x[0] if n == 1 else
                "\tx = (" + ", ".join("%f" % v for v in x) + ")\n")
        f = float(eval_f(x.copy()))
        if print_level >= 1:
            out("\tf(x) = %f\n" % f)
        if f < best[0]:
            best[0], best[1] = f, x.copy()
        return f

    o.set_min_objective(func_objective)
    try:
        x = o.optimize(np.array(x0, dtype=np.float64))
        status = o.last_optimize_result()
    except (nlopt.RoundoffLimited, ValueError, MemoryError, RuntimeError) as e:
        # Python's nlopt raises for status < 0 and drops x. R returns NLopt's x.
        # shortcut: x = first evaluated point with the lowest f (NLopt's best point
        # for BOBYQA; == R's x on two ROUNDOFF_LIMITED fits, TRACK_G_NOTES); re-check
        # for other NLopt algorithms.
        status = o.last_optimize_result()
        # FORCED_STOP: PyPI nlopt's status when the objective raised (nloptr never
        # force-stops); R's error unwinds out of nloptr, so propagate (Track G)
        if status >= 0 or status == nlopt.FORCED_STOP:
            raise
        x = best[1]
    return {"status": status, "message": _STATUS_MESSAGE.get(status, "Return status not recognized."),
            "iterations": count[0], "objective": o.last_optimum_value(), "solution": np.array(x),
            "version": f"{nlopt.version_major()}.{nlopt.version_minor()}.{nlopt.version_bugfix()}"}


def nloptr(x0, eval_f, lb=None, ub=None, opts: Mapping = {}) -> dict:
    """nloptr::nloptr for an objective without gradient or constraints."""
    x0 = np.array(x0, dtype=np.float64)
    if x0.size == 0:
        raise ValueError("x0 must have length > 0")
    _set_phase("nloptr_x0")
    lb = np.full(x0.size, -np.inf) if lb is None else np.asarray(lb, dtype=np.float64)
    ub = np.full(x0.size, np.inf) if ub is None else np.asarray(ub, dtype=np.float64)
    eval_f(x0)                    # R/nloptr.R:380  is.list(eval_f(x0, ...))
    opts = nloptr_add_default_options(opts, x0)
    if opts["check_derivatives"]:
        warnings.warn(f"Skipping derivative checker because algorithm '{opts['algorithm']}' "
                      "does not use gradients.")
    # is.nloptr(ret) (R/is.nloptr.R)
    if np.isnan(x0).any():
        raise ValueError("x0 contains NA")
    if x0.size != lb.size:
        raise ValueError("length(lb) != length(x0)")
    if x0.size != ub.size:
        raise ValueError("length(ub) != length(x0)")
    if np.any(x0 < lb):
        raise ValueError("at least one element in x0 < lb")
    if np.any(x0 > ub):
        raise ValueError("at least one element in x0 > ub")
    _algorithm(opts["algorithm"])
    if math.isnan(eval_f(x0)):    # R/is.nloptr.R:93  f0 <- x$eval_f(x$x0)
        raise ValueError("objective in x0 returns NA")
    _set_phase("optimizer")
    num_evals, ret = 0, None
    while num_evals <= 10:
        num_evals += 1
        ret = NLoptR_Optimize(x0, eval_f, lb, ub, opts)
        if opts["maxtime"] > 0 or ret["status"] != 6:
            break
    ret["options"] = opts
    return ret


def nloptwrap(par, fn, lower, upper, control: Mapping = {}) -> dict:
    """utilities.R:836-857."""
    control = dict(control)
    for k, v in {"algorithm": "NLOPT_LN_BOBYQA", "xtol_abs": 1e-8, "ftol_abs": 1e-8,
                 "maxeval": 1e5}.items():
        if control.get(k) is None:
            control[k] = v
    res = nloptr(x0=par, eval_f=fn, lb=lower, ub=upper, opts=control)
    s = res["status"]
    return {"par": res["solution"], "fval": res["objective"], "feval": res["iterations"],
            "conv": s if (s < 0 or s == 5) else 0, "message": res["message"]}


# ---- optwrap (lmer.R:2512-2627) / deriv12 (deriv.R) ---------------------------

def deriv12(fun, x, delta=1e-4, fx=None) -> Derivs:
    """deriv.R deriv12 without lower/upper (lme4 never passes them here)."""
    x = np.asarray(x, dtype=np.float64)
    _set_phase("derivs")
    nx = len(x)
    if fx is None:
        fx = fun(x)
    H = np.full((nx, nx), np.nan, order="F")
    g = np.zeros(nx)
    xadd, xsub = x + delta, x - delta

    def spos(*mods):              # base x with element pos taken from mod vector
        b = x.copy()
        for mod, pos in mods:
            b[pos] = mod[pos]
        return b

    for j in range(nx):
        fadd = fun(spos((xadd, j)))
        fsub = fun(spos((xsub, j)))
        udj = ldj = delta
        H[j, j] = fadd / udj**2 - 2 * fx / (udj * ldj) + fsub / ldj**2
        g[j] = (fadd - fsub) / (udj + ldj)
        for i in range(j):
            ud_i = ld_i = delta
            H[i, j] = H[j, i] = (fun(spos((xadd, i), (xadd, j))) / (ud_i + udj)**2
                                 - fun(spos((xadd, i), (xsub, j))) / (ud_i + ldj)**2
                                 - fun(spos((xsub, i), (xadd, j))) / (ld_i + udj)**2
                                 + fun(spos((xsub, i), (xsub, j))) / (ld_i + ldj)**2)
    return Derivs(gradient=g, Hessian=H)


def getConv(opt: dict):
    return opt["conv"] if opt.get("conv") is not None else opt.get("convergence")


def getMsg(opt: dict) -> str:
    if opt.get("msg") is not None:
        return opt["msg"]
    return opt["message"] if opt.get("message") is not None else ""


def optwrap(optimizer, fn, par, lower=-np.inf, upper=np.inf, control: Mapping = {},
            adj=False, calc_derivs=True, force_calc_derivs=False, use_last_params=False,
            verbose=0) -> dict:
    if calc_derivs is None:
        calc_derivs = True
    # getOptfun: the optimizers ported (bobyqa: Track M; Nelder_Mead: Track P;
    # nlminbwrap: Track S)
    if optimizer not in ("nloptwrap", "bobyqa", "Nelder_Mead", "nlminbwrap"):
        raise NotImplementedError(f"optimizer {optimizer!r} not implemented "
                                  "(nloptwrap, bobyqa, Nelder_Mead, nlminbwrap)")
    par = np.array(par, dtype=np.float64)
    lower = np.resize(np.asarray(lower, dtype=np.float64), par.size)   # rep_len
    upper = np.resize(np.asarray(upper, dtype=np.float64), par.size)
    control = dict(control)
    if adj:      # control tweaks for nlmer/glmer's second round (Track P; lmer: adj=False)
        isnum = lambda v: isinstance(v, (int, float, np.number, np.ndarray)) and not isinstance(v, bool)
        if optimizer == "bobyqa":
            if not isnum(control.get("rhobeg")):
                control["rhobeg"] = 0.0002
            if not isnum(control.get("rhoend")):
                control["rhoend"] = 2e-7
        elif optimizer == "Nelder_Mead":
            if control.get("xst") is None:
                betaSD = np.sqrt(np.diag(fn.rho.ppPtr.unsc()))
                xst0 = np.full(par.size - betaSD.size, 0.1)
                xst1 = np.minimum(betaSD, 10)
                control["xst"] = 0.2 * np.r_[xst0, xst1]
            if control.get("xt") is None:
                control["xt"] = np.asarray(control["xst"]) * 5e-4
    if optimizer == "bobyqa":
        if np.all(par == 0):
            par[:] = 0.001                           # "minor kludge"
        if not isinstance(control.get("iprint"), (int, float)):
            control["iprint"] = min(int(verbose), 3)
    elif optimizer == "Nelder_Mead":
        control["verbose"] = verbose
    elif optimizer == "nloptwrap":
        control["print_level"] = min(float(verbose), 3)
    elif verbose:      # switch's default arm; before withCallingHandlers: not in optinfo
        warnings.warn(f"'verbose' not yet passed to optimizer '{optimizer}'; "
                      "consider fixing optwrap()")
    # lme4 2.1-0: record the last parameters evaluated, on the scale of 'par' (the
    # theta -> par map loses information, e.g. rho when sigma = 0)
    last_par = None
    if use_last_params:
        def fn_opt(p):
            nonlocal last_par
            last_par = np.array(p, dtype=np.float64)       # par + 0: a copy
            return fn(p)
        fn_opt.rho = getattr(fn, "rho", None)
    else:
        fn_opt = fn
    # withCallingHandlers: record warnings raised by the optimizer, let them through
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _set_phase("optimizer")
        if optimizer == "bobyqa":
            from .minqa import bobyqa
            opt = bobyqa(par, fn_opt, lower, upper, control)
            opt["convergence"] = opt["ierr"]
        elif optimizer == "Nelder_Mead":
            from .optimizer import Nelder_Mead
            opt = Nelder_Mead(fn_opt, par, lower, upper, control)
            # "Nelder_Mead treats running out of iterations as 'convergence' (!?)"
            if opt["NM_result"] == 4:
                opt["convergence"] = 4
        elif optimizer == "nlminbwrap":
            from .nlminb import nlminbwrap
            opt = nlminbwrap(par, fn_opt, lower, upper, control)
        else:
            opt = nloptwrap(par, fn_opt, lower, upper, control)
    # the C3 warning is ours, not R's: keep it out of optinfo$warnings (Track Q:
    # influence()'s converged = no optinfo warnings, R's maxfun option for nloptwrap)
    curWarnings = [str(w.message) for w in caught
                   if not str(w.message).startswith("optCtrl: unknown NLopt option(s)")]
    for w in caught:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if (optconv := getConv(opt)) != 0:
        wmsg = f"convergence code {optconv} from {optimizer}"
        if getMsg(opt) is not None:
            wmsg = f"{wmsg}: {getMsg(opt)}"
        warnings.warn(wmsg)
        # R: `curWarnings <<- append(...)` assigns outside optwrap's frame, so this
        # message never reaches optinfo$warnings (notes, Finding); mirrored.
    singular = min(np.min(opt["par"] - lower), np.min(upper - opt["par"])) < getSingTol()
    derivs = None
    if force_calc_derivs or (calc_derivs and not singular):
        if verbose > 10:
            sys.stdout.write("computing derivatives\n")              # R cat()
        derivs = deriv12(fn, opt["par"], fx=opt.get("value"))   # nloptwrap has no $value
        if use_last_params and last_par is not None:
            fn(last_par)    # reset the devfun's state at the last evaluated value
    _set_phase("reset")
    if not use_last_params:
        fn(opt["par"])
    opt.update(optimizer=optimizer, control=control, warnings=curWarnings, derivs=derivs,
               last_par=last_par)
    return opt


# ---- optimizeLmer (modular.R:713-786), check.boundary (925-955) -------------

def check_boundary(rho: Rho, opt: dict, devfun, boundary_tol: float) -> dict:
    _set_phase("check_boundary")
    par0 = opt["par"].copy()
    lower = np.resize(np.asarray(rho.lower, float), par0.size)
    upper = (np.full(par0.size, np.inf) if rho.upper is None
             else np.resize(np.asarray(rho.upper, float), par0.size))
    dl, du = par0 - lower, upper - par0
    dpars = getattr(rho, "dpars", None)
    if dpars is not None:            # glmer nAGQ>0: only theta entries are bounded
        dl, du = dl[dpars], du[dpars]
    wl = np.flatnonzero((0 < dl) & (dl < boundary_tol))
    wu = np.flatnonzero((0 < du) & (du < boundary_tol))
    if wl.size > 0 or wu.size > 0:
        for i in wl:
            p = par0.copy(); p[i] = lower[i]
            if devfun(p) < opt["fval"]:
                par0[i] = p[i]
        for i in wu:
            p = par0.copy(); p[i] = upper[i]
            if devfun(p) < opt["fval"]:
                par0[i] = p[i]
        opt["par"] = par0
        opt["fval"] = devfun(par0)
    return opt


def optimizeLmer(devfun, optimizer="nloptwrap", restart_edge=True, boundary_tol=1e-5,
                 start=None, verbose=0, control: Mapping = {}, **kw) -> dict:
    verbose = int(verbose)                   # as.integer(verbose)
    rho: Rho = devfun.rho
    start = getStart(start, rho)
    lower, upper = rho.lower, rho.upper
    opt = optwrap(optimizer, devfun, start, lower=lower, upper=upper, control=control,
                  adj=False, verbose=verbose, **kw)
    _set_phase("restart_edge")
    if restart_edge:
        # lme4 2.1-0: the parameters the model state is left at (use.last.params: the last
        # evaluated ones, which may be on the boundary even when opt$par is not)
        par0 = opt.get("last_par")
        par0 = (opt["par"] if par0 is None else par0).copy()
        wl, wu = np.flatnonzero(par0 == lower), np.flatnonzero(par0 == upper)
        if wl.size > 0 or wu.size > 0:
            d0 = devfun(par0)
            btol = 1e-5
            bgrad = []
            for i, bval, bt in zip(np.r_[wl, wu], np.r_[lower[wl], upper[wu]],
                                   np.r_[np.full(wl.size, btol), np.full(wu.size, -btol)]):
                p = par0.copy()
                p[i] = bval + bt
                bgrad.append((devfun(p) - d0) / bt)
            devfun(par0)              # reset rho$pp$theta after tests
            if any(math.isnan(b) for b in bgrad):
                warnings.warn("some gradient components are NA near boundaries, skipping boundary check")
                return opt
            if any(b < 0 for b in bgrad):
                if verbose:
                    log.info("some theta parameters on the boundary, restarting")
                opt = optwrap(optimizer, devfun, opt["par"], lower=lower, upper=upper,
                              control=control, adj=False, verbose=verbose, **kw)
    if boundary_tol > 0:
        return check_boundary(rho, opt, devfun, boundary_tol)
    return opt


# ---- checkConv (checkConv.R) ------------------------------------------------------

_HELP = "\n  See ?lme4::convergence and ?lme4::troubleshooting."


def _doCheck(x) -> bool:
    return isinstance(x, str) and x != "ignore"


def _checkCtrlLevels(cstr: str, val, smallOK: bool = False) -> None:
    bvals = ["message", "warning", "stop", "ignore"]
    if smallOK:                       # outer(bvals, c("", "Small"), paste0), column-major
        bvals = bvals + [b + "Small" for b in bvals]
    if val is not None and val not in bvals:
        raise ValueError(f"invalid control level '{val}' in {cstr}: valid options are "
                         "{" + ",".join(f"'{b}'" for b in bvals) + "}")


def _signal(level: str, msg: str, cstr: str, message_ok: bool = False) -> None:
    # R's switch() has a "message" arm only for check.conv.singular; for grad/hess
    # "message" falls to stop("unknown check level") (verified in R, Track G)
    if level == "message" and message_ok:
        log.info(msg)                        # R message() (C4)
    elif level == "warning":
        warnings.warn(msg)
    elif level == "stop":
        raise RuntimeError(msg)
    else:
        raise ValueError(f"unknown check level for '{cstr}'")


def _chol_upper(H: np.ndarray) -> np.ndarray:
    return np.linalg.cholesky(H).T           # R chol(): upper R with H = R'R


def checkHess(H: np.ndarray, tol: float, hesstype: str = "") -> dict:
    res: dict = {"code": [], "messages": []}
    try:
        if not np.all(np.isfinite(H)):
            raise np.linalg.LinAlgError
        evd = np.linalg.eigvalsh(H)[::-1]
    except np.linalg.LinAlgError:
        return {"code": [-6], "messages": ["Problem with Hessian check (infinite or missing values?)"]}
    negative = int(np.sum(evd < -tol))
    if negative:
        return {"code": [-3], "messages": [
            f"Model failed to converge: degenerate {hesstype} Hessian with {negative} negative eigenvalues"
            + _HELP]}
    zero = int(np.sum(np.abs(evd) < tol))
    try:
        _chol_upper(H)
        chol_ok = True
    except np.linalg.LinAlgError:
        chol_ok = False
    if zero or not chol_ok:
        return {"code": [-4], "messages": [
            f"{hesstype} Hessian is numerically singular: parameters are not uniquely determined"]}
    res["cond.H"] = evd.max() / evd.min()
    if evd.max() * tol > 1:
        res["code"].append(2)
        res["messages"].append("Model is nearly unidentifiable: very large eigenvalue\n - Rescale variables?")
    if evd.min() / evd.max() < tol:
        res["code"].append(3)
        res["messages"].append("Model is nearly unidentifiable: large eigenvalue ratio\n - Rescale variables?")
    if not res["code"]:
        res["code"] = [0]
    return res


def checkConv(derivs: Derivs | None, coefs, ctrl: LmerControl, lbound, ubound,
              nobs=None, ndim=None) -> Lme4Conv | None:
    res = Lme4Conv()
    coefs = np.asarray(coefs, dtype=np.float64)
    ccl = ctrl.check_conv_singular
    _checkCtrlLevels("check.conv.singular", cc := ccl["action"])
    is_singular = min(np.min(coefs - lbound), np.min(ubound - coefs)) < ccl["tol"]
    if _doCheck(cc) and is_singular:
        wstr = "boundary (singular) fit: see help('isSingular')"
        res.messages.append(wstr)
        _signal(cc, wstr, "check.conv.singular", message_ok=True)
    if is_singular:
        return res
    if (derivs is None or (nobs is not None and nobs > ctrl.check_conv_nobsmax)
            or (ndim is not None and ndim > ctrl.check_conv_nparmax)):
        return None
    if np.isnan(derivs.gradient).any():
        return Lme4Conv(messages=["Gradient contains NAs"], code=-5)
    ccl = ctrl.check_conv_grad
    _checkCtrlLevels("check.conv.grad", cc := ccl["action"])
    wstr = None
    if _doCheck(cc):
        try:
            scgrad = np.linalg.solve(_chol_upper(derivs.Hessian), derivs.gradient)
            bad = np.isnan(scgrad).any()
        except np.linalg.LinAlgError:
            bad = True
        if bad:
            wstr = "unable to evaluate scaled gradient"
            res.code = -1
        else:
            maxmingrad = np.max(np.minimum(np.abs(scgrad), np.abs(derivs.gradient)))
            if maxmingrad > ccl["tol"]:
                res.code = -1
                # R: which.max(maxmingrad) of a scalar is always 1
                wstr = (f"Model failed to converge with max|grad| = {maxmingrad:g} "
                        f"(tol = {ccl['tol']:g}, component 1){_HELP}")
        if wstr is not None:
            res.messages = [wstr]
            _signal(cc, wstr, "check.conv.grad")
        if ccl.get("relTol") is not None:
            mrg = np.max(np.abs(derivs.gradient / coefs))
            if mrg > ccl["relTol"]:
                res.code = -2
                wstr = (f"Model failed to converge with max|relative grad| = {mrg:g} "
                        f"(tol = {ccl['relTol']:g}){_HELP}")
                res.messages = [wstr]
                _signal(cc, wstr, "check.conv.grad")
    ccl = ctrl.check_conv_hess
    _checkCtrlLevels("check.conv.hess", cc := ccl["action"])
    if _doCheck(cc):
        # (GLMM beta-Hessian branch: length(coefs) > ntheta never holds for lmer)
        rh = checkHess(derivs.Hessian, ccl["tol"])
        if any(c != 0 for c in rh["code"]):
            res.code = rh["code"]
            res.messages = res.messages + rh["messages"]
            _signal(cc, ";".join(rh["messages"]), "check.conv.hess")
    return res


# ---- mkMerMod (utilities.R:479-574), lmer (lmer.R:5-86) ------------------------

def devCrit(object: LmerMod, REML: bool | None = None) -> float:
    """lmer.R:760 ``devCrit``: R's ``deviance(m, REML=)``; ``logLik(m, REML=)``
    is ``-devCrit(m, REML)/2``."""
    cmp, dims = object.devcomp.cmp, object.devcomp.dims
    if REML is True and (dims.get("GLMM") or dims.get("NLMM")):     # isTRUE(REML) && !isLMM
        raise ValueError("can't compute REML deviance for a non-LMM")
    if REML is None:
        REML = object.REML
    if REML != object.REML:
        # ldW <- sum(log(weights(object, method = "prior"))): weights() pads na.exclude
        # rows with NA, so R's result is NA then (checked in R, Track K); R's log, LDOUBLE sum
        from .rformula import _r_log, napredict
        ldW = _r_sum([_r_log(v) for v in napredict(object.na_action, object.resp.resp.weights)])
    if REML:
        if object.REML:
            return cmp["REML"]
        lnum = math.log(2 * math.pi * cmp["pwrss"])      # adjust ML results to REML
        n = dims["n"]
        nmp = n - len(object.fixef)
        return -ldW + cmp["ldL2"] + cmp["ldRX2"] + nmp * (1 + lnum - math.log(nmp))
    if not object.REML:
        return cmp["dev"]
    n = dims["n"]                                          # adjust REML results to ML
    lnum = math.log(2 * math.pi * cmp["pwrss"])
    return -ldW + cmp["ldL2"] + n * (1 + lnum - math.log(n))


def REMLcrit(object: LmerMod) -> float:
    """lmer.R:745."""
    return devCrit(object, REML=True)


def mkMerMod(rho: Rho, opt: dict, lf: LFormula, lme4conv) -> LmerMod:
    """The parts of mkMerMod + accessor methods (fixef, sigma.merMod, logLik /
    devCrit) that LmerMod carries, for an lmerResp fit (ML or REML)."""
    pp, resp = rho.ppPtr, rho.respPtr
    n, p = rho.pp.V.shape
    reml = int(rho.resp.REML[0])       # resp$REML: p for REML, 0 for ML
    dims = {"N": rho.pp.X.shape[0], "n": n, "p": p, "nmp": n - p, "q": rho.pp.Zt.shape[0],
            "nth": len(rho.pp.theta), "useSc": 1, "reTrms": len(lf.reTrms.cnms), "spFe": 0,
            "REML": reml, "GLMM": 0, "NLMM": 0, "npar": len(lf.reTrms.lower),
            # lme4 2.1-0: glmerControl's dispProfile/maxPhiIter/qEff, NA for lmer (TD2: nan)
            "dispProfile": math.nan, "maxPhiIter": math.nan, "qEff": math.nan}
    sqrLenU = pp.sqrL(1.0)
    wrss = resp.wrss()
    pwrss = wrss + sqrLenU
    beta = pp.beta(1.0)
    sigmaML = pwrss / n
    nan = math.nan                     # R NA_real_ (Track D notes, TD2)
    cmp = {"ldL2": pp.ldL2(), "ldRX2": pp.ldRX2(), "wrss": wrss, "ussq": sqrLenU,
           "pwrss": pwrss, "drsum": nan, "REML": opt["fval"] if reml != 0 else nan,
           "dev": nan if reml != 0 else opt["fval"], "sigmaML": math.sqrt(sigmaML),
           "sigmaREML": math.sqrt(sigmaML * (dims["n"] / dims["nmp"]))}
    optinfo = OptInfo(optimizer=opt["optimizer"], control=opt["control"], derivs=opt["derivs"],
                      conv=OptConv(opt=getConv(opt), lme4=lme4conv),
                      feval=opt.get("feval"), message=getMsg(opt), warnings=opt["warnings"],
                      val=opt["par"])
    fixef = dict(zip(lf.X_colnames, beta.tolist()))
    # fixef.merMod: a rescaled X (check.scaleX *rescale) is unscaled: beta / sd (no
    # "scaled:center" there, so R's intercept shift is sum(numeric(0)) = 0), Track K
    for k, sd in (getattr(lf, "X_scale", None) or {}).items():
        fixef[k] = fixef[k] / sd
    m = LmerMod(fixef=fixef, theta=rho.pp.theta.copy(),
                sigma=cmp["sigmaREML" if reml else "sigmaML"],   # sigma.merMod
                logLik=nan, devcomp=Devcomp(cmp, dims), optinfo=optinfo, REML=bool(reml),
                # Track E (accessors)
                cnms=lf.reTrms.cnms, flist=lf.reTrms.flist, b=pp.b(1.0),
                y=rho.resp.y.copy(), mu=rho.resp.mu.copy(),
                pp=pp, resp=resp, lf=lf,           # Track H
                reCovs=upReCovs(lf.reTrms.reCovs, rho.pp.theta),   # Track J
                na_action=lf.na_action, row_names=lf.row_names)   # Track K
    m.logLik = -devCrit(m) / 2         # logLik.merMod, REML = isREML(m)
    return m


def lmer(formula: str, data: Mapping[str, Any], REML: bool = True,
         control: LmerControl | None = None, start=None, verbose: int = 0,
         contrasts: Mapping[str, Any] | None = None, subset=None, weights=None,
         na_action: str = "na.omit", offset=None) -> LmerMod:
    """R ``lmer(formula, data, REML, control, start, verbose, subset, weights,
    na.action, offset, contrasts)`` (D10; ``contrasts``: variable -> contr.* name or
    matrix, R's named list, Track I; ``subset``/``weights``/``na_action``/``offset``
    as ``lFormula``, Track K)."""
    control = control or lmerControl()
    lmod = lFormula(formula, data, REML=REML, contrasts=contrasts, subset=subset,
                    weights=weights, na_action=na_action, offset=offset, control=control)
    devfun = mkLmerDevfun(lmod, start=start)
    rho: Rho = devfun.rho
    nobs = lmod.X.shape[0]               # nrow(lmod$fr)
    npar = len(rho.lower)
    calc_derivs = (control.calc_derivs if control.calc_derivs is not None else
                   (nobs < control.check_conv_nobsmax and npar < control.check_conv_nparmax))
    if control.optimizer == "none":
        raise ValueError('deprecated use of optimizer=="none"; use NULL instead')
    if control.optimizer is None:        # R: length(control$optimizer) == 0 (Track P)
        s = getStart(start, rho)
        opt = {"par": s, "fval": devfun(s), "conv": 1000, "message": "no optimization",
               "optimizer": None, "control": None, "warnings": None, "derivs": None}
    else:
        opt = optimizeLmer(devfun, optimizer=control.optimizer, restart_edge=control.restart_edge,
                           boundary_tol=control.boundary_tol, control=control.optCtrl,
                           verbose=verbose, start=start, calc_derivs=calc_derivs,
                           force_calc_derivs=bool(control.calc_derivs),
                           use_last_params=control.use_last_params)
    cc = checkConv(opt["derivs"], opt["par"], ctrl=control, lbound=rho.lower,
                   ubound=rho.upper, nobs=nobs, ndim=npar)
    m = mkMerMod(rho, opt, lmod, lme4conv=cc)
    from .inference import _model_frame   # Track H (lazy: inference imports driver)
    from .rformula import _extra, _take
    # m@frame: the frame's rows (subset, na.action) + R's extras (weights), (offset)
    frame = {k: _take(v, lmod.rows) for k, v in _model_frame(formula, data).items()}
    if weights is not None:
        frame["(weights)"] = lmod.weights
    if offset is not None:
        frame["(offset)"] = _take(_extra(offset, data, "offset"), lmod.rows)
    m.frame, m.call = frame, {"formula": formula, "REML": REML}
    m.call["data"] = data                 # Track M: R's call$data (anova's same-data check)
    # explicit arguments, as R's call (update() re-calls lmer with them). Track K's
    # data arguments included at the K+M merge, so update() keeps them.
    m.call.update({k: v for k, v in (("control", control), ("contrasts", contrasts),
                                     ("subset", subset), ("weights", weights),
                                     ("offset", offset), ("start", start)) if v is not None})
    if verbose:
        m.call["verbose"] = verbose           # Track P
    if na_action != "na.omit":
        m.call["na_action"] = na_action
    return m
