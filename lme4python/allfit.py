"""lme4 2.0-6 R/allFit.R (Track P, WP-OPT): ``allFit`` (refit a model with every
available optimizer), ``summary.allFit`` and ``print.allFit``, ported as R.

Available optimizers (DESIGN P3): R drops ``nmkbw``/``optimx`` when dfoptim/optimx
are not installed (they are not, in the oracle's R); we never have them, and
``nlminbwrap`` (R's PORT ``nlminb``) is not ported yet (Track P notes), so it is
dropped the same way. The rest of R's default table runs: bobyqa, Nelder_Mead,
nloptwrap with NLOPT_LN_NELDERMEAD and NLOPT_LN_BOBYQA."""
from __future__ import annotations

import dataclasses
import math
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .driver import LmerMod, _r_var, lmerControl

# meth.tab.0 (optimizer, method), R's order
METH_TAB_0 = [("bobyqa", ""), ("Nelder_Mead", ""), ("nlminbwrap", ""), ("nmkbw", ""),
              ("optimx", "L-BFGS-B"), ("nloptwrap", "NLOPT_LN_NELDERMEAD"),
              ("nloptwrap", "NLOPT_LN_BOBYQA")]
UNAVAILABLE = ("nmkbw", "optimx")   # nlminbwrap: ported by Track S   # R: requireNamespace(...) fails
OPT_CTRLS = {"bobyqa": ["npt", "rhobeg", "rhoend", "iprint", "maxfun"],
             "Nelder_Mead": ["iprint", "maxfun", "FtolAbs", "FtolRel", "XtolRel", "MinfMax",
                             "xst", "xt", "verbose", "warnOnly"],
             "nlminbwrap": ["eval.max", "iter.max", "trace", "abs.tol", "rel.tol", "x.tol",
                            "xf.tol", "step.min", "step.max", "sing.tol", "scale.init", "diff.g"],
             "optimx": ["trace", "fnscale", "parscale", "ndeps", "maxit", "abstol", "reltol",
                        "method"],
             "nloptwrap": ["minf_max", "ftol_rel", "ftol_abs", "xtol_rel", "xtol_abs", "maxeval",
                           "maxtime", "algorithm"],
             "nmkbw": ["tol", "maxfeval", "regsimp", "maximize", "restarts.max", "trace"]}
MAXFUN_ARG = {"bobyqa": "maxfun", "Nelder_Mead": "maxfun", "nlminbwrap": "eval.max",
              "optimx": "maxit", "nloptwrap": "maxeval", "nmkbw": "maxfeval"}


@dataclass
class AllFit:
    """R's ``allFit`` object: a named list of fits (an ``LmerMod`` or, R's
    ``catch.errs``, the exception), with R's attributes ``fit`` (the original
    model), per-fit ``optCtrl`` and ``time`` (seconds, R ``system.time``)."""
    fits: dict[str, Any]
    fit: LmerMod
    optCtrl: dict[str, dict] = field(default_factory=dict)
    time: dict[str, float] = field(default_factory=dict)


def allFit(object: LmerMod, meth_tab=None, verbose: bool = True, show_meth_tab: bool = False,
           maxfun: float = 1e5, catch_errs: bool = True, start_from_mle: bool = True):
    """R ``allFit(object, meth.tab, verbose, show.meth.tab, maxfun, catch.errs,
    start_from_mle)``; ``parallel`` is not ported (R's default "no")."""
    from .compare import update
    meth_tab = list(METH_TAB_0 if meth_tab is None else meth_tab)
    meth_tab = [r for r in meth_tab if r[0] not in UNAVAILABLE]
    if show_meth_tab:
        return meth_tab
    if not meth_tab:
        raise ValueError("dm[1] >= 1 is not TRUE")
    fit_names = [f"{o}.{m}" if m else o for o, m in meth_tab]   # gsub("\\.$", "", ...)
    res = AllFit(fits={}, fit=object)
    for name, (optimizer, method) in zip(fit_names, meth_tab):
        if verbose:
            sys.stdout.write(f"{name} : ")                         # cat(fit.names[i], ": ")
        ctrl = object.call.get("control")
        cc = dict(ctrl.optCtrl) if ctrl is not None else {}       # mkOptCtrl
        cc[MAXFUN_ARG[optimizer]] = maxfun
        if optimizer == "nloptwrap":
            cc["algorithm"] = method
        elif optimizer == "optimx":
            cc["method"] = method
        cc = {k: v for k, v in cc.items() if k in OPT_CTRLS[optimizer]}   # sanitize
        ctrl = (lmerControl(optimizer=optimizer, optCtrl=cc) if ctrl is None
                else dataclasses.replace(ctrl, optimizer=optimizer, optCtrl=cc))
        kw = {"control": ctrl}
        if start_from_mle:
            kw["start"] = object.theta.copy()                     # getME(object, "theta")
        t0 = time.process_time()
        if catch_errs:
            try:
                rr = update(object, **kw)
            except Exception as e:                                # tryCatch(error = e)
                rr = e
        else:
            rr = update(object, **kw)
        res.time[name] = time.process_time() - t0
        res.optCtrl[name] = cc
        res.fits[name] = rr
        if verbose:
            sys.stdout.write("[failed]\n" if isinstance(rr, Exception) else "[OK]\n")
    return res


def _vc_names(m: LmerMod) -> list[str]:
    """``unlist(rbind(vcomp, ccomp))`` of getVCNames(m) (covariance.R): per term,
    its variance names then its covariance names; "sigma" added if sigma != 1."""
    from .inference import _par_names_1
    out: list = []
    for rc, (g, cn) in zip(m.reCovs, m.cnms):
        nms = _par_names_1(rc, g, list(cn))
        nc = len(cn)
        if rc.kind == "us":
            ii = list(np.cumsum([1] * (nc > 0) + list(range(nc, 1, -1))) - 1)
            vc, cc = [nms[i] for i in ii], [x for i, x in enumerate(nms) if i not in ii]
        elif rc.kind == "diag" or nc <= 1:
            vc, cc = nms, []
        else:                                       # cs, ar1: nms[seq_len(nc)], nms[nc + 1]
            vc = [nms[i] if i < len(nms) else None for i in range(nc)]
            cc = [nms[nc] if nc < len(nms) else None]
        out += vc + cc
    return out + (["sigma"] if m.sigma != 1 else [])


@dataclass
class SummaryAllFit:
    """R ``summary.allFit``: per successful fit (rows, ``fit_names``): ``fixef``,
    ``sdcor``, ``theta`` (matrices with ``*_names`` columns), ``llik``, ``feval``,
    ``times`` (dicts), ``msgs`` (convergence messages); ``which_OK`` for all fits."""
    which_OK: dict[str, bool]
    msgs: dict[str, list[str]]
    fit_names: list[str]
    fixef: np.ndarray
    fixef_names: list[str]
    llik: dict[str, float]
    sdcor: np.ndarray
    sdcor_names: list[str]
    theta: np.ndarray
    theta_names: list[str]
    times: dict[str, float]
    feval: dict[str, float]


def summary_allFit(object: AllFit) -> SummaryAllFit:
    from .accessors import VarCorr
    from .inference import _theta_names, logLik
    which_OK = {k: not isinstance(v, Exception) for k, v in object.fits.items()}
    ok = {k: v for k, v in object.fits.items() if which_OK[k]}
    names = list(ok)
    first = ok[names[0]]
    sdcor = np.array([VarCorr(v).as_data_frame()["sdcor"] for v in ok.values()])
    if len(_vc_names(first)) != sdcor.shape[1]:        # colnames(sdcor) <- cnm (diag(): R stops)
        raise ValueError("length of 'dimnames' [2] not equal to array extent")
    return SummaryAllFit(
        which_OK=which_OK,
        msgs={k: (v.optinfo.conv.lme4.messages if v.optinfo.conv.lme4 is not None else None)
              for k, v in ok.items()},
        fit_names=names,
        fixef=np.array([list(v.fixef.values()) for v in ok.values()]),
        fixef_names=list(first.fixef),
        llik={k: float(logLik(v)) for k, v in ok.items()},
        sdcor=sdcor,
        sdcor_names=_vc_names(first),
        theta=np.array([v.theta for v in ok.values()]),
        theta_names=_theta_names(first),
        times={k: object.time[k] for k in names},
        feval={k: (math.nan if v.optinfo.feval is None else float(v.optinfo.feval))
               for k, v in ok.items()})


def _signif(x: float, digits: int) -> float:
    """R ``signif`` (nmath fprec.c), finite non-extreme x."""
    from .rformat import _pow_di
    if math.isnan(x) or not math.isfinite(x) or x == 0:
        return x
    dig = max(1, min(int(round(digits)), 22))
    sgn = 1.0
    if x < 0:
        sgn, x = -1.0, -x
    l10 = math.log10(x)
    e10 = int(dig - 1 - math.floor(l10))
    if not abs(l10) < 308 - 2:
        raise NotImplementedError("signif of an extreme value")
    p10 = 1.0
    if e10 > 308:
        p10, e10 = _pow_di(10.0, e10 - 308), 308
    if e10 > 0:
        pow10 = _pow_di(10.0, e10)
        return sgn * (float(round((x * pow10) * p10)) / pow10) / p10
    pow10 = _pow_di(10.0, -e10)
    return sgn * (float(round(x / pow10)) * pow10)


def _strwrap(s: str, width: int) -> list[str]:
    """R ``strwrap(s, width)`` for one paragraph of single-space separated words."""
    words = s.split(" ")
    out, i = [], 0
    while i < len(words):
        k, ln = 0, 0
        while i + k < len(words) and ln + len(words[i + k]) + 1 <= width:
            ln += len(words[i + k]) + 1
            k += 1
        k = max(k, 1)
        out.append(" ".join(words[i:i + k]))
        i += k
    return out


def print_allFit(x: AllFit, width: int = 80) -> str:
    """R ``print.allFit`` text, except the ``data:`` line (the data's R name is
    unknowable here; as DESIGN H6)."""
    from .inference import formula, logLik
    from .rformat import cat_num

    def ss(s: str) -> str:            # strwrap() pieces, then cat(sep = "") joins them
        if len(s) > width:
            return "".join(_strwrap(s[:width - 3] + "...", int(0.9 * 80)))
        return s
    out = "original model:\n" + ss(formula(x.fit)) + " \n"
    out += f"optimizers ({len(x.fits)}): " + ss(", ".join(x.fits)) + "\n"
    bad = [k for k, v in x.fits.items() if isinstance(v, Exception)]
    if bad:
        out += f"{len(bad)} optimizer(s) failed\n"
    out += "differences in negative log-likelihoods:\n"
    nll = np.array([-float(logLik(v)) for k, v in x.fits.items() if k not in bad])
    mx = max(nll - min(nll))
    sd = math.sqrt(_r_var(nll))
    out += f"max= {cat_num(_signif(mx, 3))} ; std dev= {cat_num(_signif(sd, 3))} \n"
    return out
