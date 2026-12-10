"""lme4 2.0-6 R/optimizer.R ``Nelder_Mead`` (Track P, WP-OPT): R's wrapper around
lme4's own C++ Nelder-Mead (src/core/optimizer.cpp via ``_capi.NelderMead``),
ported as R. The C++ prints its ``verbose`` lines to the process's stdout (R:
``Rcpp::Rcout``), so Python's ``sys.stdout`` is flushed before each call."""
from __future__ import annotations

import math
import sys
import warnings
from typing import Callable, Mapping

import numpy as np

from ._capi import NelderMead

_DOUBLE_XMAX = 1.7976931348623157e308          # .Machine$double.xmax
_NM_DEFAULTS = {"iprint": 0, "maxfun": 10000, "FtolAbs": 1e-5, "FtolRel": 1e-15,
                "XtolRel": 1e-7, "MinfMax": -_DOUBLE_XMAX, "warnOnly": False}
_MSGVEC = ["nm_forced",                                                  # -3
           "cannot generate a feasible simplex",                         # -2
           "initial x is not feasible",                                  # -1
           "active",                                                     # 0
           "objective function went below allowed minimum",              # 1
           "objective function values converged to within tolerance",    # 2
           "parameter values converged to within tolerance"]             # 3


def Nelder_Mead(fn: Callable, par, lower=None, upper=None, control: Mapping | None = None) -> dict:
    """R ``Nelder_Mead(fn, par, lower, upper, control)``; returns R's list: fval,
    par, convergence, NM.result (key ``NM_result``), message, control, feval.
    shortcut: control names match exactly (R's do.call also matches partial names
    such as ``maxf``); upgrade if a caller relies on partial matching."""
    par = np.array(par, dtype=np.float64).ravel()
    n = par.size
    lower = np.full(n, -math.inf) if lower is None else lower
    upper = np.full(n, math.inf) if upper is None else upper
    control = dict(control or {})
    xst = control.get("xst")
    xst = np.full(n, 0.02) if xst is None else xst
    xt = control.get("xt")
    xt = np.asarray(xst, dtype=np.float64) * 5e-4 if xt is None else xt
    control.pop("xst", None)
    control.pop("xt", None)
    verbose = control.pop("verbose", None)
    if verbose is None:
        verbose = 0
    if control.get("iprint") is None:
        # switch(as.character(min(as.numeric(verbose), 3L)), "0"=0, "1"=20, "2"=10, "3"=1):
        # no arm (e.g. 1.5, -1) gives NULL, i.e. control$iprint stays unset
        v = min(float(verbose), 3.0)
        control.pop("iprint", None)
        if v in (0.0, 1.0, 2.0, 3.0):
            control["iprint"] = {0.0: 0, 1.0: 20, 2.0: 10, 3.0: 1}[v]
    lower = np.array(lower, dtype=np.float64).ravel()
    upper = np.array(upper, dtype=np.float64).ravel()
    xst = np.array(xst, dtype=np.float64).ravel()
    xt = np.array(xt, dtype=np.float64).ravel()
    if not callable(fn):
        raise ValueError("is.function(fn) is not TRUE")
    for ok, what in ((n == lower.size, "(n <- length(par <- as.numeric(par))) == length(lower <- as.numeric(lower))"),
                     (upper.size == n, "length(upper <- as.numeric(upper)) == n"),
                     (xst.size == n, "length(xst <- as.numeric(xst)) == n"),
                     (np.all(xst != 0), "all(xst != 0)"),
                     (xt.size == n, "length(xt <- as.numeric(xt)) == n")):
        if not ok:
            raise ValueError(f"{what} is not TRUE")
    nM = NelderMead(lower=lower, upper=upper, x0=par, xst=xst, xt=xt)
    unused = [k for k in control if k not in _NM_DEFAULTS]
    if unused:
        warnings.warn("unused control arguments ignored")
    cc = {k: (control[k] if k in control else d) for k, d in _NM_DEFAULTS.items()}
    nM.setFtolAbs(cc["FtolAbs"])          # sets ftol_rel (upstream external.cpp)
    nM.setFtolRel(cc["FtolRel"])
    nM.setIprint(cc["iprint"])
    nM.setMaxeval(cc["maxfun"])
    nM.setMinfMax(cc["MinfMax"])
    it = 0
    printing = int(cc["iprint"]) != 0
    while True:
        it += 1
        f = fn(nM.xeval())
        if printing:
            sys.stdout.flush()            # keep Python's and the C++ lines in order
        nMres = nM.newf(f)
        if nMres != 0:
            break
    cmsg = "reached max evaluations"
    if nMres == -4:
        # R: cmsg <- warning(sprintf(...)): the warning's message is also cmsg
        cmsg = "failure to converge in %d evaluations" % int(cc["maxfun"])
        warnings.warn(cmsg)
        nMres = 4
    msgvec = _MSGVEC + [cmsg]
    if nMres < 0:
        if cc["warnOnly"]:
            warnings.warn(msgvec[nMres + 3])
        else:
            raise RuntimeError(msgvec[nMres + 3])
    return {"fval": nM.value(), "par": nM.xpos(), "convergence": min(0, nMres),
            "NM_result": nMres, "message": msgvec[nMres + 3],
            "control": {**cc, "xst": xst, "xt": xt}, "feval": it}
