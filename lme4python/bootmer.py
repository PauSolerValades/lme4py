"""Parametric bootstrap (Track O, WP-CI), ported from R: lme4 2.0-6 and boot 1.3-32.

Sources:
  lme4/R/bootMer.R        bootMer, print.bootWarnings, confint.bootMer
  lme4/R/error_factory.R  factory (per-run capture of messages, warnings, errors)
  boot 1.3-32 (R code)    boot.ci, perc.ci, basic.ci, norm.ci, norm.inter, const
R's RNG (lme4python.rrng), simulate (prediction.py, Track L) and refit
(compare.py, Track M) make the same seed give R's replicates bit for bit.
Findings and DESIGN choices (O*): docs/tracks/TRACK_O_NOTES.md.
"""
from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import rrng
from .driver import _r_mean, _r_var
from .rrng import qnorm


@dataclass
class BootMer:
    """R's ``bootMer`` result (class ``c("bootMer", "boot")``): ``t0`` = FUN(fit),
    ``t`` (nsim x k; failed runs nan), ``R`` = nsim, ``names`` = names(t0) (None if
    unnamed), ``seed`` = R's ``.Random.seed`` after the simulation, ``mle``, and
    R's attributes ``bootFail``, ``boot_fail_msgs``, ``boot_all_msgs`` (type ->
    {message: count}) (DESIGN O4)."""
    t0: np.ndarray
    t: np.ndarray
    R: int
    names: list[str] | None
    seed: np.ndarray
    mle: dict
    statistic: Callable
    bootFail: int = 0
    boot_fail_msgs: dict | None = None
    boot_all_msgs: dict = field(default_factory=dict)
    sim: str = "parametric"


def _as_numeric(v) -> tuple[np.ndarray, list[str] | None]:
    """FUN's value: a dict (R named vector) or a 1-d array-like of numbers."""
    if isinstance(v, dict):
        names, vals = [str(k) for k in v], list(v.values())
    else:
        names, vals = None, np.atleast_1d(v).tolist()
    a = np.asarray(vals)
    if a.ndim != 1 or a.dtype.kind not in "biuf":
        raise ValueError("bootMer currently only handles functions that return numeric vectors")
    return a.astype(np.float64), names


class _Factory(logging.Handler):
    """error_factory.R factory(): messages and warnings of one run recorded (and
    muffled), an error turns the result into ``errval``."""
    def __init__(self):
        super().__init__()
        self.msg: list[str] = []

    def emit(self, record):
        self.msg.append(record.getMessage())


def _run(f: Callable, errval: np.ndarray):
    h = _Factory()
    lg = logging.getLogger("lme4python")
    old = lg.handlers[:]
    lg.handlers = [h]
    err = None
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                res = f()
            except NotImplementedError:
                raise                         # a gap of the port, not an R error
            except Exception as e:            # R: tryCatch(error = ...) -> errval
                err, res = str(e), errval
    finally:
        lg.handlers = old
    return res, [m.strip() for m in h.msg], [str(x.message).strip() for x in w], err


def _table(xs: list[str]) -> dict[str, int]:
    """table(): counts by sorted message (shortcut: code-point order; R sorts in
    the locale's collation, which only matters for 2+ distinct messages)."""
    out: dict[str, int] = {}
    for x in sorted(xs):
        out[x] = out.get(x, 0) + 1
    return out


def bootMer(x, FUN: Callable, nsim: int = 1, seed=None, use_u: bool = False, re_form=None,
            type: str = "parametric", verbose: bool = False) -> BootMer:
    """R ``bootMer(x, FUN, nsim, seed, use.u, re.form, type)`` for an lmer or glmer fit,
    serial (parallel = "no", no progress bar). ``FUN(fit)`` returns a dict
    (named) or a 1-d array of numbers. ``re_form`` None = R's missing (then
    ``use_u`` applies)."""
    from .compare import refit
    from .inference import isLMM
    from .nlmm import check_nlmm
    from .prediction import simulate
    check_nlmm(x, "bootMer")
    if isinstance(nsim, bool) or int(nsim) != nsim or int(nsim) <= 0:
        raise ValueError("(nsim <- as.integer(nsim[1])) > 0 is not TRUE")
    nsim = int(nsim)
    if type != "parametric":
        raise NotImplementedError("type='semiparametric' not implemented")
    if verbose:
        raise NotImplementedError("verbose=TRUE not implemented")
    if seed is not None:
        rrng.set_seed(seed)
    elif rrng.get_random_seed() is None:
        rrng.runif(1)
    t0, names = _as_numeric(FUN(x))
    from .inference import getME
    mle = {"beta": np.asarray(getME(x, "beta"), dtype=np.float64), "theta": x.theta.copy()}
    if isLMM(x):
        mle["sigma"] = x.sigma
    # R: simulate(x, nsim, na.action = na.exclude, ...); refit() drops the NA rows again
    ss = simulate(x, nsim=nsim, re_form=re_form, na_action="na.exclude") if re_form is not None \
        else simulate(x, nsim=nsim, use_u=use_u, na_action="na.exclude")
    from .prediction import sim_list
    sims = [v for _, v in sim_list(ss)]                # ss[[i]] (Z1: binomial matrix columns)
    control = (x.call or {}).get("control")
    res, msgs = [], {"message": [], "warning": [], "error": []}
    errval = np.full(len(t0), np.nan)
    for i in range(nsim):
        r, m, w, e = _run(lambda: _as_numeric(FUN(refit(x, sims[i],
                                                         control=control)))[0], errval)
        if len(r) != len(t0):
            raise ValueError("FUN returned a vector of another length than FUN(x)")
        res.append(r)
        msgs["message"] += m
        msgs["warning"] += w
        msgs["error"] += [e] if e is not None else []
    all_msgs = {k: _table(v) for k, v in msgs.items()}
    numFail = sum(all_msgs["error"].values())
    if numFail > 0:
        warnings.warn(f"some bootstrap runs failed ({numFail}/{nsim})")
    return BootMer(t0=t0, t=np.array(res).reshape(nsim, len(t0)), R=nsim, names=names,
                   seed=rrng.get_random_seed(), mle=mle, statistic=FUN, bootFail=numFail,
                   boot_fail_msgs=all_msgs["error"] if numFail else None, boot_all_msgs=all_msgs)


def bootWarnings(b: BootMer, verbose: bool = False) -> str | None:
    """print.bootWarnings: the text R sends to message() (None: nothing)."""
    msgs = b.boot_all_msgs
    if not msgs or all(len(v) == 0 for v in msgs.values()):
        return None
    if verbose:
        raise NotImplementedError("print.bootWarnings(verbose=TRUE) not implemented")
    wstr = ["\n"]
    for i in ("message", "warning", "error"):
        m = sorted(msgs.get(i, {}).items(), key=lambda kv: kv[1])   # sort(table): stable
        if m:
            wstr.append(f"{sum(c for _, c in m)} {i}(s): {m[0][0]}")
            if len(m) > 1:
                wstr.append(" (and others)")
            wstr.append("\n")
    return "".join(wstr)


# ---- boot 1.3-32: boot.ci pieces ----------------------------------------------------

def norm_inter(t: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """boot:::norm.inter: interpolated order statistics (normal scale)."""
    t = t[np.isfinite(t)]
    R = len(t)
    rk = (R + 1) * alpha
    if not np.all((rk > 1) & (rk < R)):
        warnings.warn("extreme order statistics used as endpoints")
    k = np.trunc(rk).astype(np.int64)
    tstar = np.sort(t)
    out = np.arange(1, len(k) + 1, dtype=np.float64)
    for j in range(len(k)):
        if k[j] == rk[j]:
            out[j] = tstar[k[j] - 1]
        if k[j] == 0:
            out[j] = tstar[0]
        if k[j] == R:
            out[j] = tstar[R - 1]
        if not (k[j] == rk[j]) and k[j] != 0 and k[j] != R:
            temp1 = qnorm(float(alpha[j]))
            temp2 = qnorm(k[j] / (R + 1))
            temp3 = qnorm((k[j] + 1) / (R + 1))
            tk, tk1 = tstar[k[j] - 1], tstar[k[j]]
            out[j] = tk + (temp1 - temp2) / (temp3 - temp2) * (tk1 - tk)
    return out


def boot_ci(b: BootMer, index: int, conf: float, type: str) -> np.ndarray | None:
    """boot::boot.ci(b, conf, type, index)[[type]] limits (lower, upper) for one
    statistic (0-based ``index``); None when R returns NULL (all t equal)."""
    t = b.t[:, index]
    t0 = b.t0[index]
    tm = t[~np.isnan(t)]
    mt = _r_mean(tm) if len(tm) else math.nan
    eps = min(1e-08, mt / 1e+06)
    if np.all(np.abs(t[~np.isnan(t)] - mt) < eps) and not np.isnan(t).all():
        return None                       # R prints "All values of t are equal to ..."
    if type == "norm":
        tf = t[np.isfinite(t)]
        var_t0 = _r_var(tf)
        bias = _r_mean(tf) - t0
        merr = math.sqrt(var_t0) * qnorm((1 + conf) / 2)
        return np.array([t0 - bias - merr, t0 - bias + merr])
    t = t[np.isfinite(t)]
    if type == "perc":
        return norm_inter(t, np.array([(1 + -conf) / 2, (1 + conf) / 2]))
    if type == "basic":
        qq = norm_inter(t, np.array([(1 + conf) / 2, (1 + -conf) / 2]))
        return 2 * t0 - qq
    raise ValueError(f"unknown type {type!r}")


def confint_bootMer(b: BootMer, parm=None, level: float = 0.95, type: str = "perc"):
    """R ``confint(<bootMer>, parm, level, type = c("perc", "norm", "basic"))``."""
    from .confint import ConfInt, format_perc
    hits = [k for k in ("perc", "norm", "basic") if k.startswith(type)] if type else []
    if len(hits) != 1:
        raise ValueError("'arg' should be one of \u201cperc\u201d, \u201cnorm\u201d, \u201cbasic\u201d")
    type = hits[0]
    idx = list(range(len(b.t0))) if parm is None else list(parm)
    tab = np.array([v if (v := boot_ci(b, i, level, type)) is not None else np.full(2, np.nan)
                    for i in idx]).reshape(len(idx), 2)
    if len(idx) != len(b.t0):
        raise ValueError("length of 'dimnames' [1] not equal to array extent")
    a = (1 - level) / 2
    return ConfInt(tab, list(b.names) if b.names is not None else None,
                   format_perc(np.array([a, 1 - a]), 3))

