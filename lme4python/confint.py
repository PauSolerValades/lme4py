"""Confidence intervals (Track O, WP-CI), ported from R: lme4 2.0-6.

Sources (lme4 2.0-6 tarball):
  R/profile.R   profnames (1-15), get.which (432-460), format.perc (715-720),
                confint.merMod (812-889)
Findings and DESIGN choices (O*): docs/tracks/TRACK_O_NOTES.md.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from . import rformat
from .driver import log
from .rrng import qnorm


@dataclass
class ConfInt:
    """R's ``confint()`` matrix: ``values`` (k x 2 ndarray, R ``NA`` -> nan) with
    dimnames ``rownames`` (parameter names) and ``colnames`` (``"2.5 %"``,
    ``"97.5 %"``) (DESIGN O1)."""
    values: np.ndarray
    rownames: list[str]
    colnames: list[str]


def getParLength(m) -> int:
    """covariance.R getParLength(merMod): the number of covariance parameters."""
    return sum(len(rc.par) for rc in m.reCovs)


def profnames(m, signames: bool = True, useSc: bool = True) -> list[str]:
    """profile.R profnames: ``.sig01, .sig02, ...`` (+ ``.sigma``)."""
    if not signames:
        raise NotImplementedError("signames=False (sd_/cor_ names) not implemented")
    res = [f".sig{i:02d}" for i in range(1, getParLength(m) + 1)]
    return res + [".sigma"] if useSc else res


def _deparse_chr(x: list[str]) -> str:
    q = [f'"{s}"' for s in x]
    return q[0] if len(q) == 1 else "c(" + ", ".join(q) + ")"


def get_which(which, nvp: int, nptot: int, parnames: list[str]) -> list[int]:
    """profile.R get.which: parameter names (or ``"theta_"``/``"beta_"``) -> 0-based
    positions in ``parnames``. Integer positions are not accepted (R's are
    1-based; DESIGN O2, as ESCALATIONS E2)."""
    if which is None:
        return list(range(nptot))
    wh = [which] if isinstance(which, str) else list(which)
    if not all(isinstance(w, str) for w in wh):
        raise TypeError("parm/which: give parameter names (or 'theta_' / 'beta_'); integer "
                        "positions are not accepted (R's are 1-based), e.g. "
                        f"parm=[{', '.join(repr(p) for p in parnames[:2])}]")
    wi: list[int] = []
    if "theta_" in wh:
        wi = list(range(nvp))
        wh = [w for w in wh if w != "theta_"]
    if "beta_" in wh and nptot > nvp:
        wi = wi + list(range(nvp, nptot))
        wh = [w for w in wh if w != "beta_"]
    j = [k for k, p in enumerate(parnames) if p in wh]
    if j:
        wi = sorted(set(wi) | set(j))
    if not wi:
        warnings.warn(f"Nothing selected by 'which={_deparse_chr([which] if isinstance(which, str) else list(which))}'")
    return wi


def format_perc(a, digits: int = 3) -> list[str]:
    """profile.R format.perc: ``paste(format(100 * a, trim = TRUE, scientific =
    FALSE, digits = digits), "%")``."""
    x = 100 * np.asarray(a, dtype=np.float64)
    w, d, e = rformat.formatReal(x, digits, scipen=100)     # scientific = FALSE
    return [rformat.encodeReal(v, w, d, e).strip() + " %" for v in x]


def confint(m, parm=None, level: float = 0.95, method: str = "profile", zeta=None,
            nsim: int = 500, boot_type: str = "perc", FUN=None, quiet: bool = False,
            signames: bool = True, boot_scale: str = "sdcor", **kw) -> ConfInt:
    """R ``confint(m, parm, level, method = c("profile", "Wald", "boot"), ...)``
    (confint.merMod). ``parm``: names, ``"theta_"`` or ``"beta_"`` (DESIGN O2)."""
    from .lmlist import LmList4                     # Track Z2: confint.lmList4
    if isinstance(m, LmList4):
        from .lmlist import confint as confint_lmList
        return confint_lmList(m, level=level, pool=kw.get("pool"))
    from .inference import vcov
    methods = ("profile", "Wald", "boot")
    hits = [k for k in methods if k.startswith(method)] if method else []
    if len(hits) != 1:                                 # match.arg
        raise ValueError("'arg' should be one of " + ", ".join(f"\u201c{k}\u201d" for k in methods))
    method = hits[0].lower()
    useSc = bool(m.devcomp.dims["useSc"])
    vn = profnames(m, signames, useSc=useSc)
    an = vn + list(m.fixef)
    custom = method == "boot" and FUN is not None      # R: custom FUN, names not expanded
    idx = (list(range(len(an))) if parm is None or custom
           else get_which(parm, len(vn), len(an), an))
    if method == "wald":
        a = (1 - level) / 2
        a = np.array([a, 1 - a])
        cn = format_perc(a, 3)
        q = np.array([qnorm(float(v)) for v in a])
        cf = np.array(list(m.fixef.values()))
        ses = np.sqrt(np.diag(vcov(m)))
        ci = np.vstack([np.full((len(vn), 2), np.nan), cf[:, None] + np.outer(ses, q)])
        return ConfInt(ci[idx], [an[i] for i in idx], cn)
    if method == "profile":
        from .profiling import profile
        if not quiet:
            log.info("Computing profile confidence intervals ...")
        pr = profile(m, which=[an[i] for i in idx], signames=signames, **kw)
        return confint_profile(pr, level=level, zeta=zeta)
    # method == "boot"
    from .bootmer import bootMer, bootWarnings, confint_bootMer
    if boot_scale != "sdcor":
        raise NotImplementedError("boot_scale='vcov' (variance scale) not implemented")
    if not quiet and FUN is None:
        log.info("Computing bootstrap confidence intervals ...")
    if FUN is None:
        from .profiling import convParToProfPar

        def FUN(x):
            from .glmer import hasNoScale                # Track Z1: GLMM without scale
            useSc = not (getattr(x, "GLMM", False) and hasNoScale(x.family.family))
            ss = convParToProfPar(x.optinfo.val, x.reCovs, "sdcor", sc=x.sigma if useSc else None)
            return {**dict(zip(vn, ss.tolist())), **x.fixef}
    bb = bootMer(m, FUN=FUN, nsim=nsim, **kw)
    if np.all(np.isnan(bb.t)):
        raise RuntimeError("*all* bootstrap runs failed!")
    if (w := bootWarnings(bb)) is not None:
        log.info(w)
    citab = confint_bootMer(bb, level=level, type=boot_type)
    if parm is None:
        return citab
    if custom:
        rows = [parm] if isinstance(parm, str) else list(parm)
        idx = [citab.rownames.index(r) for r in rows]
    return ConfInt(citab.values[idx], [citab.rownames[i] for i in idx], citab.colnames)


def _approx(x: np.ndarray, y: np.ndarray, v: float) -> float:
    """approxfun(x, y)(v) (linear, rule = 1) for distinct x: R's approx1 formula."""
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    if math.isnan(v) or v < x[0] or v > x[-1]:
        return math.nan
    i, j = 0, len(x) - 1
    while i < j - 1:
        ij = (i + j) // 2
        if v < x[ij]:
            j = ij
        else:
            i = ij
    if v == x[j]:
        return float(y[j])
    if v == x[i]:
        return float(y[i])
    return float(y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i])))


def confint_profile(pr, parm=None, level: float = 0.95, zeta=None,
                    non_mono_tol: float = 1e-2) -> ConfInt:
    """R ``confint(<profile>, parm, level, zeta)`` (confint.thpr): the backward
    spline at -/+ qnorm((1 - level)/2); NA (outside the profile) becomes the
    parameter's bound (``pr.lower``/``pr.upper``: the first profiled parameters, looked
    up by the parameter's position in ``names(backward)``, lme4 2.1-0)."""
    from .splines import predict
    bak = pr.backward
    bnms = list(bak)
    lower, upper = pr.lower, pr.upper
    if parm is None:
        parm = bnms
    elif isinstance(parm, str):
        if parm in ("theta_", "beta_"):
            sig = [b for b in bnms if b.startswith(("sd_", "cor_", ".sig")) or b.endswith("sigma")]
            parm = sig if parm == "theta_" else [b for b in bnms if b not in sig]
        else:
            parm = [parm] if parm in bnms else []
    else:
        parm = [b for b in parm if b in bnms]               # intersect(parm, bnms)
    if zeta is None:
        a = (1 - level) / 2
        a = np.array([a, 1 - a])
        zeta = np.array([qnorm(float(v)) for v in a])
        cn = format_perc(a, 3)
    else:
        zeta = np.asarray(zeta, dtype=np.float64)
        cn = None
    ci = np.full((len(parm), 2), np.nan)
    for i, nm in enumerate(parm):
        badprof = False
        p = np.full(2, np.nan)
        b = bak[nm]
        if not isinstance(b, Exception):
            p = predict(b, zeta)
        else:
            rows = [k for k, q in enumerate(pr.par) if q == nm]
            x, z = pr.columns[nm][rows], pr.columns[".zeta"][rows]
            if np.all(np.isnan(z)):
                badprof = True
                warnings.warn(f"bad profile for {nm}")
            elif np.nanmin(np.diff(z) < -non_mono_tol):
                badprof = True
                warnings.warn(f"non-monotonic profile for {nm}")
            else:
                warnings.warn(f"bad spline fit for {nm}: falling back to linear interpolation")
                p = np.array([_approx(z, x, float(v)) for v in zeta])
        if not badprof:   # lme4 2.1-0: bounds looked up by name (position in names(bak))
            j = bnms.index(nm)
            if math.isnan(p[0]):
                p[0] = lower[j] if j < len(lower) else math.nan
            if math.isnan(p[1]):
                p[1] = upper[j] if j < len(upper) else math.nan
        ci[i] = p
    return ConfInt(ci, parm, cn)
