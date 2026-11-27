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
    from .inference import vcov
    methods = ("profile", "Wald", "boot")
    hits = [k for k in methods if k.startswith(method)] if method else []
    if len(hits) != 1:                                 # match.arg
        raise ValueError("'arg' should be one of " + ", ".join(f"\u201c{k}\u201d" for k in methods))
    method = hits[0].lower()
    useSc = bool(m.devcomp.dims["useSc"])
    vn = profnames(m, signames, useSc=useSc)
    an = vn + list(m.fixef)
    idx = list(range(len(an))) if parm is None else get_which(parm, len(vn), len(an), an)
    if method == "wald":
        a = (1 - level) / 2
        a = np.array([a, 1 - a])
        cn = format_perc(a, 3)
        q = np.array([qnorm(float(v)) for v in a])
        cf = np.array(list(m.fixef.values()))
        ses = np.sqrt(np.diag(vcov(m)))
        ci = np.vstack([np.full((len(vn), 2), np.nan), cf[:, None] + np.outer(ses, q)])
        return ConfInt(ci[idx], [an[i] for i in idx], cn)
    raise NotImplementedError(f"confint(method={method!r}) not implemented yet")
