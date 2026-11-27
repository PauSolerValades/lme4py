"""Accessors of a fitted ``LmerMod``, ported from R (lme4 2.0-6):
``ranef`` (condVar = FALSE), ``VarCorr`` (+ ``as.data.frame``), ``fitted``,
``residuals``; any number of random-effects terms (Track J).

Sources (lme4 2.0-6 tarball):
  R/lmer.R      ranef.merMod (1245-1316), fitted.merMod (935-947),
                residuals.merMod / residuals.lmResp (1618-1649)
  R/VarCorr.R   mkVarCorr (1-62), VarCorr.merMod (64-86),
                as.data.frame.VarCorr.merMod (88-133)
  R base        make.names / make.unique (behaviour checked in R 4.5.3)
  R/covariance.R  getLambda (Covariance classes: modular.Covariance)
Shapes (DESIGN, D1/D3) and findings: docs/tracks/TRACK_E_NOTES.md (E1-E6),
  TRACK_J_NOTES.md.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .driver import LmerMod
from .rformula import napredict


@dataclass
class RanefFrame:
    """One R ``data.frame`` of ``ranef()``: ``columns`` = term name -> values
    (one per level), ``row_names`` = levels as R prints them (notes E1).
    ``pandas.DataFrame(f.columns, index=f.row_names)`` rebuilds R's frame."""
    columns: dict[str, np.ndarray]
    row_names: list[str]


@dataclass
class VcMat:
    """One element of R ``VarCorr()`` (class ``vcmat_us``): the covariance
    matrix, its ``stddev`` and ``correlation`` attributes; ``names`` = dimnames."""
    cov: np.ndarray
    stddev: dict[str, float]
    correlation: np.ndarray
    names: list[str]
    type: str = "us"     # class vcmat_<type>: us, diag, cs, homcs, ar1, hetar1


@dataclass
class VarCorrMerMod:
    """R ``VarCorr.merMod``: named list of ``VcMat`` + attributes ``sc``, ``useSc``."""
    groups: dict[str, VcMat]
    sc: float
    useSc: bool

    def as_data_frame(self, order: str = "cov.last") -> dict[str, list | np.ndarray]:
        """R ``as.data.frame(VarCorr(m), order=)`` (VarCorr.R): columns ``grp``,
        ``var1``, ``var2`` (lists of str, R ``NA`` -> None), ``vcov``, ``sdcor``
        (ndarrays); R's row names are 1..n. ``pandas.DataFrame(d)`` rebuilds it.
        One row per variance, then (cov.last) the covariances column by column, or
        (lower.tri) the lower triangle column-major; a ``Residual`` row if useSc."""
        if order not in ("cov.last", "lower.tri"):
            raise ValueError("'order' should be one of \"cov.last\", \"lower.tri\"")
        grp, v1, v2, vcov, sdcor = [], [], [], [], []
        for g, S in self.groups.items():
            nc, cn = len(S.names), S.names
            lower = [(i, j) for j in range(nc) for i in range(j + 1, nc)]   # ij0, column-major
            if order == "cov.last":
                cells = [(j, j) for j in range(nc)] + lower
            else:
                cells = [(i, j) for j in range(nc) for i in range(j, nc)]   # ij1
            for i, j in cells:
                grp.append(g)
                v1.append(cn[j])
                v2.append(None if i == j else cn[i])
                vcov.append(S.cov[i, j])
                sdcor.append(S.stddev[cn[i]] if i == j else S.correlation[i, j])
        if self.useSc:
            grp.append("Residual"); v1.append(None); v2.append(None)
            vcov.append(self.sc * self.sc); sdcor.append(self.sc)
        return {"grp": grp, "var1": v1, "var2": v2, "vcov": np.array(vcov),
                "sdcor": np.array(sdcor)}


def _fma(a: float, b: float, c: float) -> float:
    """Correctly rounded a*b + c (math.fma from Python 3.13). Finite inputs only."""
    return float(Fraction(a) * Fraction(b) + Fraction(c))


_fma = getattr(math, "fma", _fma)


def _tcrossprod(L: np.ndarray) -> np.ndarray:
    """R ``tcrossprod(L)`` as R 4.5.3's OpenBLAS ``dsyrk`` computes it (notes E5):
    upper triangle, C[i, j] = fma-chain over l of L[i, l] * L[j, l], then mirrored.
    shortcut: chain order verified vs R for nc <= 2 only; check R before nc >= 3."""
    nc = L.shape[0]
    C = np.empty((nc, nc))
    for j in range(nc):
        for i in range(j + 1):
            acc = L[i, 0] * L[j, 0]
            for l in range(1, nc):
                acc = _fma(L[j, l], L[i, l], acc)
            C[i, j] = C[j, i] = acc
    return C


def _as_character(levels) -> list[str]:
    # shortcut: str() equals R's as.character for strings and integers; floats differ
    # ("1.0" vs "1"), upgrade when a float grouping factor is supported.
    return [str(v) for v in levels]


_RESERVED = {"if", "else", "repeat", "while", "function", "for", "next", "break", "TRUE",
             "FALSE", "NULL", "Inf", "NaN", "NA", "NA_integer_", "NA_real_", "NA_character_",
             "NA_complex_", "in"}


def make_unique(names: list[str], sep: str = ".") -> list[str]:
    """R ``make.unique``: later duplicates get ``.1``, ``.2``, ... skipping any
    name already present (R: ``c("a","a","a.1")`` -> ``a a.2 a.1``)."""
    taken, cnt, seen, out = set(names), {}, set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
            continue
        k = cnt.get(n, 1)
        while f"{n}{sep}{k}" in taken:
            k += 1
        out.append(f"{n}{sep}{k}")
        taken.add(out[-1])
        cnt[n] = k + 1
    return out


def make_names(names: list[str], unique: bool = False) -> list[str]:
    """R ``make.names``. shortcut: letters are Python's ``isalnum`` (R: the
    locale's; same for ASCII and UTF-8 letters), check R for exotic scripts."""
    out = []
    for n in names:
        v = "".join(c if (c.isalnum() or c in "._") else "." for c in n)
        if not v or not (v[0].isalpha() or v[0] == ".") or re.match(r"\.[0-9]", v):
            v = "X" + v
        if v in _RESERVED:
            v += "."
        out.append(v)
    return make_unique(out) if unique else out


def _terms(m: LmerMod):
    """(group, column names, slice of b, Covariance) per random-effects term,
    in R's term order (m@cnms; b split by m@Gp; attr(m, "reCovs"))."""
    ib = 0
    for (g, cn), rc in zip(m.cnms, m.reCovs):
        nc, nl = len(cn), len(m.flist[g].levels)
        yield g, cn, slice(ib, ib + nc * nl), rc
        ib += nc * nl


def ranef(m: LmerMod, condVar: bool = False, drop: bool = False,
          whichel: list[str] | None = None) -> dict[str, RanefFrame | dict[str, float]]:
    """R ``ranef(m, condVar = FALSE, drop, whichel)``: grouping factor -> frame
    (levels x terms); terms on the same factor are columns of one frame, in term
    order (R: cbind of the terms with ``attr(flist, "assign") == i``).
    ``whichel``: factor names to keep (R order kept). ``drop=True``: a one-column
    frame becomes R's named vector, here ``dict[level -> value]`` (as ``fixef``)."""
    if condVar:
        raise NotImplementedError("ranef(condVar=True) (conditional variances) not implemented")
    if whichel is not None and (isinstance(whichel, str) or not all(isinstance(w, str) for w in whichel)):
        # R: stopifnot(is(whichel, "character")); a bare string is a length-1 vector there
        if not isinstance(whichel, str):
            raise TypeError("whichel must be a list of factor names (str)")
        whichel = [whichel]
    out = {g: RanefFrame({}, _as_character(f.levels)) for g, f in m.flist.items()}
    for g, cn, sb, _ in _terms(m):
        mat = m.b[sb].reshape(-1, len(cn))            # matrix(.., ncol = nc, byrow = TRUE)
        cols = out[g].columns
        for k, c in enumerate(cn):
            if c in cols:
                # R's data.frame(check.names = FALSE) keeps both; a dict cannot
                raise NotImplementedError(f"ranef: column {c!r} repeated for factor {g!r}")
            cols[c] = mat[:, k].copy()
    if whichel is not None:
        out = {g: f for g, f in out.items() if g in whichel}
    if drop:
        out = {g: (dict(zip(f.row_names, next(iter(f.columns.values())).tolist()))
                   if len(f.columns) == 1 else f) for g, f in out.items()}
    return out


def VarCorr(m: LmerMod) -> VarCorrMerMod:
    """R ``VarCorr(m)`` (mkVarCorr, relReCovs = TRUE; any Covariance class).
    Names: one per term, the term's factor; if any repeat, R's
    ``make.names(nms, unique = TRUE)`` (``Subject``, ``Subject.1``)."""
    sc = m.sigma
    terms = list(_terms(m))
    nms = [g for g, *_ in terms]
    if len(set(nms)) < len(nms):
        nms = make_names(nms, unique=True)
    groups = {}
    for nm, (g, cn, _, rc) in zip(nms, terms):
        Li = rc.getLambda()                           # getLambda(reCovs[[i]])
        Si = sc * sc * _tcrossprod(Li)                # (sc * sc) * tcrossprod(Li)
        sd = np.sqrt(np.diag(Si))
        with np.errstate(invalid="ignore", divide="ignore"):   # sd 0: NaN, silently as R
            cor = Si / sd[:, None] / sd[None, :]      # Si/Si.sd/rep(Si.sd, each = nc)
        np.fill_diagonal(cor, 1.0)
        groups[nm] = VcMat(Si, dict(zip(cn, sd.tolist())), cor, list(cn), rc.vcmat_type)
    return VarCorrMerMod(groups, sc, True)


def fitted(m: LmerMod) -> np.ndarray:
    """R ``fitted(m)`` = ``napredict(na.action, resp$mu)``: with na.exclude, NA (nan)
    at the omitted rows (Track K). R's names are the model frame's row names,
    ``m.row_names`` (with na.exclude: ``"1".."N"`` of the rows after subset; DESIGN K2)."""
    return napredict(m.na_action, m.mu.copy())


def residuals(m: LmerMod, type: str = "response") -> np.ndarray:
    """R ``residuals(m)`` for lmer: type "response" (default) / "working" = y - mu.
    Names as ``fitted``."""
    if type not in ("response", "working"):
        raise NotImplementedError(f"residuals(type={type!r}) not implemented (response, working)")
    return napredict(m.na_action, m.y - m.mu)           # naresid: na.exclude pads NA
