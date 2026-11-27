"""Accessors of a fitted ``LmerMod``, ported from R (lme4 2.0-6):
``ranef`` (condVar = FALSE), ``VarCorr`` (+ ``as.data.frame``), ``fitted``,
``residuals``; any number of random-effects terms (Track J).

Sources (lme4 2.0-6 tarball):
  R/lmer.R      ranef.merMod (1245-1316), fitted.merMod (935-947),
                residuals.merMod / residuals.lmResp (1618-1649)
  R/VarCorr.R   mkVarCorr (1-62), VarCorr.merMod (64-86),
                as.data.frame.VarCorr.merMod (88-133)
  R base        make.names / make.unique (behaviour checked in R 4.5.3)
  R/covariance.R  getLambda for Covariance.us (772-780)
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


def _theta_length(cn) -> int:
    return len(cn) * (len(cn) + 1) // 2      # Covariance.us


def _terms(m: LmerMod):
    """(group, column names, slice of b, slice of theta) per random-effects term,
    in R's term order (m@cnms; b split by m@Gp)."""
    ib = it = 0
    for g, cn in m.cnms:
        nc, nl = len(cn), len(m.flist[g].levels)
        nt = _theta_length(cn)
        yield g, cn, slice(ib, ib + nc * nl), slice(it, it + nt)
        ib += nc * nl
        it += nt


def ranef(m: LmerMod, condVar: bool = False) -> dict[str, RanefFrame]:
    """R ``ranef(m, condVar = FALSE)``: grouping factor -> frame (levels x terms);
    terms on the same factor are columns of one frame, in term order (R: cbind
    of the terms with ``attr(flist, "assign") == i``)."""
    if condVar:
        raise NotImplementedError("ranef(condVar=True) (conditional variances) not implemented")
    out = {g: RanefFrame({}, _as_character(f.levels)) for g, f in m.flist.items()}
    for g, cn, sb, _ in _terms(m):
        mat = m.b[sb].reshape(-1, len(cn))            # matrix(.., ncol = nc, byrow = TRUE)
        cols = out[g].columns
        for k, c in enumerate(cn):
            if c in cols:
                # R's data.frame(check.names = FALSE) keeps both; a dict cannot
                raise NotImplementedError(f"ranef: column {c!r} repeated for factor {g!r}")
            cols[c] = mat[:, k].copy()
    return out


def VarCorr(m: LmerMod) -> VarCorrMerMod:
    """R ``VarCorr(m)`` (mkVarCorr with Covariance.us terms, relReCovs = TRUE).
    Names: one per term, the term's factor; if any repeat, R's
    ``make.names(nms, unique = TRUE)`` (``Subject``, ``Subject.1``)."""
    sc = m.sigma
    terms = list(_terms(m))
    nms = [g for g, *_ in terms]
    if len(set(nms)) < len(nms):
        nms = make_names(nms, unique=True)
    groups = {}
    for nm, (g, cn, _, st) in zip(nms, terms):
        nc = len(cn)
        Li = np.zeros((nc, nc))
        r, c = np.triu_indices(nc)                    # transposed: column-major lower.tri
        Li[c, r] = m.theta[st]                        # ans[lower.tri(ans, diag=TRUE)] <- par
        Si = sc * sc * _tcrossprod(Li)                # (sc * sc) * tcrossprod(Li)
        sd = np.sqrt(np.diag(Si))
        with np.errstate(invalid="ignore", divide="ignore"):   # sd 0: NaN, silently as R
            cor = Si / sd[:, None] / sd[None, :]      # Si/Si.sd/rep(Si.sd, each = nc)
        np.fill_diagonal(cor, 1.0)
        groups[nm] = VcMat(Si, dict(zip(cn, sd.tolist())), cor, list(cn))
    return VarCorrMerMod(groups, sc, True)


def fitted(m: LmerMod) -> np.ndarray:
    """R ``fitted(m)`` = ``resp$mu``. R's names are the model-frame row names,
    here always ``"1".."n"`` = index + 1 (no na.action yet; notes E2)."""
    return m.mu.copy()


def residuals(m: LmerMod, type: str = "response") -> np.ndarray:
    """R ``residuals(m)`` for lmer: type "response" (default) / "working" = y - mu.
    Names as ``fitted``."""
    if type not in ("response", "working"):
        raise NotImplementedError(f"residuals(type={type!r}) not implemented (response, working)")
    return m.y - m.mu
