"""Accessors of a fitted ``LmerMod``, ported from R (lme4 2.0-6):
``ranef`` (condVar = FALSE), ``VarCorr``, ``fitted``, ``residuals``.

Sources (lme4 2.0-6 tarball):
  R/lmer.R      ranef.merMod (1245-1316), fitted.merMod (935-947),
                residuals.merMod / residuals.lmResp (1618-1649)
  R/VarCorr.R   mkVarCorr (1-62), VarCorr.merMod (64-86)
  R/covariance.R  getLambda for Covariance.us (772-780)
Shapes (DESIGN, D1/D3) and findings: docs/tracks/TRACK_E_NOTES.md (E1-E6).
"""
from __future__ import annotations

import math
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


def _terms(m: LmerMod):
    """(name, nc, slice of b, slice of theta) per random-effects term, in R's order.
    Verified against R for one term only: with several terms (crossed, nested,
    ``||``) R's output order/naming is not yet checked, so they raise."""
    if len(m.cnms) != 1:
        raise NotImplementedError(
            f"accessors for models with {len(m.cnms)} random-effects terms are not yet "
            "verified against R (one term only)")
    ib = it = 0
    for g, cn in m.cnms:
        nc, nl = len(cn), len(m.flist[g].levels)
        yield g, cn, slice(ib, ib + nc * nl), slice(it, it + nc * (nc + 1) // 2)
        ib += nc * nl
        it += nc * (nc + 1) // 2


def ranef(m: LmerMod, condVar: bool = False) -> dict[str, RanefFrame]:
    """R ``ranef(m, condVar = FALSE)``: grouping factor -> frame (levels x terms)."""
    if condVar:
        raise NotImplementedError("ranef(condVar=True) (conditional variances) not implemented")
    out = {}
    for g, cn, sb, _ in _terms(m):
        mat = m.b[sb].reshape(-1, len(cn))            # matrix(.., ncol = nc, byrow = TRUE)
        out[g] = RanefFrame({c: mat[:, k].copy() for k, c in enumerate(cn)},
                            _as_character(m.flist[g].levels))
    return out


def VarCorr(m: LmerMod) -> VarCorrMerMod:
    """R ``VarCorr(m)`` (mkVarCorr with Covariance.us terms, relReCovs = TRUE)."""
    sc = m.sigma
    groups = {}
    for g, cn, _, st in _terms(m):
        nc = len(cn)
        Li = np.zeros((nc, nc))
        r, c = np.triu_indices(nc)                    # transposed: column-major lower.tri
        Li[c, r] = m.theta[st]                        # ans[lower.tri(ans, diag=TRUE)] <- par
        Si = sc * sc * _tcrossprod(Li)                # (sc * sc) * tcrossprod(Li)
        sd = np.sqrt(np.diag(Si))
        cor = Si / sd[:, None] / sd[None, :]          # Si/Si.sd/rep(Si.sd, each = nc)
        np.fill_diagonal(cor, 1.0)
        groups[g] = VcMat(Si, dict(zip(cn, sd.tolist())), cor, list(cn))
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
