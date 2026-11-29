"""The parts of R's ``lm`` / ``glm`` that lme4's ``lmList`` needs (Track Z2),
ported from R 4.5.3 stats: lm, lm.fit, lm.wfit, summary.lm, confint.lm, glm,
glm.fit, summary.glm, chol2inv, src/library/stats/src/lm.c (Cdqrls) and
src/appl/dqrls.f / dqrsl.f (LINPACK, BLAS calls through ``linpack``).

``LmFit`` holds the fields of R's ``lm``/``glm`` object that lmList and its
methods read (DESIGN Z2-5). NA coefficients (aliased columns) are ``nan``.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .driver import _r_mean, _r_sum
from .linpack import _ptr, daxpy, ddot, dqrdc2


# ---- LINPACK dqrls / dqrsl, lm.c Cdqrls ---------------------------------------------------

def _dqrsl_1110(xf: np.ndarray, n: int, k: int, qraux: np.ndarray, y: np.ndarray):
    """dqrsl(x, n, n, k, qraux, y, rsd, qty, b, rsd, rsd, 1110, info): returns
    (qty, b, rsd) for one right-hand side (job 1110: qty, b, rsd)."""
    qty = np.array(y, dtype=np.float64)
    b = np.zeros(k)
    rsd = np.zeros(n)
    ju = min(k, n - 1)
    if ju == 0:                                      # special action when n = 1
        qty[0] = y[0]
        if xf[0] != 0.0:
            b[0] = y[0] / xf[0]
        rsd[0] = 0.0
        return qty, b, rsd
    at = lambda i, j: j * n + i
    for j in range(1, ju + 1):                        # compute trans(q) * y
        if qraux[j - 1] == 0.0:
            continue
        d = at(j - 1, j - 1)
        temp = xf[d]
        xf[d] = qraux[j - 1]
        t = -ddot(n - j + 1, xf, d, qty, j - 1) / xf[d]
        daxpy(n - j + 1, t, xf, d, qty, j - 1)
        xf[d] = temp
    b[:k] = qty[:k]                                   # dcopy(k, qty, 1, b, 1)
    if k < n:
        rsd[k:] = qty[k:]
    rsd[:k] = 0.0
    for jj in range(1, k + 1):                        # compute b
        j = k - jj + 1
        if xf[at(j - 1, j - 1)] == 0.0:
            break                                     # info = j
        b[j - 1] = b[j - 1] / xf[at(j - 1, j - 1)]
        if j != 1:
            t = -b[j - 1]
            daxpy(j - 1, t, xf, at(0, j - 1), b, 0)
    for jj in range(1, ju + 1):                       # compute rsd
        j = ju - jj + 1
        if qraux[j - 1] == 0.0:
            continue
        d = at(j - 1, j - 1)
        temp = xf[d]
        xf[d] = qraux[j - 1]
        t = -ddot(n - j + 1, xf, d, rsd, j - 1) / xf[d]
        daxpy(n - j + 1, t, xf, d, rsd, j - 1)
        xf[d] = temp
    return qty, b, rsd


def Cdqrls(x: np.ndarray, y: np.ndarray, tol: float = 1e-7) -> dict:
    """``.Call(C_Cdqrls, x, y, tol, FALSE)`` for a vector ``y``: dqrls = dqrdc2 then
    dqrsl(job 1110). Returns R's list (qr, coefficients, residuals, effects, rank,
    pivot, qraux, tol, pivoted)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("NA/NaN/Inf in 'x'")
    if not np.isfinite(y).all():
        raise ValueError("NA/NaN/Inf in 'y'")
    n, p = x.shape
    qr, k, qraux, pivot = dqrdc2(x, tol)
    xf = qr.reshape(-1, order="F")
    assert np.shares_memory(xf, qr)
    coef = np.zeros(p)
    if k > 0:
        qty, b, rsd = _dqrsl_1110(xf, n, k, qraux, y)
        coef[:k] = b
    else:
        qty, rsd = y.copy(), y.copy()
    return {"qr": qr, "coefficients": coef, "residuals": rsd, "effects": qty, "rank": k,
            "pivot": pivot, "qraux": qraux, "tol": tol,
            "pivoted": bool(np.any(pivot != np.arange(1, p + 1)))}


@dataclass
class LmFit:
    """The fields of R's ``lm`` (``glm``) object that lmList and its methods read."""
    coefficients: dict[str, float]          # names = colnames(X); NA (aliased) -> nan
    residuals: np.ndarray
    fitted_values: np.ndarray
    rank: int
    df_residual: int
    qr: np.ndarray                          # qr$qr (pivoted columns)
    qraux: np.ndarray
    pivot: np.ndarray                       # 1-based
    intercept: bool                         # attr(terms, "intercept")
    weights: np.ndarray | None = None
    offset: np.ndarray | None = None
    y: np.ndarray | None = None
    # glm only
    family: Any = None
    prior_weights: np.ndarray | None = None
    deviance: float | None = None
    null_deviance: float | None = None
    aic: float | None = None
    iter: int | None = None
    df_null: int | None = None
    converged: bool | None = None
    boundary: bool | None = None
    extra: dict = field(default_factory=dict)


def _finish_coef(z: dict, colnames: list[str]) -> dict[str, float]:
    """lm.fit: coef[r2] <- NA; if pivoted coef[pivot] <- coef; names."""
    coef = z["coefficients"].copy()
    p, k = len(coef), z["rank"]
    coef[k:] = np.nan
    if z["pivoted"]:
        out = np.empty(p)
        out[z["pivot"] - 1] = coef
        coef = out
    return dict(zip(colnames, coef.tolist()))


def lm_fit(x, y, offset=None, colnames=None, tol: float = 1e-7) -> dict:
    """``lm.fit(x, y, offset)`` (singular.ok = TRUE)."""
    n, p = x.shape
    if n == 0:
        raise ValueError("0 (non-NA) cases")
    colnames = colnames or [f"x{j + 1}" for j in range(p)]
    if p == 0:
        return {"coefficients": {}, "residuals": y, "fitted_values": 0 * y, "rank": 0,
                "df_residual": len(y)}
    if offset is not None:
        y = y - offset
    z = Cdqrls(x, y, tol)
    r1 = y - z["residuals"]
    if offset is not None:
        r1 = r1 + offset
    return {"coefficients": _finish_coef(z, colnames), "residuals": z["residuals"],
            "effects": z["effects"], "rank": z["rank"], "fitted_values": r1, "qr": z,
            "df_residual": n - z["rank"]}


def lm_wfit(x, y, w, offset=None, colnames=None, tol: float = 1e-7) -> dict:
    """``lm.wfit(x, y, w, offset)`` (singular.ok = TRUE)."""
    n, p = x.shape
    if n == 0:
        raise ValueError("0 (non-NA) cases")
    if offset is not None:
        y = y - offset
    if len(y) != n or len(w) != n:
        raise ValueError("incompatible dimensions")
    if np.any((w < 0) | np.isnan(w)):
        raise ValueError("missing or negative weights not allowed")
    if np.any(w == 0):
        raise NotImplementedError("lm.wfit with zero weights not implemented")
    colnames = colnames or [f"x{j + 1}" for j in range(p)]
    wts = np.sqrt(w)
    z = Cdqrls(x * wts[:, None], y * wts, tol)
    res = z["residuals"] / wts
    fitted = y - res
    if offset is not None:
        fitted = fitted + offset
    return {"coefficients": _finish_coef(z, colnames), "residuals": res,
            "fitted_values": fitted, "effects": z["effects"], "weights": w,
            "rank": z["rank"], "qr": z, "df_residual": n - z["rank"]}


def lm(formula: str, data: Mapping[str, Any], weights=None, offset=None) -> LmFit:
    """R ``lm(formula, data, weights, offset)`` (na.action = na.omit, qr method)."""
    from .rformula import fixed_part
    fx = fixed_part(formula, data, weights=weights, offset=offset)
    y = np.asarray(fx.y, dtype=np.float64)
    w = None if fx.weights is None else np.asarray(fx.weights, dtype=np.float64)
    z = (lm_fit(fx.X, y, fx.offset, fx.X_colnames) if w is None
         else lm_wfit(fx.X, y, w, fx.offset, fx.X_colnames))
    q = z["qr"]
    return LmFit(z["coefficients"], z["residuals"], z["fitted_values"], z["rank"],
                 z["df_residual"], q["qr"], q["qraux"], q["pivot"],
                 "(Intercept)" in fx.X_colnames, w, fx.offset, y)


def coef_vector(fit: LmFit) -> np.ndarray:
    return np.array(list(fit.coefficients.values()))


def chol2inv(x: np.ndarray, size: int) -> np.ndarray:
    """R ``chol2inv(x[1:size, 1:size])`` (La_chol2inv: LAPACK dpotri "U")."""
    import ctypes as C

    from .rlapack import _L, _PD, _i
    A = np.zeros((size, size), order="F")
    A[np.triu_indices(size)] = np.asarray(x)[:size, :size][np.triu_indices(size)]
    info = C.c_int(0)
    lib = _L()
    lib.dpotri_.restype = None
    lib.dpotri_(C.c_char_p(b"U"), _i(size), A.ctypes.data_as(_PD), _i(size), C.byref(info),
                C.c_size_t(1))
    if info.value != 0:
        raise ValueError(f"element ({info.value}, {info.value}) is zero, so the inverse "
                         "cannot be computed")
    iu = np.triu_indices(size, 1)
    A.T[iu] = A[iu]
    return A
