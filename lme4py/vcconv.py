"""lme4 2.0-6 R/vcconv.R (Track Z2): conversions between lists of covariance
matrices, their relative Cholesky factors and sd/cor matrices, as concatenated
lower-triangle vectors.

DESIGN (Track Z2 notes, Z2-1): a vector with R's ``clen`` attribute is a
``ClenVector`` (ndarray subclass with ``.clen``, list of int); R's element names
("11", "12", ... pasted from list positions) are dropped; R's list of matrices
(names "1", "2", ...) is a Python list. Lengths that are not a triangle number
raise ValueError (R recycles with a warning and returns garbage).
"""
from __future__ import annotations

import ctypes as C
import math

import numpy as np

from .accessors import _tcrossprod
from .inference import cov2sdcor, sdcor2cov


class ClenVector(np.ndarray):
    """R numeric vector with attribute ``clen`` (block dimensions)."""
    clen: list | None

    def __new__(cls, x, clen):
        obj = np.array(x, dtype=np.float64).reshape(-1).view(cls)
        obj.clen = None if clen is None else [int(c) for c in clen]
        return obj

    def __array_finalize__(self, obj) -> None:
        self.clen = None


def mlist2vec(L) -> ClenVector:
    """``mlist2vec(L)``: one triangle of each square matrix, read column-wise
    in lower-triangular order (an upper-triangular or symmetric matrix is read
    through its transpose)."""
    if isinstance(L, np.ndarray):                       # is.atomic(L)
        L = [L]
    out, n = [], []
    for x in L:
        x = np.asarray(x, dtype=np.float64)
        k = x.shape[0]
        n.append(k)
        up = x[np.triu_indices(k, 1)]
        up = up[~np.isnan(up)]                          # na.omit
        src = x if np.all(up == 0) else x.T
        out.extend(src[j:, j] for j in range(k))        # x[!upper.tri(x)], column-major
    vals = np.concatenate(out) if out else np.zeros(0)
    return ClenVector(vals, n)


def _get_clen(v, n):
    if n is None:
        n = getattr(v, "clen", None)
        if n is None:
            k = (math.sqrt(8 * len(v) + 1) - 1) / 2
            if k != int(k):
                raise ValueError(f"length {len(v)} is not a triangle number "
                                 "(R recycles with a warning)")
            n = [int(k)]
    return [int(k) for k in np.atleast_1d(n)]


def vec2mlist(v, n=None, symm: bool = True) -> list[np.ndarray]:
    """``vec2mlist(v, n, symm)``: the list of (symmetric or lower-triangular)
    matrices whose lower triangles are concatenated in ``v``."""
    n = _get_clen(v, n)
    v = np.asarray(v, dtype=np.float64)
    if len(v) != sum(k * (k + 1) // 2 for k in n):
        raise ValueError("length(v) does not match n (R recycles with a warning)")
    out, off = [], 0
    for k in n:
        m = np.eye(k)
        for j in range(k):                              # lower.tri fills column-major
            m[j:, j] = v[off:off + k - j]
            off += k - j
        if symm:
            iu = np.triu_indices(k, 1)
            m[iu] = m.T[iu]
        out.append(m)
    return out


def vec2STlist(v, n=None) -> list[np.ndarray]:
    """``vec2STlist(v, n)``: ST form of each Cholesky block (L %*% diag(1/diag(L)),
    diagonal replaced by diag(L))."""
    out = []
    for L in vec2mlist(v, n, False):
        d = np.diag(L).copy()
        ST = L * (1 / d)[None, :]          # shortcut: elementwise, = R's dgemm with diag (exact)
        np.fill_diagonal(ST, d)
        out.append(ST)
    return out


def _dpstrf(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R ``chol(m, pivot = TRUE)`` (La_chol, tol = -1): upper factor and pivot (1-based)."""
    from .rlapack import _L, _PD, _PI, _i
    lib = _L()
    k = m.shape[0]
    A = np.array(m, dtype=np.float64, order="F")
    A[np.tril_indices(k, -1)] = 0.
    piv = np.zeros(k, dtype=np.int32)
    rank, info = C.c_int(0), C.c_int(0)
    work = np.zeros(2 * k)
    lib.dpstrf_.restype = None
    lib.dpstrf_(C.c_char_p(b"U"), _i(k), A.ctypes.data_as(_PD), _i(k), piv.ctypes.data_as(_PI),
                C.byref(rank), C.byref(C.c_double(-1.)), work.ctypes.data_as(_PD), C.byref(info),
                C.c_size_t(1))
    if info.value < 0:
        raise ValueError(f"argument {-info.value} of Lapack routine dpstrf had invalid value")
    return A, piv                                       # info > 0: R warns, suppressed here


def safe_chol(m: np.ndarray) -> np.ndarray:
    """lme4 ``safe_chol``: Cholesky factor allowing semidefinite matrices."""
    from .rlapack import chol
    if np.isnan(m).any() or np.all(m == 0):
        return m
    if m.shape[0] == 1:
        return np.sqrt(m)
    if np.all(m[~np.eye(m.shape[0], dtype=bool)] == 0):     # .isDiagonal.sq.matrix
        return np.diag(np.sqrt(np.diag(m)))
    try:
        return chol(m)
    except ValueError:
        cc, piv = _dpstrf(m)
        return cc[:, np.argsort(piv, kind="stable")]       # cc[, order(pivot)]


def _with_s(v, n, s):
    clen = getattr(v, "clen", None)
    v = np.asarray(v, dtype=np.float64)
    if s is not None:
        return v[:-1], n, float(s)                       # v[-length(v)] drops attr clen
    return v, n if n is not None else clen, 1.


def _from_cov(v, n, s, to_cov) -> ClenVector:
    v, n, s = _with_s(v, n, s)
    s2 = s * s                                           # R_POW(s, 2)
    clen = _get_clen(v, n)
    r = mlist2vec([safe_chol(to_cov(m) / s2).T for m in vec2mlist(v, clen, symm=True)])
    return ClenVector(r, clen)


def Vv_to_Cv(v, n=None, s=None) -> ClenVector:
    """``Vv_to_Cv(v, n, s)``: variance-covariance vector -> relative Cholesky
    vector (``s`` given: the last element of ``v`` is dropped, as R)."""
    return _from_cov(v, n, s, lambda m: m)


def Sv_to_Cv(v, n=None, s=None) -> ClenVector:
    """``Sv_to_Cv(v, n, s)``: sd/cor vector -> relative Cholesky vector."""
    return _from_cov(v, n, s, sdcor2cov)


def _from_chol(v, n, s, f, tail) -> ClenVector:
    s_ = 1. if s is None else float(s)
    s2 = s_ * s_
    clen = _get_clen(v, n)
    v = np.asarray(v, dtype=np.float64)
    r = list(mlist2vec([f(_tcrossprod(m) * s2) for m in vec2mlist(v, clen, symm=False)]))
    if s is not None:
        r.append(tail(s_))
    return ClenVector(r, clen)


def Cv_to_Vv(v, n=None, s=None) -> ClenVector:
    """``Cv_to_Vv(v, n, s)``: relative Cholesky vector -> (scaled) covariance
    vector; ``s`` given: ``s^2`` is appended."""
    return _from_chol(v, n, s, lambda m: m, lambda s: s * s)


def Cv_to_Sv(v, n=None, s=None) -> ClenVector:
    """``Cv_to_Sv(v, n, s)``: relative Cholesky vector -> sd/cor vector;
    ``s`` given: ``s`` is appended."""
    return _from_chol(v, n, s, cov2sdcor, lambda s: s)
