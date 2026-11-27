"""R's dense ``solve(a, b)`` and ``chol(x)`` (R 4.5.3 src/modules/lapack/Lapack.c
La_solve, La_chol), calling the LAPACK R uses (conda OpenBLAS, the library the
core links; ``La_library()`` in R) through ctypes, as lme4python/linpack.py does
for BLAS. Track O (profile splines and covariance conversions)."""
from __future__ import annotations

import ctypes as C

import numpy as np

_PD = C.POINTER(C.c_double)
_PI = C.POINTER(C.c_int)
_lib = None


def _L():
    global _lib
    if _lib is None:
        from . import _capi                      # dlsym searches its deps (libopenblas)
        lib = _capi._lib
        lib.dlange_.restype = C.c_double
        for name in ("dgesv_", "dgecon_", "dpotrf_"):
            getattr(lib, name).restype = None
        _lib = lib
    return _lib


def _i(v: int):
    return C.byref(C.c_int(v))


def solve(a, b) -> np.ndarray:
    """R ``solve(a, b)`` for a square double matrix ``a`` and a vector or matrix
    ``b`` (La_solve with tol = .Machine$double.eps)."""
    lib = _L()
    A = np.array(a, dtype=np.float64, order="F")
    n = A.shape[0]
    if A.ndim != 2 or A.shape[1] != n or n == 0:
        raise ValueError("'a' must be a non-empty square matrix")
    vec = np.ndim(b) == 1
    B = np.array(b, dtype=np.float64, order="F").reshape(n, -1, order="F")
    p = B.shape[1]
    Acopy = A.copy(order="F")
    ipiv = np.zeros(n, dtype=np.int32)
    info = C.c_int(0)
    lib.dgesv_(_i(n), _i(p), Acopy.ctypes.data_as(_PD), _i(n), ipiv.ctypes.data_as(_PI),
               B.ctypes.data_as(_PD), _i(n), C.byref(info))
    if info.value < 0:
        raise ValueError(f"argument {-info.value} of Lapack routine dgesv had invalid value")
    if info.value > 0:
        raise ValueError(f"Lapack routine dgesv: system is exactly singular: "
                         f"U[{info.value},{info.value}] = 0")
    tol = 2.220446049250313e-16
    if np.all(np.isfinite(Acopy)):
        one = C.c_char_p(b"1")
        anorm = lib.dlange_(one, _i(n), _i(n), A.ctypes.data_as(_PD), _i(n), None, C.c_size_t(1))
        work = np.zeros(4 * n)
        iwork = np.zeros(n, dtype=np.int32)
        rcond = C.c_double(0.)
        lib.dgecon_(one, _i(n), Acopy.ctypes.data_as(_PD), _i(n), C.byref(C.c_double(anorm)),
                    C.byref(rcond), work.ctypes.data_as(_PD), iwork.ctypes.data_as(_PI),
                    C.byref(info), C.c_size_t(1))
        if rcond.value < tol:
            raise ValueError("system is computationally singular: reciprocal condition "
                             f"number = {rcond.value:g}")
    return B[:, 0].copy() if vec else B


def chol(x) -> np.ndarray:
    """R ``chol(x)`` (no pivoting): upper-triangular R with x = R'R, from the
    upper triangle of ``x`` (LAPACK dpotrf "U"); raises as R does."""
    A = np.array(x, dtype=np.float64, order="F")
    m = A.shape[0]
    if A.ndim != 2 or A.shape[1] != m or m == 0:
        raise ValueError("'a' must be a square matrix with dims > 0")
    A[np.tril_indices(m, -1)] = 0.                     # zero the lower triangle
    info = C.c_int(0)
    _L().dpotrf_(C.c_char_p(b"U"), _i(m), A.ctypes.data_as(_PD), _i(m), C.byref(info),
                 C.c_size_t(1))
    if info.value > 0:
        raise ValueError(f"the leading minor of order {info.value} is not positive")
    if info.value < 0:
        raise ValueError(f"argument {-info.value} of Lapack routine dpotrf had invalid value")
    return A
