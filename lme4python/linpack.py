"""R's LINPACK QR (R 4.5.3 src/appl/dqrdc2.f, dqrsl.f, dqrutl.f dqrqy), ported
line by line for ``qr(x, LAPACK = FALSE)`` and ``qr.qy`` (used by ``poly``,
``contr.poly`` and lme4's rank check). Track I.

The Fortran calls the reference-BLAS names dnrm2/ddot/daxpy/dscal/dcopy; R gets
them from the BLAS it links (here conda OpenBLAS, whose kernels are picked at
run time and use FMA / x87 accumulation). We call the same BLAS that the core
library links (``liblme4core.so`` -> libopenblas), through ctypes, so the bits
are R's (DESIGN: docs/tracks/TRACK_I_NOTES.md, I3). The scalar Fortran parts have
no FMA in R's libR.so (checked with objdump), so plain Python floats match.
"""
from __future__ import annotations

import ctypes as C
import math

import numpy as np

_PD = C.POINTER(C.c_double)
_blas = None


def _b():
    global _blas
    if _blas is None:
        from . import _capi                      # lazy: _capi imports modular
        lib = _capi._lib                         # dlsym searches its deps (libopenblas)
        for name in ("dnrm2_", "ddot_"):
            getattr(lib, name).restype = C.c_double
        for name in ("daxpy_", "dscal_", "dcopy_"):
            getattr(lib, name).restype = None
        _blas = lib
    return _blas


def _ptr(a: np.ndarray, off: int):
    """Pointer to element ``off`` (0-based, in memory order) of a float64 array."""
    return C.cast(a.ctypes.data + 8 * off, _PD)


def _i(v: int):
    return C.byref(C.c_int(v))


def dnrm2(n, a, off):
    return _b().dnrm2_(_i(n), _ptr(a, off), _i(1))


def ddot(n, a, oa, b, ob):
    return _b().ddot_(_i(n), _ptr(a, oa), _i(1), _ptr(b, ob), _i(1))


def daxpy(n, t, a, oa, b, ob):
    _b().daxpy_(_i(n), C.byref(C.c_double(t)), _ptr(a, oa), _i(1), _ptr(b, ob), _i(1))


def dscal(n, t, a, oa):
    _b().dscal_(_i(n), C.byref(C.c_double(t)), _ptr(a, oa), _i(1))


def dqrdc2(X: np.ndarray, tol: float = 1e-7):
    """``qr(X, tol, LAPACK = FALSE)``: returns ``(qr, rank, qraux, pivot)``,
    ``pivot`` 1-based as R's. ``X`` is not modified."""
    x = np.array(X, dtype=np.float64, order="F")
    if not np.isfinite(x).all():
        raise ValueError("NA/NaN/Inf in foreign function call (arg 1)")   # R's .Fortran check
    n, p = x.shape
    flat = x.reshape(-1, order="F")             # view: column-major buffer
    assert x.size == 0 or np.shares_memory(flat, x)
    at = lambda i, j: j * n + i                 # 0-based (i, j) -> buffer offset
    jpvt = list(range(1, p + 1))
    qraux = [0.0] * p
    work1 = [0.0] * p
    work2 = [0.0] * p
    if n > 0:
        for j in range(p):
            qraux[j] = dnrm2(n, flat, at(0, j))
            work1[j] = work2[j] = qraux[j]
            if work2[j] == 0.0:
                work2[j] = 1.0
    lup = min(n, p)
    k = p + 1                                   # 1-based, as in Fortran
    for l in range(1, lup + 1):
        c = l - 1
        while not (l >= k or qraux[c] >= work2[c] * tol):
            x[:, c:] = np.column_stack([x[:, c + 1:], x[:, c]])   # column l to the end
            for a in (jpvt, qraux, work1, work2):
                a[c:] = a[c + 1:] + [a[c]]
            k -= 1
        if l != n:
            nrmxl = dnrm2(n - l + 1, flat, at(c, c))
            if nrmxl != 0.0:
                if flat[at(c, c)] != 0.0:
                    nrmxl = math.copysign(nrmxl, flat[at(c, c)])
                dscal(n - l + 1, 1.0 / nrmxl, flat, at(c, c))
                flat[at(c, c)] = 1.0 + flat[at(c, c)]
                for j in range(c + 1, p):
                    t = -ddot(n - l + 1, flat, at(c, c), flat, at(c, j)) / flat[at(c, c)]
                    daxpy(n - l + 1, t, flat, at(c, c), flat, at(c, j))
                    if qraux[j] != 0.0:
                        tt = abs(flat[at(c, j)]) / qraux[j]
                        tt = max(1.0 - tt * tt, 0.0)
                        if abs(tt) >= 1e-6:
                            qraux[j] = qraux[j] * math.sqrt(tt)
                        else:
                            qraux[j] = dnrm2(n - l, flat, at(c + 1, j))
                            work1[j] = qraux[j]
                qraux[c] = flat[at(c, c)]
                flat[at(c, c)] = -nrmxl
    return x, min(k - 1, n), np.array(qraux), np.array(jpvt)


def qr_qy(qr: np.ndarray, rank: int, qraux: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """``qr.qy(QR, Y)`` (dqrqy -> dqrsl job 10000 per column of Y)."""
    x = np.array(qr, dtype=np.float64, order="F")
    n = x.shape[0]
    xf = x.reshape(-1, order="F")
    qy = np.array(Y, dtype=np.float64, order="F").reshape(n, -1, order="F")
    qf = qy.reshape(-1, order="F")
    assert np.shares_memory(qf, qy) and np.shares_memory(xf, x)
    ju = min(rank, n - 1)
    for col in range(qy.shape[1]):
        base = col * n
        if ju == 0:
            continue                             # qy(1) = y(1): already a copy
        for jj in range(1, ju + 1):
            j = ju - jj + 1                      # 1-based
            if qraux[j - 1] == 0.0:
                continue
            d = (j - 1) * n + (j - 1)
            temp = xf[d]
            xf[d] = qraux[j - 1]
            t = -ddot(n - j + 1, xf, d, qf, base + j - 1) / xf[d]
            daxpy(n - j + 1, t, xf, d, qf, base + j - 1)
            xf[d] = temp
    return qy
