"""R 4.5.3 ``stats::nlminb`` (David Gay's PORT library) for bounded problems
without derivatives, the path lme4 2.0-6's ``nlminbwrap`` takes (Track S).

Sources (R-4.5.3 tarball): ``src/library/stats/R/nlminb.R`` (``nlminb``,
``port_msg``, ``port_cpos``), ``src/library/stats/src/port.c`` (``Rf_divset``,
``port_nlminb``, ``nlminb_iterate`` and the C replacements of PORT utilities:
``dd7tpr`` = BLAS ddot, ``dv2nrm`` = BLAS dnrm2, ``dv2axy``, ``dv7cpy``
(memmove), ``dv7ipr``, ``dv7scp``, ``i7copy``, ``ditsum``) and
``src/library/stats/src/portsrc.f``: DRMNFB and its call closure DRMNGB DS3GRD
DD7DGB DD7DOG DA7SST DPARCK DV7DFL DR7MDC DL7UPD DQ7RSH DH2RFA DH2RFG DW7ZBF
DL7IVM DL7ITV DL7TVM DL7VML DV7SHF DV7VMP I7SHFT DRLDST STOPX.

Language (DESIGN S1): Python, like Track M's minqa port. R compiles portsrc.f
with gfortran ``-O2 -march=nocona`` (no FMA: stats.so has no vfmadd; no
reassociation), so plain Python floats in the Fortran's operation order give
R's bits; ``x**2`` is ``x*x`` (pitfall 61), real powers are libm ``pow`` (the
same glibc as R). ``ddot``/``dnrm2`` go to the OpenBLAS R uses (via
``linpack``, as Track I). Arrays keep Fortran's 1-based indices: ``iv``/``v``
are lists with an unused element 0, and an array argument ``V(K)`` is passed as
the pair ``(v, K - 1)`` (element ``I`` of the dummy is ``v[K - 1 + I]``); the
PORT routines alias slices of ``V`` freely, so they share one list. ``B(2,P)``
is the flat list ``b`` with ``B(1,I) = b[2I-1]``, ``B(2,I) = b[2I]``.

Not ported (NotImplementedError): problems without any finite bound (DRMNF),
``gradient``/``hessian`` (DRMNGB with G / DRMNHB).
"""
from __future__ import annotations

import math
import sys
import warnings
from typing import Callable, Mapping

import numpy as np

from . import linpack

_INF = math.inf
_DBL_MIN = 2.2250738585072014e-308
_DBL_MAX = 1.7976931348623157e308

# ---- PORT subscripts (iv[] and v[]; the names are PORT's, one meaning each) -------
# iv:
TOOBIG, IVNEED, VNEED, MODEL, NFCALL, NFGCAL, RADINC, RESTOR, STAGE = 2, 3, 4, 5, 6, 7, 8, 9, 10
STGLIM, SWITCH, XIRC, COVPRT, COVREQ, DTYPE, MXFCAL, MXITER, OUTLEV = 11, 12, 13, 14, 15, 16, 17, 18, 19
PARPRT, PRUNIT, SOLPRT, STATPR, X0PRT, INITS, INITH, G, IRC, NGCALL = 20, 21, 22, 23, 24, 25, 25, 28, 29, 30
NITER, MLSTGD, KAGQT, NWTSTP, MODE, DG, OLDN, STEP, STLSTG, LMAT = 31, 32, 33, 34, 35, 37, 38, 40, 41, 42
X0, LASTIV, LASTV, NEXTIV, NEXTV, NC, PARSAV, NVDFLT, ALGSAV = 43, 44, 45, 46, 47, 48, 49, 50, 51
NFCOV, NGCOV, DTYPE0, CNVCOD, SGIRC, PERM = 52, 53, 54, 55, 57, 58
# v:
DGNORM, DSTNRM, DST0, GTSTEP, STPPAR, NREDUC, PREDUC, RADIUS, RAD0, F = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
FDIF, FLSTGD, F0, GTSLST, PLSTGD, RADFAC, RELDX, DSTSAV, EPSLON = 11, 12, 13, 14, 15, 16, 17, 18, 19
PHMNFC, PHMXFC, DECFAC, INCFAC, RDFCMN, RDFCMX, TUNER1, TUNER2, TUNER3 = 20, 21, 22, 23, 24, 25, 26, 27, 28
TUNER4, TUNER5, AFCTOL, RFCTOL, XCTOL, XFTOL, LMAX0, LMAXS, SCTOL = 29, 30, 31, 32, 33, 34, 35, 36, 37
DINIT, DTINIT, D0INIT, DFAC, ETA0, BIAS, GTHG, GRDFAC, NWTFAC = 38, 39, 40, 41, 42, 43, 44, 45, 46


def _dv(a: float, b: float) -> float:
    """Fortran/C ``a / b``: IEEE result where Python would raise."""
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0.0:
            return math.nan
        return math.copysign(_INF, a) * math.copysign(1.0, b)


def _sqrt(x: float) -> float:
    return math.sqrt(x) if x >= 0.0 else math.nan       # DSQRT(<0) = NaN; NaN stays NaN


def _max(a: float, b: float) -> float:
    """gfortran DMAX1: the non-NaN argument if one is NaN."""
    return b if (b > a or a != a) else a


def _dr7mdc(k: int) -> float:
    """DR7MDC via R's d1mach (src/nmath/d1mach.c)."""
    eta, machep, big = _DBL_MIN, 2.220446049250313e-16, _DBL_MAX   # d1mach(1), (4), (2)
    if k == 1:
        return eta
    if k == 2:
        return math.sqrt(256.0 * eta) / 16.0
    if k == 3:
        return machep
    if k == 4:
        return math.sqrt(machep)
    if k == 5:
        return math.sqrt(big / 256.0) * 16.0
    return big


# ---- port.c replacements of PORT utilities --------------------------------------------

def _dd7tpr(p: int, x: list, xo: int, y: list, yo: int) -> float:
    """dd7tpr = BLAS ddot (R's OpenBLAS)."""
    if p <= 0:
        return 0.0
    a = np.array(x[xo + 1:xo + p + 1], dtype=np.float64)
    b = a if (y is x and yo == xo) else np.array(y[yo + 1:yo + p + 1], dtype=np.float64)
    return linpack.ddot(p, a, 0, b, 0)


def _dv2nrm(n: int, x: list, xo: int) -> float:
    """dv2nrm = BLAS dnrm2 (R's OpenBLAS)."""
    if n <= 0:
        return 0.0
    return linpack.dnrm2(n, np.array(x[xo + 1:xo + n + 1], dtype=np.float64), 0)


def _dv2axy(n, w, wo, a, x, xo, y, yo) -> None:
    for i in range(1, n + 1):
        w[wo + i] = a * x[xo + i] + y[yo + i]


def _dv7cpy(n, dst, do, src, so) -> None:
    if n:                                         # memmove (overlaps seen)
        dst[do + 1:do + n + 1] = src[so + 1:so + n + 1]


def _dv7ipr(n, ip, ipo, x, xo) -> None:
    """x[i] := x[ip[i]] (ip 1-based)."""
    xcp = [x[xo + ip[ipo + i]] for i in range(1, n + 1)]
    x[xo + 1:xo + n + 1] = xcp


def _dv7scp(n, x, xo, c) -> None:
    for i in range(1, n + 1):
        x[xo + i] = c


def _ditsum(d, g, go, iv, liv, lv, n, v, x) -> None:
    """Iteration summary (R's own, port.c), printed every iv[OUTLEV] iterations."""
    if not iv[OUTLEV]:
        return
    if iv[NITER] % iv[OUTLEV] == 0:
        sys.stdout.write("%3d:%#14.8g:" % (iv[NITER], v[F])
                         + "".join(" %#8g" % x[i] for i in range(1, n + 1)) + "\n")


def Rf_divset(alg: int, iv: list, liv: int, lv: int, v: list) -> None:
    """port.c Rf_divset: default iv/v values (alg 2: nlminb)."""
    miniv = (0, 82, 59, 103, 103)
    minv = (0, 98, 71, 101, 85)
    if PRUNIT <= liv:
        iv[PRUNIT] = 0
    if ALGSAV <= liv:
        iv[ALGSAV] = alg
    if alg < 1 or alg > 4:
        raise ValueError(f"Rf_divset: alg = {alg} must be 1, 2, 3, or 4")
    miv = miniv[alg]
    if liv < miv:
        iv[1] = 15
        return
    mv = minv[alg]
    if lv < mv:
        iv[1] = 16
        return
    alg1 = (alg - 1) % 2 + 1
    _dv7dfl(alg1, lv, v, 0)
    iv[1] = 12
    if alg > 2:
        raise ValueError("port algorithms 3 or higher are not supported")
    iv[IVNEED] = 0
    iv[LASTIV] = miv
    iv[LASTV] = mv
    iv[LMAT] = mv + 1
    iv[MXFCAL] = 200
    iv[MXITER] = 150
    iv[OUTLEV] = 0
    iv[PARPRT] = 1
    iv[PERM] = miv + 1
    iv[SOLPRT] = 0
    iv[STATPR] = 0
    iv[VNEED] = 0
    iv[X0PRT] = 1
    if alg1 >= 2:
        iv[DTYPE] = 0
        iv[INITS] = 1
        iv[NFCOV] = 0
        iv[NGCOV] = 0
        iv[NVDFLT] = 25
        iv[PARSAV] = 61 if alg > 2 else 47
        v[AFCTOL] = 0.0
    else:   # regression (nls); not reached from nlminb
        raise NotImplementedError("Rf_divset(alg = 1): nls(algorithm = 'port')")


# ---- PORT Fortran ------------------------------------------------------------------

def _dv7dfl(alg, lv, v, vo) -> None:
    machep = _dr7mdc(3)
    v[vo + AFCTOL] = machep * machep if machep > 1e-10 else 1e-20
    v[vo + DECFAC] = 0.5
    sqteps = _dr7mdc(4)
    v[vo + DFAC] = 0.6
    v[vo + DTINIT] = 1e-6
    mepcrt = machep ** (1.0 / 3.0)
    v[vo + D0INIT] = 1.0
    v[vo + EPSLON] = 0.1
    v[vo + INCFAC] = 2.0
    v[vo + LMAX0] = 1.0
    v[vo + LMAXS] = 1.0
    v[vo + PHMNFC] = -0.1
    v[vo + PHMXFC] = 0.1
    v[vo + RDFCMN] = 0.1
    v[vo + RDFCMX] = 4.0
    v[vo + RFCTOL] = _max(1e-10, mepcrt * mepcrt)
    v[vo + SCTOL] = v[vo + RFCTOL]
    v[vo + TUNER1] = 0.1
    v[vo + TUNER2] = 1e-4
    v[vo + TUNER3] = 0.75
    v[vo + TUNER4] = 0.5
    v[vo + TUNER5] = 0.75
    v[vo + XCTOL] = sqteps
    v[vo + XFTOL] = 1e2 * machep
    if alg == 1:
        raise NotImplementedError("DV7DFL(ALG = 1): regression constants")
    v[vo + BIAS] = 0.8
    v[vo + DINIT] = -1.0
    v[vo + ETA0] = 1e3 * machep


def _vm_vx():
    """DPARCK's DATA VM/VX plus the machine constants of its label-110 block."""
    tiny, machep, big = _dr7mdc(1), _dr7mdc(3), _dr7mdc(6)
    vm = [0.0] * 35
    vx = [0.0] * 35
    for i, a in {1: 1e-3, 2: -0.99, 3: 1e-3, 4: 1e-2, 5: 1.2, 6: 1e-2, 7: 1.2, 8: 0.0, 9: 0.0,
                 10: 1e-3, 11: -1.0, 13: 0.0, 15: 0.0, 16: 0.0, 19: 0.0, 20: -10.0, 21: 0.0,
                 22: 0.0, 23: 0.0, 27: 1.01, 28: 1e10, 30: 0.0, 31: 0.0, 32: 0.0, 34: 0.0}.items():
        vm[i] = a
    for i, a in {1: 0.9, 2: -1e-3, 3: 1e1, 4: 0.8, 5: 1e2, 6: 0.8, 7: 1e2, 8: 0.5, 9: 0.5,
                 10: 1.0, 11: 1.0, 14: 0.1, 15: 1.0, 16: 1.0, 19: 1.0, 23: 1.0, 24: 1.0, 25: 1.0,
                 26: 1.0, 27: 1e10, 29: 1.0, 31: 1.0, 32: 1.0, 33: 1.0, 34: 1.0}.items():
        vx[i] = a
    vm[12] = machep; vx[12] = big; vx[13] = big; vm[14] = machep
    vm[17] = tiny; vx[17] = big; vm[18] = tiny; vx[18] = big
    vx[20] = big; vx[21] = big; vx[22] = big
    vm[24] = machep; vm[25] = machep; vm[26] = machep
    vx[28] = _dr7mdc(5); vm[29] = machep; vx[30] = big; vm[33] = machep
    return vm, vx


def _dparck(alg, d, iv, liv, lv, n, v) -> None:
    """DPARCK: check iv/v (and D), finish the defaults on the first call."""
    ijmp, jlim, ndflt = 33, (0, 0, 24, 0, 24), (0, 32, 25, 32, 25)
    miniv = (0, 82, 59, 103, 103)
    pu = iv[PRUNIT] if PRUNIT <= liv else 0
    if ALGSAV <= liv and alg != iv[ALGSAV]:
        iv[1] = 67
        return
    if alg < 1 or alg > 4:                                    # 340
        iv[1] = 67
        return
    miv1 = miniv[alg]
    if iv[1] == 15:                                           # 360
        if LASTIV <= liv:
            iv[LASTIV] = miv1
        if LASTV <= liv:
            iv[LASTV] = 0
        return
    alg1 = (alg - 1) % 2 + 1
    if iv[1] == 0:
        Rf_divset(alg, iv, liv, lv, v)
    iv1 = iv[1]
    if iv1 == 13 or iv1 == 12:
        if PERM <= liv:
            miv1 = max(miv1, iv[PERM] - 1)
        if IVNEED <= liv:
            miv2 = miv1 + max(iv[IVNEED], 0)
        if LASTIV <= liv:
            iv[LASTIV] = miv2
        if liv < miv1:
            iv[1] = 15                                        # 300
            return
        iv[IVNEED] = 0
        iv[LASTV] = max(iv[VNEED], 0) + iv[LMAT] - 1
        iv[VNEED] = 0
        if liv < miv2:
            iv[1] = 15
            return
        if lv < iv[LASTV]:
            iv[1] = 16                                        # 320
            return
    if 12 <= iv1 <= 14:                                       # 30
        if n < 1:
            iv[1] = 81
            return
        if iv1 != 14:                                         # 50
            iv[NEXTIV] = iv[PERM]
            iv[NEXTV] = iv[LMAT]
        if iv1 == 13:
            return
        k = iv[PARSAV] - EPSLON
        _dv7dfl(alg1, lv - k, v, k)
        iv[DTYPE0] = 2 - alg1
        iv[OLDN] = n
    else:
        if n != iv[OLDN]:                                     # 60
            iv[1] = 17
            return
        if not (1 <= iv1 <= 11):                              # 80
            iv[1] = 80
            return
    if iv1 == 14:                                             # 110
        iv1 = 12
    vm, vx = _vm_vx()
    m = 0                                                     # 120
    i = 1
    j = jlim[alg1]
    k = EPSLON
    ndfalt = ndflt[alg1]
    for _ in range(ndfalt):
        vk = v[k]
        if not (vk >= vm[i] and vk <= vx[i]):
            m = k
        k += 1
        i += 1
        if i == j:
            i = ijmp
    if iv[NVDFLT] != ndfalt:
        iv[1] = 51
        return
    if not ((iv[DTYPE] > 0 or v[DINIT] > 0.0) and iv1 == 12):   # 170
        for i in range(1, n + 1):
            if not (d[i] > 0.0):
                m = 18
    if m != 0:                                                # 200
        iv[1] = m
        return
    if pu == 0 or iv[PARPRT] == 0:                            # 210
        return
    raise NotImplementedError("DPARCK printing (PRUNIT != 0; R sets it to 0)")


def _i7shft(n, k, x, xo) -> None:
    if k < 0:
        k1 = -k
        if k1 >= n:
            return
        t = x[xo + n]
        for ii in range(1, n - k1 + 1):
            i = n - ii
            x[xo + i + 1] = x[xo + i]
        x[xo + k1] = t
        return
    if k >= n:
        return
    t = x[xo + k]
    for i in range(k, n):
        x[xo + i] = x[xo + i + 1]
    x[xo + n] = t


def _dv7shf(n, k, x, xo) -> None:
    if k >= n:
        return
    t = x[xo + k]
    for i in range(k, n):
        x[xo + i] = x[xo + i + 1]
    x[xo + n] = t


def _dv7vmp(n, x, xo, y, yo, z, zo, k) -> None:
    if k >= 0:
        for i in range(1, n + 1):
            x[xo + i] = y[yo + i] * z[zo + i]
    else:
        for i in range(1, n + 1):
            x[xo + i] = _dv(y[yo + i], z[zo + i])


def _drldst(p, d, x, xo, x0, x0o) -> float:
    emax = xmax = 0.0
    for i in range(1, p + 1):
        t = abs(d[i] * (x[xo + i] - x0[x0o + i]))
        if emax < t:
            emax = t
        t = d[i] * (abs(x[xo + i]) + abs(x0[x0o + i]))
        if xmax < t:
            xmax = t
    return emax / xmax if xmax > 0.0 else 0.0


def _dl7ivm(n, x, xo, l, lo, y, yo) -> None:
    """Solve L x = y (L packed lower triangle by rows)."""
    for k in range(1, n + 1):
        if y[yo + k] != 0.0:
            break
        x[xo + k] = 0.0
    else:
        return
    j = k * (k + 1) // 2
    x[xo + k] = _dv(y[yo + k], l[lo + j])
    if k >= n:
        return
    for i in range(k + 1, n + 1):
        t = _dd7tpr(i - 1, l, lo + j, x, xo)
        j += i
        x[xo + i] = _dv(y[yo + i] - t, l[lo + j])


def _dl7itv(n, x, xo, l, lo, y, yo) -> None:
    """Solve L' x = y."""
    for i in range(1, n + 1):
        x[xo + i] = y[yo + i]
    i0 = n * (n + 1) // 2
    for ii in range(1, n + 1):
        i = n + 1 - ii
        xi = _dv(x[xo + i], l[lo + i0])
        x[xo + i] = xi
        if i <= 1:
            return
        i0 -= i
        if xi == 0.0:
            continue
        for j in range(1, i):
            x[xo + j] = x[xo + j] - xi * l[lo + i0 + j]


def _dl7tvm(n, x, xo, l, lo, y, yo) -> None:
    """x = L' y. R's compiled code (stats.so dl7tvm_, gfortran assumes X and Y do
    not alias) stores X(I) = 0 *before* loading Y(I): DRMNGB's in-place call
    DL7TVM(N, V(X01), V(L), V(X01)) therefore gives zeros in R. Kept (DESIGN S2)."""
    i0 = 0
    for i in range(1, n + 1):
        x[xo + i] = 0.0
        yi = y[yo + i]
        for j in range(1, i + 1):
            x[xo + j] = x[xo + j] + yi * l[lo + i0 + j]
        i0 += i


def _dl7vml(n, x, xo, l, lo, y, yo) -> None:
    """x = L y."""
    i0 = n * (n + 1) // 2
    for ii in range(1, n + 1):
        i = n + 1 - ii
        i0 -= i
        t = 0.0
        for j in range(1, i + 1):
            t = t + l[lo + i0 + j] * y[yo + j]
        x[xo + i] = t


def _dh2rfg(a, b):
    """Householder 2x2 reflection; returns (DH2RFG, X, Y, Z)."""
    if b == 0.0:
        return a, 0.0, 0.0, 0.0
    t = abs(a) + abs(b)
    a1 = a / t
    b1 = b / t
    c = _sqrt(a1 * a1 + b1 * b1)
    if a1 > 0.0:
        c = -c
    a1 = a1 - c
    z = _dv(b1, a1)
    x = _dv(a1, c)
    y = _dv(b1, c)
    return t * c, x, y, z


def _dh2rfa1(a, ao, b, bo, x, y, z) -> None:
    """DH2RFA with N = 1 (the only use here)."""
    t = a[ao + 1] * x + b[bo + 1] * y
    a[ao + 1] = a[ao + 1] + t
    b[bo + 1] = b[bo + 1] + t * z


def _dq7rsh(k, p, havqtr, qtr, qo, r, ro, w, wo) -> None:
    """Permute column K of the packed upper triangle R to column P, retriangularize."""
    if k >= p:
        return
    km1 = k - 1
    k1 = k * km1 // 2
    _dv7cpy(k, w, wo, r, ro + k1)
    wj = w[wo + k]
    pm1 = p - 1
    j1 = k1 + km1
    for j in range(k, pm1 + 1):
        jm1 = j - 1
        jp1 = j + 1
        if jm1 > 0:
            _dv7cpy(jm1, r, ro + k1, r, ro + j1 + 1)
        j1 = j1 + jp1
        k1 = k1 + j
        a = r[ro + j1]
        b = r[ro + j1 + 1]
        if b == 0.0:
            r[ro + k1] = a
            x = 0.0
            z = 0.0
        else:
            r[ro + k1], x, y, z = _dh2rfg(a, b)
            if j != pm1:
                i1 = j1
                for i in range(jp1, pm1 + 1):
                    i1 = i1 + i
                    _dh2rfa1(r, ro + i1 - 1, r, ro + i1, x, y, z)
            if havqtr:
                _dh2rfa1(qtr, qo + j - 1, qtr, qo + jp1 - 1, x, y, z)
        t = x * wj
        w[wo + j] = wj + t
        wj = t * z
    w[wo + p] = wj
    _dv7cpy(p, r, ro + k1, w, wo)


def _dl7upd(beta, bo, gamma, go, l, lo, lam, lmo, lplus, lpo, n, w, wo, z, zo) -> None:
    """BFGS update of the Cholesky factor: LPLUS = L * (I + ...); L, LPLUS may share storage."""
    nu = 1.0
    eta = 0.0
    if n > 1:
        nm1 = n - 1
        s = 0.0
        for i in range(1, nm1 + 1):
            j = n - i
            wj1 = w[wo + j + 1]
            s = s + wj1 * wj1
            lam[lmo + j] = s
        for j in range(1, nm1 + 1):
            wj = w[wo + j]
            a = nu * z[zo + j] - eta * wj
            theta = 1.0 + a * wj
            s = a * lam[lmo + j]
            lj = _sqrt(theta * theta + a * s)
            if theta > 0.0:
                lj = -lj
            lam[lmo + j] = lj
            b = theta * wj + s
            gamma[go + j] = _dv(b * nu, lj)
            beta[bo + j] = _dv(a - b * eta, lj)
            nu = _dv(-nu, lj)
            eta = _dv(-(eta + _dv(a * a, theta - lj)), lj)
    lam[lmo + n] = 1.0 + (nu * z[zo + n] - eta * w[wo + n]) * w[wo + n]
    np1 = n + 1
    jj = n * (n + 1) // 2
    for k in range(1, n + 1):
        j = np1 - k
        lj = lam[lmo + j]
        ljj = l[lo + jj]
        lplus[lpo + jj] = lj * ljj
        wj = w[wo + j]
        w[wo + j] = ljj * wj
        zj = z[zo + j]
        z[zo + j] = ljj * zj
        if k != 1:
            bj = beta[bo + j]
            gj = gamma[go + j]
            ij = jj + j
            for i in range(j + 1, n + 1):
                lij = l[lo + ij]
                lplus[lpo + ij] = lj * lij + bj * w[wo + i] + gj * z[zo + i]
                w[wo + i] = w[wo + i] + lij * wj
                z[zo + i] = z[zo + i] + lij * zj
                ij = ij + i
        jj = jj - j


def _dw7zbf(l, lo, n, s, so, w, wo, y, yo, z, zo) -> None:
    """W and Z for DL7UPD's BFGS update (Powell's damping)."""
    eps = 0.1
    _dl7tvm(n, w, wo, l, lo, s, so)
    shs = _dd7tpr(n, w, wo, w, wo)
    ys = _dd7tpr(n, y, yo, s, so)
    if ys >= eps * shs:
        cy = _dv(1.0, _sqrt(ys) * _sqrt(shs))
        cs = _dv(1.0, shs)
    else:
        theta = _dv((1.0 - eps) * shs, shs - ys)
        epsrt = math.sqrt(eps)
        cy = _dv(theta, shs * epsrt)
        cs = _dv(1.0 + (theta - 1.0) / epsrt, shs)
    _dl7ivm(n, z, zo, l, lo, y, yo)
    for i in range(1, n + 1):
        z[zo + i] = cy * z[zo + i] - cs * w[wo + i]


def _dd7dog(dig, do, lv, n, nwtstp, no, step, so, v) -> None:
    """Double-dogleg step (V is the whole v list)."""
    nwtnrm = v[DST0]
    rlambd = 1.0
    if nwtnrm > 0.0:
        rlambd = v[RADIUS] / nwtnrm
    gnorm = v[DGNORM]
    ghinvg = 2.0 * v[NREDUC]
    v[GRDFAC] = 0.0
    v[NWTFAC] = 0.0
    if not (rlambd < 1.0):
        v[STPPAR] = 0.0
        v[DSTNRM] = nwtnrm
        v[GTSTEP] = -ghinvg
        v[PREDUC] = v[NREDUC]
        v[NWTFAC] = -1.0
        for i in range(1, n + 1):
            step[so + i] = -nwtstp[no + i]
        return
    v[DSTNRM] = v[RADIUS]                                      # 30
    cf = _dv(gnorm, v[GTHG])
    cfact = cf * cf
    cnorm = gnorm * cfact
    relax = 1.0 - v[BIAS] * (1.0 - _dv(gnorm * cnorm, ghinvg))
    if not (rlambd < relax):
        v[STPPAR] = 1.0 - _dv(rlambd - relax, 1.0 - relax)
        t = -rlambd
        v[GTSTEP] = t * ghinvg
        v[PREDUC] = rlambd * (1.0 - 0.5 * rlambd) * ghinvg
        v[NWTFAC] = t
        for i in range(1, n + 1):
            step[so + i] = t * nwtstp[no + i]
        return
    if not (cnorm < v[RADIUS]):                                # 50
        t = _dv(-v[RADIUS], gnorm)
        v[GRDFAC] = t
        v[STPPAR] = 1.0 + _dv(cnorm, v[RADIUS])
        v[GTSTEP] = -v[RADIUS] * gnorm
        hg = _dv(v[GTHG], gnorm)
        v[PREDUC] = v[RADIUS] * (gnorm - 0.5 * v[RADIUS] * (hg * hg))
        for i in range(1, n + 1):
            step[so + i] = t * dig[do + i]
        return
    ctrnwt = _dv(cfact * relax * ghinvg, gnorm)                # 70
    t1 = ctrnwt - gnorm * (cfact * cfact)
    t2 = v[RADIUS] * _dv(v[RADIUS], gnorm) - gnorm * (cfact * cfact)
    t = relax * nwtnrm
    femnsq = _dv(t, gnorm) * t - ctrnwt - t1
    t = _dv(t2, t1 + _sqrt(t1 * t1 + femnsq * t2))
    t1 = (t - 1.0) * cfact
    v[GRDFAC] = t1
    t2 = -t * relax
    v[NWTFAC] = t2
    v[STPPAR] = 2.0 - t
    v[GTSTEP] = t1 * (gnorm * gnorm) + t2 * ghinvg
    ht = v[GTHG] * t1
    v[PREDUC] = (-t1 * gnorm * ((t2 + 1.0) * gnorm) - t2 * (1.0 + 0.5 * t2) * ghinvg
                 - 0.5 * (ht * ht))
    for i in range(1, n + 1):
        step[so + i] = t1 * dig[do + i] + t2 * nwtstp[no + i]


# DD7DGB reads its local NRED uninitialised when no variable is free on the first
# call of an iteration (PC <= 0 with KA < 0) and stores it in V(NREDUC). In R that
# stack slot holds a heap pointer left by R's evaluator, read as a double: a positive
# subnormal that changes with every process (ASLR), e.g. 0x0.05b6b7d0886ap-1022.
# DA7SST's tests then see a tiny positive NREDUC (relative convergence when
# F0 != 0). Emulated with a fixed positive subnormal (DESIGN S3, TRACK_S_NOTES).
_NRED_UNSET = 5e-310


def _dd7dgb(b, d, dig, dgo, dst, dso, g, go, ipiv, ipo, ka, l, lo, lv, p, pc, nwtst, nwo,
            step, sto, td, tdo, tg, tgo, v, w, wo, x0, x0o) -> int:
    """Simply bounded double-dogleg step; returns KA (in/out)."""
    meps2 = 2.0 * _dr7mdc(3)
    gnorm0 = v[DGNORM]
    v[DSTNRM] = 0.0
    dnwtst = nred = _NRED_UNSET
    if ka >= 0:
        dnwtst = v[DST0]
        nred = v[NREDUC]
    pred = 0.0                                                    # 10
    v[STPPAR] = 0.0
    rad = v[RADIUS]
    gnorm = 0.0
    if pc > 0:
        p1 = pc                                                   # 20
        _dv7cpy(p, td, tdo, d, 0)
        _dv7ipr(p, ipiv, ipo, td, tdo)
        _dv7scp(pc, dst, dso, 0.0)
        _dv7cpy(p, tg, tgo, g, go)
        _dv7ipr(p, ipiv, ipo, tg, tgo)
        while True:                                               # 30
            _dl7ivm(p1, nwtst, nwo, l, lo, tg, tgo)
            ghinvg = _dd7tpr(p1, nwtst, nwo, nwtst, nwo)
            v[NREDUC] = 0.5 * ghinvg
            _dl7itv(p1, nwtst, nwo, l, lo, nwtst, nwo)
            _dv7vmp(p1, step, sto, nwtst, nwo, td, tdo, 1)
            v[DST0] = _dv2nrm(pc, step, sto)
            if ka < 0:
                ka = 0
                dnwtst = v[DST0]
                nred = v[NREDUC]
            v[RADIUS] = rad - v[DSTNRM]                           # 40
            if v[RADIUS] <= 0.0:
                break
            _dv7vmp(p1, dig, dgo, tg, tgo, td, tdo, -1)
            gnorm = _dv2nrm(p1, dig, dgo)
            if gnorm <= 0.0:
                break
            v[DGNORM] = gnorm
            _dv7vmp(p1, dig, dgo, dig, dgo, td, tdo, -1)
            _dl7tvm(p1, w, wo, l, lo, dig, dgo)
            v[GTHG] = _dv2nrm(p1, w, wo)
            ka = ka + 1
            _dd7dog(dig, dgo, lv, p1, nwtst, nwo, step, sto, v)
            t = 1.0
            k = 0
            for i in range(1, p1 + 1):
                j = ipiv[ipo + i]
                x0i = x0[x0o + j] + _dv(dst[dso + i], td[tdo + i])
                xi = x0i + step[sto + i]
                if xi < b[2 * j - 1]:
                    ti = _dv(b[2 * j - 1] - x0i, step[sto + i])    # 50
                    j = -i
                elif xi <= b[2 * j]:
                    continue
                else:
                    ti = _dv(b[2 * j] - x0i, step[sto + i])
                    j = i
                if not (t <= ti):                                 # 60
                    k = j
                    t = ti
            _dv7vmp(p1, step, sto, step, sto, td, tdo, 1)
            _dv2axy(p1, dst, dso, t, step, sto, dst, dso)
            v[DSTNRM] = _dv2nrm(pc, dst, dso)
            t1 = t * v[GRDFAC]
            t2 = t * v[NWTFAC]
            ht = v[GTHG] * t1
            pred = (pred - t1 * gnorm * ((t2 + 1.0) * gnorm) - t2 * (1.0 + 0.5 * t2) * ghinvg
                    - 0.5 * (ht * ht))
            if k == 0:
                break
            _dl7vml(p1, w, wo, l, lo, w, wo)
            t2 = 1.0 - t2
            for i in range(1, p1 + 1):
                tg[tgo + i] = t2 * tg[tgo + i] - t1 * w[wo + i]
            p1m1 = p1 - 1
            j = abs(k)
            if j != p1:
                _dq7rsh(j, p1, False, tg, tgo, l, lo, w, wo)
                _i7shft(p1, j, ipiv, ipo)
                _dv7shf(p1, j, tg, tgo)
                _dv7shf(p1, j, td, tdo)
                _dv7shf(p1, j, dst, dso)
            if k < 0:                                             # 90
                ipiv[ipo + p1] = -ipiv[ipo + p1]
            p1 = p1m1
            if p1 <= 0:
                break
        _dv7scp(p, step, sto, 0.0)                                # 100
        for i in range(1, pc + 1):
            j = abs(ipiv[ipo + i])
            step[sto + j] = _dv(dst[dso + i], td[tdo + i])
        if p1 < pc:
            _dv2axy(p, td, tdo, 1.0, step, sto, x0, x0o)
            for i in range(p1 + 1, pc + 1):
                j = ipiv[ipo + i]
                t = meps2
                if j <= 0:
                    t = -t
                    j = -j
                    ipiv[ipo + i] = j
                t = t * _max(abs(td[tdo + j]), abs(x0[x0o + j]))  # 120
                step[sto + j] = step[sto + j] + t
    else:
        dnwtst = 0.0
        _dv7scp(p, step, sto, 0.0)
    v[DGNORM] = gnorm0                                            # 140
    v[NREDUC] = nred
    v[PREDUC] = pred
    v[RADIUS] = rad
    v[DST0] = dnwtst
    v[GTSTEP] = _dd7tpr(p, step, sto, g, go)
    return ka


def _da7sst(iv, liv, lv, v) -> None:
    """Assess candidate step, set the trust-region radius and convergence codes."""
    nfc = iv[NFCALL]
    iv[SWITCH] = 0
    iv[RESTOR] = 0
    rfac1 = 1.0
    goodx = True
    i = iv[IRC]
    if 1 <= i <= 12:
        lab = {1: 20, 2: 30, 3: 10, 4: 10, 5: 40, 6: 280, 7: 220, 8: 220, 9: 220, 10: 220,
               11: 220, 12: 170}[i]
    else:
        iv[IRC] = 13
        return
    while True:
        if lab == 10:
            iv[STAGE] = 1
            iv[RADINC] = 0
            v[FLSTGD] = v[F0]
            if iv[TOOBIG] == 0:
                lab = 110
                continue
            iv[STAGE] = -1
            iv[XIRC] = i
            lab = 60
            continue
        if lab == 20:
            if iv[MODEL] != iv[MLSTGD]:
                lab = 30
                continue
            iv[STAGE] = iv[STGLIM]
            iv[RADINC] = -1
            lab = 110
            continue
        if lab == 30:
            iv[STAGE] = iv[STAGE] + 1
            lab = 40
        if lab == 40:
            if iv[STAGE] > 0:
                lab = 50
            else:
                if iv[TOOBIG] != 0:
                    lab = 60
                    continue
                iv[STAGE] = -iv[STAGE]
                i = iv[XIRC]
                lab = {1: 20, 2: 30, 3: 110, 4: 110, 5: 70}.get(i, 50)
                continue
        if lab == 50:
            if iv[TOOBIG] == 0:
                lab = 70
                continue
            iv[TOOBIG] = 0
            if iv[RADINC] > 0:
                lab = 80
                continue
            iv[STAGE] = -iv[STAGE]
            iv[XIRC] = iv[IRC]
            lab = 60
        if lab == 60:
            iv[TOOBIG] = 0
            v[RADFAC] = v[DECFAC]
            iv[RADINC] = iv[RADINC] - 1
            iv[IRC] = 5
            iv[RESTOR] = 1
            v[F] = v[FLSTGD]
            return
        if lab == 70:
            if v[F] < v[FLSTGD]:
                lab = 110
                continue
            if iv[MODEL] != iv[MLSTGD]:
                iv[MODEL] = iv[MLSTGD]
                iv[SWITCH] = 1
            lab = 80
        if lab == 80:
            if v[FLSTGD] >= v[F0]:
                lab = 110
                continue
            if iv[STAGE] < iv[STGLIM]:
                goodx = False
            elif nfc < iv[NFGCAL] + iv[STGLIM] + 2:
                goodx = False
            elif iv[SWITCH] != 0:
                goodx = False
            iv[RESTOR] = 3
            v[F] = v[FLSTGD]
            v[PREDUC] = v[PLSTGD]
            v[GTSTEP] = v[GTSLST]
            if iv[SWITCH] == 0:
                rfac1 = _dv(v[DSTNRM], v[DSTSAV])
            v[DSTNRM] = v[DSTSAV]
            if goodx:
                v[FDIF] = v[F0] - v[F]
                iv[IRC] = 4
                v[RADFAC] = rfac1
                return
            nfc = iv[NFGCAL]
            lab = 110
        if lab == 110:
            v[FDIF] = v[F0] - v[F]
            if v[FDIF] > v[TUNER2] * v[PREDUC] or iv[RADINC] > 0:
                lab = 140
                continue
            if not (v[F] < v[F0]):
                iv[MLSTGD] = iv[MODEL]
                v[FLSTGD] = v[F]
                v[F] = v[F0]
                iv[RESTOR] = 1
            else:
                iv[NFGCAL] = nfc                                  # 120
            iv[IRC] = 1                                           # 130
            if not (iv[STAGE] < iv[STGLIM]):
                iv[IRC] = 5
                iv[RADINC] = iv[RADINC] - 1
            lab = 160
        if lab == 140:
            iv[NFGCAL] = nfc
            rfac1 = 1.0
            v[DSTSAV] = v[DSTNRM]
            if v[FDIF] > v[PREDUC] * v[TUNER1]:
                lab = 190
                continue
            if iv[STAGE] >= iv[STGLIM]:
                iv[IRC] = 4                                       # 150
            else:
                iv[IRC] = 2
            lab = 160
        if lab == 160:
            iv[XIRC] = iv[IRC]
            emax = v[GTSTEP] + v[FDIF]
            v[RADFAC] = 0.5 * rfac1
            if emax < v[GTSTEP]:
                v[RADFAC] = rfac1 * _max(v[RDFCMN], _dv(0.5 * v[GTSTEP], emax))
            lab = 170
        if lab == 170:
            if v[RELDX] <= v[XFTOL]:
                iv[IRC] = 12                                      # 180
                lab = 240
                continue
            iv[IRC] = iv[XIRC]
            lab = 200 if v[F] < v[F0] else 230
            continue
        if lab == 190:
            if (v[FDIF] < (-v[TUNER3] * v[GTSTEP]) or iv[RADINC] < 0 or iv[RESTOR] == 1
                    or iv[RESTOR] == 3):
                lab = 210
                continue
            v[RADFAC] = v[RDFCMX]
            gts = v[GTSTEP]
            if v[FDIF] < (_dv(0.5, v[RADFAC]) - 1.0) * gts:
                v[RADFAC] = _max(v[INCFAC], _dv(0.5 * gts, gts + v[FDIF]))
            iv[IRC] = 4
            if v[STPPAR] == 0.0:
                lab = 230
                continue
            if v[DST0] >= 0.0 and (v[DST0] < 2.0 * v[DSTNRM] or v[NREDUC] < 1.2 * v[FDIF]):
                lab = 230
                continue
            iv[IRC] = 5
            iv[RADINC] = iv[RADINC] + 1
            lab = 200
        if lab == 200:
            v[FLSTGD] = v[F]
            iv[MLSTGD] = iv[MODEL]
            if iv[RESTOR] == 0:
                iv[RESTOR] = 2
            v[DSTSAV] = v[DSTNRM]
            iv[NFGCAL] = nfc
            v[PLSTGD] = v[PREDUC]
            v[GTSLST] = v[GTSTEP]
            lab = 230
            continue
        if lab == 210:
            v[RADFAC] = 1.0
            iv[IRC] = 3
            lab = 230
            continue
        if lab == 220:
            iv[IRC] = iv[XIRC]
            if not (v[DSTSAV] >= 0.0):
                iv[IRC] = 12
            lab = 240
            continue
        if lab == 230:
            iv[XIRC] = iv[IRC]
            lab = 240
        if lab == 240:
            if iv[RESTOR] == 1 and v[FLSTGD] < v[F0]:
                iv[RESTOR] = 3
            if abs(v[F]) < v[AFCTOL]:
                iv[IRC] = 10
            if 0.5 * v[FDIF] > v[PREDUC]:
                return
            emax = v[RFCTOL] * abs(v[F0])
            emaxs = v[SCTOL] * abs(v[F0])
            if v[PREDUC] <= emaxs and (v[DSTNRM] > v[LMAXS] or v[STPPAR] == 0.0):
                iv[IRC] = 11
            if not (v[DST0] < 0.0):
                i = 0
                if ((v[NREDUC] > 0.0 and v[NREDUC] <= emax)
                        or (v[NREDUC] == 0.0 and v[PREDUC] == 0.0)):
                    i = 2
                if v[STPPAR] == 0.0 and v[RELDX] <= v[XCTOL] and goodx:
                    i = i + 1
                if i > 0:
                    iv[IRC] = i + 6
            # 250
            if iv[IRC] > 5 and iv[IRC] != 12:
                return
            if v[STPPAR] == 0.0:
                return
            if not (v[DSTNRM] > v[LMAXS]):
                if v[PREDUC] >= emaxs:
                    return
                if v[DST0] > 0.0 and 0.5 * v[DST0] <= v[LMAXS]:
                    return
            else:
                if 0.5 * v[DSTNRM] <= v[LMAXS]:                   # 260
                    return
                xmax = _dv(v[LMAXS], v[DSTNRM])
                if xmax * (2.0 - xmax) * v[PREDUC] >= emaxs:
                    return
            if v[NREDUC] < 0.0:                                   # 270
                lab = 290
                continue
            v[GTSLST] = v[GTSTEP]
            v[DSTSAV] = v[DSTNRM]
            if iv[IRC] == 12:
                v[DSTSAV] = -v[DSTSAV]
            v[PLSTGD] = v[PREDUC]
            i = iv[RESTOR]
            iv[RESTOR] = 2
            if i == 3:
                iv[RESTOR] = 0
            iv[IRC] = 6
            return
        if lab == 280:
            v[GTSTEP] = v[GTSLST]
            v[DSTNRM] = abs(v[DSTSAV])
            iv[IRC] = iv[XIRC]
            if v[DSTSAV] <= 0.0:
                iv[IRC] = 12
            v[NREDUC] = -v[PREDUC]
            v[PREDUC] = v[PLSTGD]
            iv[RESTOR] = 3
            lab = 290
        if lab == 290:
            if -v[NREDUC] <= v[SCTOL] * abs(v[F0]):
                iv[IRC] = 11
            return


def _ds3grd(alpha, ao, b, d, eta0, fx, g, go, irc, p, w, wo, x):
    """Finite-difference gradient (forward/central), reverse communication.
    Returns (FX, IRC) (both in/out in the Fortran)."""
    FH, FX0, HSAVE, XISAVE = 3, 4, 5, 6
    c2000, hmax0, hmin0, p002 = 2.0e3, 0.02, 5.0e1, 0.002
    if irc < 0:
        lab = 80
    elif irc > 0:
        lab = 210
    else:
        w[wo + 1] = _dr7mdc(3)
        w[wo + 2] = math.sqrt(w[wo + 1])
        w[wo + FX0] = fx
        lab = 20
    while True:
        if lab == 20:
            i = abs(irc) + 1
            if i > p:
                irc = 0                                           # 220
                fx = w[wo + FX0]                                  # 230
                return fx, irc
            irc = i
            if not (b[2 * i - 1] < b[2 * i]):
                g[go + i] = 0.0
                continue
            afx = abs(w[wo + FX0])                                # 30
            machep = w[wo + 1]
            h0 = w[wo + 2]
            hmin = hmin0 * machep
            xi = x[i]
            w[wo + XISAVE] = xi
            axi = abs(xi)
            axibar = _max(axi, _dv(1.0, d[i]))
            gi = g[go + i]
            agi = abs(gi)
            eta = abs(eta0)
            if afx > 0.0:
                eta = _max(eta, agi * axi * machep / afx)
            alphai = alpha[ao + i]
            if alphai == 0.0:
                h = axibar                                        # 130
                lab = 150
            elif gi == 0.0 or fx == 0.0:
                h = h0 * axibar                                   # 140
                lab = 150
            else:
                afxeta = afx * eta
                aai = abs(alphai)
                if gi * gi <= afxeta * aai:
                    h = 2.0 * (afxeta * agi) ** (1.0 / 3.0) * aai ** (-2.0 / 3.0)   # 40
                    h = h * (1.0 - _dv(2.0 * agi, 3.0 * aai * h + 4.0 * agi))
                else:
                    h = 2.0 * _sqrt(afxeta / aai)
                    h = h * (1.0 - _dv(aai * h, 3.0 * aai * h + 4.0 * agi))
                h = _max(h, hmin * axibar)                        # 50
                if aai * h <= p002 * agi:
                    if h >= hmax0 * axibar:                       # 120
                        h = h0 * axibar
                    if alphai * gi < 0.0:
                        h = -h
                    lab = 150
                else:
                    discon = c2000 * afxeta
                    h = _dv(discon, agi + _sqrt(gi * gi + aai * discon))
                    h = _max(h, hmin * axibar)
                    if h >= hmax0 * axibar:
                        h = axibar * h0 ** (2.0 / 3.0)
                    xih = xi + h
                    if xi - h < b[2 * i - 1]:
                        if xi + 2.0 * h > b[2 * i]:               # 60
                            lab = 190
                            continue
                        irc = -(i + p)                            # 70
                        lab = 200
                        continue
                    irc = -i
                    if xih <= b[2 * i]:
                        lab = 200
                        continue
                    h = -h
                    xih = xi + h
                    if xi + 2.0 * h < b[2 * i - 1]:
                        lab = 190
                        continue
                    irc = -(i + p)                                # 70
                    lab = 200
                    continue
            if lab == 150:
                hit = False
                while True:                                       # 160
                    xih = xi + h
                    if (xih <= b[2 * i]) if h > 0.0 else (xih >= b[2 * i - 1]):   # 170
                        lab = 200
                        break
                    if hit:                                       # 180
                        lab = 190
                        break
                    hit = True
                    h = -h
                continue
        if lab == 80:
            i = -irc
            if i <= p:
                h = -w[wo + HSAVE]                                # 100
                if h > 0.0:
                    g[go + i] = _dv(w[wo + FH] - fx, 2.0 * h)     # 110
                    x[i] = w[wo + XISAVE]
                    lab = 20
                    continue
                w[wo + FH] = fx
                xih = w[wo + XISAVE] + h
                lab = 200
                continue
            i = i - p
            if i > p:
                i = i - p                                         # 90
                g[go + i] = _dv(4.0 * w[wo + FH] - fx - 3.0 * w[wo + FX0], w[wo + HSAVE])
                irc = i
                x[i] = w[wo + XISAVE]
                lab = 20
                continue
            w[wo + FH] = fx
            h = 2.0 * w[wo + HSAVE]
            xih = w[wo + XISAVE] + h
            irc = irc - p
            lab = 200
            continue
        if lab == 190:
            irc = i + p
            fx = w[wo + FX0]                                      # 230
            return fx, irc
        if lab == 200:
            x[i] = xih
            w[wo + HSAVE] = h
            return fx, irc
        if lab == 210:
            g[go + irc] = _dv(fx - w[wo + FX0], w[wo + HSAVE])
            x[irc] = w[wo + XISAVE]
            lab = 20
            continue


def _drmngb(b, d, fx, g, go, iv, liv, lv, n, v, x) -> None:
    """DRMNGB: simply bounded secant (BFGS) minimization, reverse communication."""
    i = iv[1]
    if i == 1:
        lab = 70
    elif i == 2:
        lab = 80
    else:
        if iv[1] == 0:
            Rf_divset(2, iv, liv, lv, v)
        if 12 <= iv[1] <= 13:
            iv[VNEED] = iv[VNEED] + n * (n + 19) // 2
            iv[IVNEED] = iv[IVNEED] + n
        _dparck(2, d, iv, liv, lv, n, v)                          # 10
        i = iv[1] - 2
        if i > 12:
            return
        # computed GO TO; out of range falls through to 20
        lab = 250 if 1 <= i <= 6 else 190 if i in (7, 9) else 150 if i == 8 else \
            30 if i == 12 else 20
    rstrst = 0
    while True:
        if lab == 20:
            l = iv[LMAT]
            iv[X0] = l + n * (n + 1) // 2
            iv[STEP] = iv[X0] + 2 * n
            iv[STLSTG] = iv[STEP] + 2 * n
            iv[NWTSTP] = iv[STLSTG] + n
            iv[DG] = iv[NWTSTP] + 2 * n
            iv[NEXTV] = iv[DG] + 2 * n
            iv[NEXTIV] = iv[PERM] + n
            if iv[1] == 13:
                iv[1] = 14
                return
            lab = 30
        if lab == 30:
            iv[NITER] = 0
            iv[NFCALL] = 1
            iv[NGCALL] = 1
            iv[NFGCAL] = 1
            iv[MODE] = -1
            iv[MODEL] = 1
            iv[STGLIM] = 1
            iv[TOOBIG] = 0
            iv[CNVCOD] = 0
            iv[RADINC] = 0
            iv[NC] = n
            v[RAD0] = 0.0
            ipi = iv[PERM]
            bad = False
            for i in range(1, n + 1):
                iv[ipi] = i
                ipi += 1
                if b[2 * i - 1] > b[2 * i]:
                    bad = True
                    break
            if bad:
                iv[1] = 82                                        # 410
                lab = 430
                continue
            if v[DINIT] >= 0.0:
                _dv7scp(n, d, 0, v[DINIT])
            if iv[INITH] == 1:
                l = iv[LMAT]
                _dv7scp(n * (n + 1) // 2, v, l - 1, 0.0)
                k = l - 1
                for i in range(1, n + 1):
                    k = k + i
                    t = d[i]
                    if t <= 0.0:
                        t = 1.0
                    v[k] = t
            iv[1] = 1                                             # 60
            lab = 440
            continue
        if lab == 70:
            v[F] = fx
            if iv[MODE] >= 0:
                lab = 250
                continue
            v[F0] = fx
            iv[1] = 2
            if iv[TOOBIG] == 0:
                return
            iv[1] = 63
            lab = 430
            continue
        if lab == 80:
            if iv[TOOBIG] != 0:
                iv[1] = 65
                lab = 430
                continue
            ipi = iv[PERM]                                        # 90
            ipn = ipi + n
            n1 = n
            np1 = n + 1
            l = iv[LMAT]
            w1 = iv[NWTSTP] + n
            k = n - iv[NC]
            for i in range(1, n + 1):
                ipn = ipn - 1
                j = iv[ipn]
                if not (b[2 * j - 1] >= b[2 * j]):
                    xi = x[j]
                    gi = g[go + j]
                    if not ((xi <= b[2 * j - 1] and gi > 0.0) or (xi >= b[2 * j] and gi < 0.0)):
                        if i <= k:
                            iv[CNVCOD] = 0
                        continue
                i1 = np1 - i                                      # 100
                if i1 < n1:
                    _i7shft(n1, i1, iv, ipi - 1)
                    _dq7rsh(i1, n1, False, g, go, v, l - 1, v, w1 - 1)
                n1 = n1 - 1                                       # 110
            iv[NC] = n1
            v[DGNORM] = 0.0
            if n1 > 0:
                dg1 = iv[DG]
                _dv7vmp(n, v, dg1 - 1, g, go, d, 0, -1)
                _dv7ipr(n, iv, ipi - 1, v, dg1 - 1)
                v[DGNORM] = _dv2nrm(n1, v, dg1 - 1)
            if iv[CNVCOD] != 0:                                   # 130
                lab = 420
                continue
            if iv[MODE] == 0:
                lab = 370
                continue
            v[RADIUS] = v[LMAX0]
            iv[MODE] = 0
            lab = 140
        if lab == 140:
            _ditsum(d, g, go, iv, liv, lv, n, v, x)
            lab = 150
        if lab == 150:
            k = iv[NITER]
            if k >= iv[MXITER]:
                iv[1] = 10
                lab = 430
                continue
            lab = 160
        if lab == 160:
            iv[NITER] = k + 1
            if k != 0:
                t = v[RADFAC] * v[DSTNRM]
                if v[RADFAC] < 1.0 or t > v[RADIUS]:
                    v[RADIUS] = t
            x01 = iv[X0]                                          # 170
            v[F0] = v[F]
            iv[IRC] = 4
            iv[KAGQT] = -1
            _dv7cpy(n, v, x01 - 1, x, 0)
            lab = 180
        if lab == 180:
            lab = 200                                             # STOPX() is .FALSE. in R
        if lab == 190:
            if not (v[F] >= v[F0]):
                v[RADFAC] = 1.0
                k = iv[NITER]
                lab = 160
                continue
            lab = 200
        if lab == 200:
            if not (iv[NFCALL] < iv[MXFCAL]):
                iv[1] = 9
                if v[F] >= v[F0]:                                 # 210
                    lab = 430
                    continue
                iv[CNVCOD] = iv[1]
                lab = 360
                continue
            lab = 220
        if lab == 220:
            step1 = iv[STEP]
            dg1 = iv[DG]
            nwtst1 = iv[NWTSTP]
            w1 = nwtst1 + n
            dstep1 = step1 + n
            ipi = iv[PERM]
            l = iv[LMAT]
            tg1 = dg1 + n
            x01 = iv[X0]
            td1 = x01 + n
            iv[KAGQT] = _dd7dgb(b, d, v, dg1 - 1, v, dstep1 - 1, g, go, iv, ipi - 1, iv[KAGQT],
                                v, l - 1, lv, n, iv[NC], v, nwtst1 - 1, v, step1 - 1, v, td1 - 1,
                                v, tg1 - 1, v, v, w1 - 1, v, x01 - 1)
            if iv[IRC] == 6:
                if iv[RESTOR] != 2:
                    lab = 250
                    continue
                rstrst = 2
                lab = 260
                continue
            iv[TOOBIG] = 0                                        # 230
            if v[DSTNRM] <= 0.0:
                lab = 250
                continue
            if iv[IRC] == 5 and not (v[RADFAC] <= 1.0) and not (v[PREDUC] > 1.2 * v[FDIF]):
                if iv[RESTOR] != 2:
                    lab = 250
                    continue
                rstrst = 0
                lab = 260
                continue
            _dv2axy(n, x, 0, 1.0, v, step1 - 1, v, x01 - 1)       # 240
            iv[NFCALL] = iv[NFCALL] + 1
            iv[1] = 1
            lab = 440
            continue
        if lab == 250:
            rstrst = 3
            lab = 260
        if lab == 260:
            x01 = iv[X0]
            v[RELDX] = _drldst(n, d, x, 0, v, x01 - 1)
            _da7sst(iv, liv, lv, v)
            step1 = iv[STEP]
            lstgst = iv[STLSTG]
            i = iv[RESTOR] + 1
            if i == 2:
                _dv7cpy(n, x, 0, v, x01 - 1)                      # 270
            elif i == 3:
                _dv7cpy(n, v, lstgst - 1, x, 0)                   # 280
            elif i == 4:
                _dv7cpy(n, x, 0, v, lstgst - 1)                   # 290
                _dv2axy(n, v, step1 - 1, -1.0, v, x01 - 1, x, 0)
                v[RELDX] = _drldst(n, d, x, 0, v, x01 - 1)
                iv[RESTOR] = rstrst
            k = iv[IRC]                                           # 300
            if k in (2, 3, 4):
                lab = 340
            elif k == 6:
                v[RADIUS] = v[LMAXS]                              # 320
                lab = 220
            elif 7 <= k <= 12:
                lab = 330
            elif k == 13:
                iv[1] = 64                                        # 400
                lab = 430
            elif k == 14:
                lab = 370
            else:                    # 1, 5, and the computed GO TO's fall-through: 310
                v[RADIUS] = v[RADFAC] * v[DSTNRM]
                lab = 180
            continue
        if lab == 330:
            iv[CNVCOD] = k - 4
            if v[F] >= v[F0] or iv[XIRC] == 14:
                lab = 420
                continue
            iv[XIRC] = 14
            lab = 340
        if lab == 340:
            x01 = iv[X0]
            step1 = iv[STEP]
            _dv2axy(n, v, step1 - 1, -1.0, v, x01 - 1, x, 0)
            if iv[IRC] == 3:
                ipi = iv[PERM]
                _dv7cpy(n, v, x01 - 1, v, step1 - 1)
                _dv7ipr(n, iv, ipi - 1, v, x01 - 1)
                l = iv[LMAT]
                _dl7tvm(n, v, x01 - 1, v, l - 1, v, x01 - 1)
                _dl7vml(n, v, x01 - 1, v, l - 1, v, x01 - 1)
                temp0 = iv[STLSTG] - 1
                for i in range(1, n + 1):
                    j = iv[ipi]
                    ipi += 1
                    v[temp0 + j] = v[x01]
                    x01 += 1
            lab = 360
        if lab == 360:
            g01 = iv[NWTSTP] + n
            _dv7cpy(n, v, g01 - 1, g, go)
            iv[NGCALL] = iv[NGCALL] + 1
            iv[TOOBIG] = 0
            iv[1] = 2
            return
        if lab == 370:
            g01 = iv[NWTSTP] + n
            _dv2axy(n, v, g01 - 1, -1.0, v, g01 - 1, g, go)
            step1 = iv[STEP]
            temp1 = iv[STLSTG]
            if iv[IRC] == 3:
                _dv2axy(n, v, temp1 - 1, -1.0, v, g01 - 1, v, temp1 - 1)
                _dv7vmp(n, v, temp1 - 1, v, temp1 - 1, d, 0, -1)
                if (_dv2nrm(n, v, temp1 - 1) <= v[DGNORM] * v[TUNER4]
                        or not (_dd7tpr(n, g, go, v, step1 - 1) >= v[GTSTEP] * v[TUNER5])):
                    v[RADFAC] = v[INCFAC]                         # 380
            w1 = iv[NWTSTP]                                       # 390
            z = iv[X0]
            l = iv[LMAT]
            ipi = iv[PERM]
            _dv7ipr(n, iv, ipi - 1, v, step1 - 1)
            _dv7ipr(n, iv, ipi - 1, v, g01 - 1)
            _dw7zbf(v, l - 1, n, v, step1 - 1, v, w1 - 1, v, g01 - 1, v, z - 1)
            _dl7upd(v, temp1 - 1, v, step1 - 1, v, l - 1, v, g01 - 1, v, l - 1, n, v, w1 - 1,
                    v, z - 1)
            iv[1] = 2
            lab = 140
            continue
        if lab == 420:
            iv[1] = iv[CNVCOD]
            iv[CNVCOD] = 0
            lab = 430
        if lab == 430:
            _ditsum(d, g, go, iv, liv, lv, n, v, x)
            return
        if lab == 440:
            for i in range(1, n + 1):
                if x[i] < b[2 * i - 1]:
                    x[i] = b[2 * i - 1]
                if x[i] > b[2 * i]:
                    x[i] = b[2 * i]
            return


def _drmnfb(b, d, fx, iv, liv, lv, p, v, x) -> None:
    """DRMNFB: DRMNGB with finite-difference gradients (DS3GRD). ``fx`` is a value
    (port.c's nlminb_iterate passes the address of its own copy)."""
    iv1 = iv[1]
    if iv1 == 1:
        lab = 10
    elif iv1 == 2:
        lab = 50
    else:
        if iv[1] == 0:
            Rf_divset(2, iv, liv, lv, v)
        iv1 = iv[1]
        if iv1 == 12 or iv1 == 13:
            iv[VNEED] = iv[VNEED] + 2 * p + 6
        if iv1 == 14 or 2 < iv1 < 12:
            lab = 10
        else:
            g1 = 1
            if iv1 == 12:
                iv[1] = 13
            lab = 20
    while True:
        if lab == 10:
            g1 = iv[G]
            lab = 20
        if lab == 20:
            _drmngb(b, d, fx, v, g1 - 1, iv, liv, lv, p, v, x)
            if iv[1] < 2:
                return
            if iv[1] > 2:
                lab = 80
            else:
                # compute gradient: alpha = diag(L L') in the original order
                if iv[NITER] == 0:
                    _dv7scp(p, v, g1 - 1, 0.0)
                j = iv[LMAT]
                alpha0 = g1 - p - 1
                ipi = iv[PERM]
                for i in range(1, p + 1):
                    k = alpha0 + iv[ipi]
                    v[k] = _dd7tpr(i, v, j - 1, v, j - 1)
                    ipi += 1
                    j += i
                iv[NGCALL] = iv[NGCALL] - 1       # undo DRMNGB's increment
                iv[SGIRC] = 0
                fx = v[F]
                lab = 60
        if lab == 50:
            if iv[TOOBIG] != 0:
                lab = 10
                continue
            lab = 60
        if lab == 60:
            g1 = iv[G]
            alpha = g1 - p
            w = alpha - 6
            fx, iv[SGIRC] = _ds3grd(v, alpha - 1, b, d, v[ETA0], fx, v, g1 - 1, iv[SGIRC], p,
                                    v, w - 1, x)
            i = iv[SGIRC]
            if i == 0:
                lab = 10
                continue
            if i <= p:
                iv[NGCALL] = iv[NGCALL] + 1
                return
            iv[TOOBIG] = 1
            lab = 10
            continue
        if lab == 80:
            if iv[1] != 14:
                return
            iv[G] = iv[NEXTV] + p + 6
            iv[NEXTV] = iv[G] + p
            if iv1 != 13:
                lab = 10
                continue
            return


# ---- R: nlminb.R ------------------------------------------------------------------

def port_msg(iv1: int) -> str:
    return {3: "X-convergence (3)", 4: "relative convergence (4)",
            5: "both X-convergence and relative convergence (5)",
            6: "absolute function convergence (6)", 7: "singular convergence (7)",
            8: "false convergence (8)",
            9: "function evaluation limit reached without convergence (9)",
            10: "iteration limit reached without convergence (10)",
            14: "storage only has been allocated (14)", 15: "LIV too small (15)",
            16: "LV too small (16)", 63: "fn cannot be computed at initial par (63)",
            65: "gr cannot be computed at initial par (65)",
            300: "initial par violates constraints"}.get(
                iv1, "See PORT documentation.  Code (%d)" % iv1)


# names(port_cpos) and positions; the first 4 go to iv[], the rest to v[]
PORT_CPOS = {"eval.max": 17, "iter.max": 18, "trace": 19, "maxiter": 18, "abs.tol": 31,
             "rel.tol": 32, "x.tol": 33, "xf.tol": 34, "step.min": 35, "step.max": 36,
             "sing.tol": 37, "scale.init": 38, "diff.g": 42}


def pmatch(x: list[str], table: list[str]) -> list[int | None]:
    """R's pmatch(x, table) (duplicates.ok = FALSE): exact matches first, then
    unique partial matches among the unused entries; 0-based, None = NA."""
    used = [False] * len(table)
    ans: list[int | None] = [None] * len(x)
    for i, s in enumerate(x):
        for j, t in enumerate(table):
            if not used[j] and s == t:
                ans[i] = j
                used[j] = True
                break
    for i, s in enumerate(x):
        if ans[i] is not None or s == "":
            continue
        hits = [j for j, t in enumerate(table) if not used[j] and t.startswith(s)]
        if len(hits) == 1:
            ans[i] = hits[0]
            used[hits[0]] = True
    return ans


def nlminb(start, objective: Callable, gradient=None, hessian=None, scale=1.0,
           control: Mapping = {}, lower=-_INF, upper=_INF) -> dict:
    """stats::nlminb (R 4.5.3) for problems with at least one finite bound and no
    derivatives. Returns R's list as a dict: par, objective, convergence,
    iterations, evaluations ({"function", "gradient"}), message. Control names are
    R's (``eval.max``, ``rel.tol``, ...; partial matching as R's pmatch)."""
    par = np.array(start, dtype=np.float64).reshape(-1)
    n = par.size
    iv = [0] * (78 + 3 * n + 1)
    v = [0.0] * (130 + (n * (n + 27)) // 2 + 1)
    liv, lv = len(iv) - 1, len(v) - 1
    Rf_divset(2, iv, liv, lv, v)                       # .Call(C_port_ivset, 2, iv, v)
    if len(control):
        nms = list(control)
        names = list(PORT_CPOS)
        pos = pmatch(nms, names)
        nap = [p is None for p in pos]
        if any(nap):
            # ngettext(length(nap), ...): length of the whole logical vector (R's own)
            word = "element named" if len(nap) == 1 else "elements named"
            warnings.warn("unrecognized control %s %s ignored"
                          % (word, ", ".join("\u2018%s\u2019" % s for s, a in zip(nms, nap) if a)))
        for nm, p in zip(nms, pos):
            if p is None:
                continue
            val = control[nm]
            if p < 4:
                iv[PORT_CPOS[names[p]]] = int(val)       # as.integer (truncates)
            else:
                v[PORT_CPOS[names[p]]] = float(val)
    if gradient is not None or hessian is not None:
        raise NotImplementedError("nlminb with gradient/hessian (PORT DRMNGB/DRMNHB)")
    lower = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper, dtype=np.float64).reshape(-1)
    if not (np.any(lower != -_INF) or np.any(upper != _INF)):
        raise NotImplementedError("nlminb without finite bounds (PORT DRMNF)")
    low = np.resize(lower, n)                           # rep_len
    upp = np.resize(upper, n)
    if n < 1:
        raise ValueError("'d' must be a nonempty numeric (double) vector")
    d = [0.0] + [float(s) for s in np.resize(np.asarray(scale, dtype=np.float64), n)]
    b = [0.0] * (2 * n + 1)
    for i in range(n):
        b[2 * i + 1] = float(low[i])
        b[2 * i + 2] = float(upp[i])
    x = [0.0] + [float(t) for t in par]
    fx = _INF
    while True:                                         # port.c port_nlminb
        _drmnfb(b, d, fx, iv, liv, lv, n, v, x)
        fx = float(np.asarray(objective(np.array(x[1:], dtype=np.float64))).reshape(-1)[0])
        if math.isnan(fx):
            warnings.warn("NA/NaN function evaluation")
            fx = _INF
        if iv[1] >= 3:
            break
    iv1 = iv[1]
    if 19 <= iv1 <= 43:
        hits = [k for k, p in PORT_CPOS.items() if p == iv1]
        message = ("'control' component '%s' = %g, is out of range" % (hits[0], v[iv1]) if hits
                   else "V[IV[1]] = V[%d] = %g is out of range (see PORT docu.)" % (iv1, v[iv1]))
    else:
        message = port_msg(iv1)
    return {"par": np.array(x[1:], dtype=np.float64), "objective": v[F],
            "convergence": 0 if 3 <= iv1 <= 6 else 1, "iterations": iv[NITER],
            "evaluations": {"function": iv[NFCALL], "gradient": iv[NGCALL]},
            "message": message}


def nlminbwrap(par, fn: Callable, lower, upper, control: Mapping = {}) -> dict:
    """lme4 2.0-6 utilities.R ``nlminbwrap``: ``maxfun`` -> ``eval.max``; R's list
    (par, fval, conv, message; no feval, so lmer's optinfo$feval is NA)."""
    control = dict(control)
    if control.get("maxfun") is not None:
        control["eval.max"] = control["maxfun"]
        del control["maxfun"]
    res = nlminb(par, fn, gradient=None, hessian=None, scale=1, lower=lower, upper=upper,
                 control=control)
    return {"par": res["par"], "fval": res["objective"], "conv": res["convergence"],
            "message": res["message"]}
