"""Diagnostics of a fitted ``LmerMod`` (Track N, WP-DIAG), ported from R:
``hatvalues``, ``cooks.distance``, ``rstudent``, ``rePCA``; and the Matrix /
CHOLMOD operations they (and ``ranef(condVar=TRUE)`` with several terms per
factor) go through, in R's operation order so results are R's bit for bit.

Sources:
  lme4 2.0-6   R/lmer.R hatvalues.merMod (1676-1708); R/methods.R
               cooks.distance.merMod (175-183), rstudent.merMod (207-214);
               R/rePCA.R; R/utilities.R condVar (702-718)
  Matrix 1.7-5 src/solve.c CHMfactor_solve, denseLU_solve; src/matmult.c
               R_sparse_matmult, dgCMatrix_dgCMatrix_matmult (cholmod_ssmult),
               dgCMatrix_dgeMatrix_matmult (cholmod_sdmult); src/dense.c,
               src/sparse.c colSums; src/kappa.c dgeMatrix_rcond; R/solve.R
  CHOLMOD 5.2.0 (vendor/suitesparse) Cholesky/cholmod_solve.c, cholmod_spsolve.c,
               t_cholmod_lsolve_template.c, t_cholmod_ltsolve_template.c,
               MatrixOps/t_cholmod_ssmult_worker.c, t_cholmod_sdmult_worker.c
Design and findings: docs/tracks/TRACK_N_NOTES.md (DESIGN N1-N6).
"""
from __future__ import annotations

import ctypes as C

import numpy as np

from ._capi import CHMfactor

_PD, _PI = C.POINTER(C.c_double), C.POINTER(C.c_int)


# ---- CHOLMOD's simplicial LL' solves (what Matrix's solve(<CHMfactor>, b) runs) ----

def _lsolve(L: CHMfactor, X: np.ndarray) -> None:
    """In place X <- L \\ X: t_cholmod_lsolve_template.c, LL' case, including its
    chains of 2 and 3 columns (another operation order than one column at a time).
    The kernels for 1-4 right-hand sides do the same per column; numpy runs that
    per-column arithmetic on all columns of X at once (no FMA, as R's build)."""
    Lp, Li, Lx, Lnz, n = L.p, L.i, L.x, L.nz, L.Dim[0]
    j = 0
    while j < n:
        p = Lp[j]
        lnz = Lnz[j]
        pend = p + lnz
        if lnz < 4 or lnz != Lnz[j + 1] + 1 or Li[p + 1] != j + 1:
            y = X[j] / Lx[p]
            X[j] = y
            X[Li[p + 1:pend]] -= Lx[p + 1:pend, None] * y
            j += 1
        elif lnz != Lnz[j + 2] + 2 or Li[p + 2] != j + 2:
            q = Lp[j + 1]
            y0 = X[j] / Lx[p]
            y1 = (X[j + 1] - Lx[p + 1] * y0) / Lx[q]
            X[j], X[j + 1] = y0, y1
            k = pend - p - 2
            X[Li[p + 2:pend]] -= Lx[p + 2:pend, None] * y0 + Lx[q + 1:q + 1 + k, None] * y1
            j += 2
        else:
            q, r = Lp[j + 1], Lp[j + 2]
            y0 = X[j] / Lx[p]
            y1 = (X[j + 1] - Lx[p + 1] * y0) / Lx[q]
            y2 = (X[j + 2] - Lx[p + 2] * y0 - Lx[q + 1] * y1) / Lx[r]
            X[j], X[j + 1], X[j + 2] = y0, y1, y2
            k = pend - p - 3
            X[Li[p + 3:pend]] -= (Lx[p + 3:pend, None] * y0 + Lx[q + 2:q + 2 + k, None] * y1
                                  + Lx[r + 1:r + 1 + k, None] * y2)
            j += 3


def _ltsolve(L: CHMfactor, X: np.ndarray, chain3: bool = True) -> None:
    """In place X <- L' \\ X: t_cholmod_ltsolve_template.c, LL' case (chains too).
    The 4-right-hand-side kernel has no chain of 3 (its ``else`` is the chain of
    2): ``chain3=False`` for those columns (R's results do depend on it)."""
    Lp, Li, Lx, Lnz, n = L.p, L.i, L.x, L.nz, L.Dim[0]
    j = n - 1
    while j >= 0:
        p = Lp[j]
        lnz = Lnz[j]
        pend = p + lnz
        if j < 4 or lnz != Lnz[j - 1] - 1 or Li[Lp[j - 1] + 1] != j:
            y = X[j].copy()
            for pp in range(p + 1, pend):
                y -= Lx[pp] * X[Li[pp]]
            X[j] = y / Lx[p]
            j -= 1
        elif not chain3 or lnz != Lnz[j - 2] - 2 or Li[Lp[j - 2] + 2] != j:
            q = Lp[j - 1]
            t = Lx[q + 1]
            y0, y1 = X[j].copy(), X[j - 1].copy()
            for pp, qq in zip(range(p + 1, pend), range(q + 2, q + 1 + lnz)):
                xi = X[Li[pp]]
                y0 -= Lx[pp] * xi
                y1 -= Lx[qq] * xi
            y0 /= Lx[p]
            y1 = (y1 - t * y0) / Lx[q]
            X[j], X[j - 1] = y0, y1
            j -= 2
        else:
            q, r = Lp[j - 1], Lp[j - 2]
            t0, t1, t2 = Lx[q + 1], Lx[r + 1], Lx[r + 2]
            y0, y1, y2 = X[j].copy(), X[j - 1].copy(), X[j - 2].copy()
            for pp, qq, rr in zip(range(p + 1, pend), range(q + 2, q + 1 + lnz), range(r + 3, r + 2 + lnz)):
                xi = X[Li[pp]]
                y0 -= Lx[pp] * xi
                y1 -= Lx[qq] * xi
                y2 -= Lx[rr] * xi
            y0 /= Lx[p]
            y1 = (y1 - t0 * y0) / Lx[q]
            y2 = (y2 - t2 * y0 - t1 * y1) / Lx[r]
            X[j - 2], X[j - 1], X[j] = y2, y1, y0
            j -= 3


def chm_solve(L: CHMfactor, B: np.ndarray, system: str = "A") -> np.ndarray:
    """Matrix ``solve(L, B, system)`` for a ``CHMfactor`` L and B (n x k, dense
    here): cholmod_solve, or cholmod_spsolve for a sparse B (same values: it solves
    dense blocks of 4 columns with cholmod_solve and drops exact zeros, which this
    dense result keeps). Systems "A", "L", "Lt", "P", "Pt"; P is applied only for
    "A", "P", "Pt" (cholmod_solve.c). shortcut: simplicial LL' factors only (what
    lme4 builds unless CHOLMOD picks supernodal for a dense factor); a supernodal
    one goes through BLAS in R, port its cholmod_super_*solve before using it."""
    if L.type[2] or not L.type[1]:
        raise NotImplementedError("solve with a supernodal or LDL' CHOLMOD factor not implemented")
    if system not in ("A", "L", "Lt", "P", "Pt"):
        raise NotImplementedError(f"solve(L, system = {system!r}) not implemented")
    X = np.array(B, dtype=np.float64, order="C", copy=True)
    perm = L.perm if (L.perm is not None and system in ("A", "P", "Pt")) else None
    if system == "Pt" and perm is not None:
        out = np.empty_like(X)
        out[perm] = X                                  # iperm: X(Perm[k]) = B(k)
        return out
    if perm is not None:
        X = X[perm]                                    # perm: Y(k) = B(Perm[k])
    if system in ("A", "L"):
        _lsolve(L, X)
    if system in ("A", "Lt"):
        # cholmod_solve (and cholmod_spsolve's blocks) take columns 4 at a time:
        # full blocks use the 4-column kernel, the last block the 1-3 column one
        k4 = X.shape[1] - X.shape[1] % 4
        if k4:
            sub = X[:, :k4]
            _ltsolve(L, sub, chain3=False)
            X[:, :k4] = sub
        if k4 < X.shape[1]:
            sub = X[:, k4:]
            _ltsolve(L, sub)
            X[:, k4:] = sub
    if system == "A" and perm is not None:
        out = np.empty_like(X)
        out[perm] = X
        return out
    return X
