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
from dataclasses import dataclass, field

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


# ---- Matrix products in CHOLMOD's order ------------------------------------------------

def _ssmult(A, B) -> np.ndarray:
    """Dense result of Matrix ``A %*% B`` for two dgCMatrix (CSC) = cholmod_ssmult:
    column j accumulates W[i] += A[i, k] * B[k, j] over the stored k of B's column j,
    ascending, from W = 0. shortcut: dense q x n result; fine for lmer's sizes here,
    keep it sparse for very large models."""
    W = np.zeros((A.shape[0], B.shape[1]))
    for j in range(B.shape[1]):
        for pb in range(B.p[j], B.p[j + 1]):
            k = B.i[pb]
            a0, a1 = A.p[k], A.p[k + 1]
            W[A.i[a0:a1], j] += A.x[a0:a1] * B.x[pb]
    return W


def _crossprod_dense_by(S: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Matrix ``crossprod(D, S)`` for a base matrix D (q x p) and a sparse S (q x n),
    = t(cholmod_sdmult(S, transpose = 1, D)): entry (k, j) = 0 + S[i1, j] * D[i1, k]
    + ... over the stored i of S's column j, ascending (stored zeros add +-0)."""
    acc = np.zeros((D.shape[1], S.shape[1]))
    for i in range(S.shape[0]):
        acc += S[i][None, :] * D[i][:, None]
    return acc


# ---- LAPACK (R's: Matrix links the same OpenBLAS as the core; DESIGN D14 I3) -----------

def _lapack():
    from . import _capi
    lib = _capi._lib
    lib.dlange_.restype = C.c_double
    for f in ("dgetrf_", "dgetrs_", "dgecon_"):
        getattr(lib, f).restype = None
    return lib


def _solve_dge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix ``solve(<matrix>, <dgeMatrix>)``: a as a general dgeMatrix,
    ``.solve.checkCond`` (rcond(a, "O") via dgetrf + dlange + dgecon, stop if below
    .Machine$double.eps), then denseLU_solve = LAPACK dgetrs("N")."""
    lib, n = _lapack(), a.shape[0]
    i = lambda v: C.byref(C.c_int(v))
    pd = lambda x: x.ctypes.data_as(_PD)
    lu = np.array(a, dtype=np.float64, order="F", copy=True)
    piv, info = np.zeros(n, dtype=np.int32), C.c_int(0)
    lib.dgetrf_(i(n), i(n), pd(lu), i(n), piv.ctypes.data_as(_PI), C.byref(info))
    work, iwork = np.zeros(4 * n), np.zeros(n, dtype=np.int32)
    a_f = np.asfortranarray(a, dtype=np.float64)
    anorm = lib.dlange_(b"O", i(n), i(n), pd(a_f), i(n), pd(work), C.c_size_t(1))
    rc, info2 = C.c_double(0.0), C.c_int(0)
    lib.dgecon_(b"O", i(n), pd(lu), i(n), C.byref(C.c_double(anorm)), C.byref(rc), pd(work),
                iwork.ctypes.data_as(_PI), C.byref(info2), C.c_size_t(1))
    if n > 0 and rc.value < np.finfo(float).eps:
        raise ValueError(f"'a' is computationally singular, rcond(a)={rc.value:g}")
    x = np.array(b, dtype=np.float64, order="F", copy=True)
    lib.dgetrs_(b"N", i(n), i(x.shape[1]), pd(lu), i(n), piv.ctypes.data_as(_PI), pd(x), i(n),
                C.byref(info), C.c_size_t(1))
    return x


def _colsums(M: np.ndarray) -> np.ndarray:
    """Matrix colSums (dense_colsum / Csparse_colsum): 0 + x1 + x2 + ... down each
    column, in double (stored zeros of a sparse matrix add +0)."""
    acc = np.zeros(M.shape[1])
    for r in M:
        acc += r
    return acc


# ---- hatvalues, cooks.distance, rstudent ----------------------------------------------

def hatvalues(m, fullHatMatrix: bool = False) -> np.ndarray:
    """R ``hatvalues(m)`` (lme4 2.0-6 hatvalues.merMod): the diagonal of the hat
    matrix, ``colSums(CR^2) + colSums(CL^2)`` with
    CL = solve(L, solve(L, Lambdat %*% Zt %*% sqrtW, "P"), "L") and
    CR = solve(t(RX), t(X) %*% sqrtW - crossprod(RZX, CL)), each step in R's
    operation order; NA padded for na.exclude (napredict). Names: as ``fitted``."""
    from .rformula import napredict
    if fullHatMatrix:
        raise NotImplementedError("hatvalues(fullHatMatrix=TRUE) not implemented")
    pp = m.pp.pp
    sqrtW = np.sqrt(m.resp.resp.weights)      # na.omit(sqrt(weights(m, "prior")))
    L = m.pp.L()
    CL = chm_solve(L, chm_solve(L, _ssmult(pp.Lambdat, pp.Zt) * sqrtW[None, :], "P"), "L")
    CR = _solve_dge(m.pp.RX().T, pp.X.T * sqrtW[None, :] - _crossprod_dense_by(CL, pp.RZX))
    return napredict(m.na_action, _colsums(CR * CR) + _colsums(CL * CL))   # x^2 is x*x in R


def rankMatrix(x: np.ndarray) -> int:
    """Matrix ``rankMatrix(x)`` (default "tolNorm2"): number of singular values
    >= max(dim(x)) * eps * the largest. shortcut: numpy's SVD (R: LAPACK dgesdd of
    R's OpenBLAS); only a singular value at the threshold could count differently."""
    sval = np.linalg.svd(np.asarray(x, dtype=np.float64), compute_uv=False)
    tol = max(x.shape) * np.finfo(float).eps
    return int(np.sum(sval >= tol * sval[0])) if sval.size and sval[0] > 0 else 0


def cooks_distance(m) -> np.ndarray:
    """R ``cooks.distance(m)`` (lme4 2.0-6 cooks.distance.merMod):
    (res / (1 - hat))^2 * hat / (sigma^2 * rankMatrix(X)), res = pearson residuals;
    Inf -> NaN. na.exclude: NA where R pads."""
    from .accessors import residuals
    p = rankMatrix(m.pp.pp.X)
    hat = hatvalues(m)
    dispersion = m.sigma * m.sigma
    res = residuals(m, type="pearson")
    a = res / (1 - hat)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = a * a * hat / (dispersion * p)
    res[np.isinf(res)] = np.nan
    return res


def rstudent(m) -> np.ndarray:
    """R ``rstudent(m)`` (lme4 2.0-6 rstudent.merMod): with r = deviance and
    pr = pearson residuals (equal for lmer), sign(r) * sqrt(r^2 + hat pr^2 / (1 - hat))
    / sigma; Inf -> NaN before the division, as R."""
    from .accessors import residuals
    r = residuals(m, type="deviance")
    hat = hatvalues(m)
    pr = residuals(m, type="pearson")
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sign(r) * np.sqrt(r * r + (hat * (pr * pr)) / (1 - hat))
    r[np.isinf(r)] = np.nan
    return r / m.sigma


# ---- rePCA -----------------------------------------------------------------------------

def _la_svd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R ``svd(x, nv = 0)`` -> (d, u): La.svd with jobz "S" = LAPACK dgesdd of R's
    OpenBLAS (src/modules/lapack/Lapack.c La_svd: workspace query, then the call)."""
    lib = _lapack()
    lib.dgesdd_.restype = None
    a = np.array(x, dtype=np.float64, order="F", copy=True)
    n, p = a.shape
    k = min(n, p)
    d, u, vt = np.zeros(k), np.zeros((n, k), order="F"), np.zeros((k, p), order="F")
    iwork, info = np.zeros(8 * k, dtype=np.int32), C.c_int(0)
    i = lambda v: C.byref(C.c_int(v))
    pd = lambda z: z.ctypes.data_as(_PD)

    def call(work, lwork):
        lib.dgesdd_(b"S", i(n), i(p), pd(a), i(n), pd(d), pd(u), i(n), pd(vt), i(k),
                    pd(work), i(lwork), iwork.ctypes.data_as(_PI), C.byref(info), C.c_size_t(1))
        if info.value != 0:
            raise RuntimeError(f"error code {info.value} from Lapack routine 'dgesdd'")
    tmp = np.zeros(1)
    call(tmp, -1)
    call(np.zeros(int(tmp[0])), int(tmp[0]))
    return d, u


@dataclass
class Prcomp:
    """R ``prcomp`` object as rePCA builds it: ``sdev`` (singular values of the
    relative Cholesky factor), ``rotation`` (its left singular vectors, no dimnames),
    ``center`` / ``scale`` FALSE (DESIGN N5)."""
    sdev: np.ndarray
    rotation: np.ndarray
    center: bool = False
    scale: bool = False

    def summary(self) -> "PrcompImportance":
        """R ``summary(<prcomp>)$importance`` (stats summary.prcomp): sdev, the
        proportion of variance and its cumulative sum, both round(, 5); R's sum and
        cumsum accumulate in long double."""
        from .rformat import fround
        v = self.sdev * self.sdev
        tot = np.longdouble(0)
        for x in v:
            tot += x
        with np.errstate(invalid="ignore", divide="ignore"):   # all-zero sdev: NaN, as R
            vars_ = v / float(tot)
        cum, acc = np.empty_like(vars_), np.longdouble(0)
        for j, x in enumerate(vars_):
            acc += x
            cum[j] = float(acc)
        imp = np.vstack([self.sdev, [fround(x, 5) for x in vars_], [fround(x, 5) for x in cum]])
        return PrcompImportance(imp, ["Standard deviation", "Proportion of Variance",
                                      "Cumulative Proportion"],
                                [""] * (len(v) - self.rotation.shape[1]))


@dataclass
class PrcompImportance:
    """``summary(<prcomp>)$importance``: R matrix values + dimnames (colnames
    are empty strings: rePCA's rotation has none)."""
    values: np.ndarray
    rownames: list[str]
    colnames: list[str] = field(default_factory=list)


def rePCA(m) -> dict[str, Prcomp]:
    """R ``rePCA(m)`` (lme4 2.0-6 R/rePCA.R): per unique grouping-factor name of
    ``getME(m, "Tlist")`` (getLambda of each term's Covariance), the SVD of the
    block diagonal of that factor's terms (``prcomplist``: a dict, R's order).
    ``summary(rePCA(m))`` is ``{k: v.summary() for k, v in rePCA(m).items()}``."""
    out = {}
    nms = [g for g, _ in m.cnms]
    chfs = [rc.getLambda() for rc in m.reCovs]
    for g in dict.fromkeys(nms):
        blocks = [c for n, c in zip(nms, chfs) if n == g]
        k = sum(b.shape[0] for b in blocks)
        bd, o = np.zeros((k, k)), 0
        for b in blocks:                                   # Matrix::bdiag
            bd[o:o + b.shape[0], o:o + b.shape[1]] = b
            o += b.shape[0]
        d, u = _la_svd(bd)
        out[g] = Prcomp(d, u)
    return out
