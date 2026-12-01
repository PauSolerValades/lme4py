"""Inference and summary of a fitted ``LmerMod`` (Track H, WP-INF), ported from R
(lme4 2.0-6, reformulas 0.4.4, Matrix 1.7-5).

Sources (lme4 2.0-6 tarball):
  R/lmer.R      vcov.merMod (2199-2290), summary.merMod (2335-2408)
Findings and DESIGN choices (H*): docs/tracks/TRACK_H_NOTES.md.
"""
from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .driver import LmerMod
from . import rformat


def _model_frame(formula: str, data: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """R ``m@frame``: the formula's variables, response first, in order of
    appearance (each once), as the user gave them (DESIGN D9 B1)."""
    from .rformula import model_frame as _rf_model_frame
    return _rf_model_frame(formula, data)


# ---- 1. vcov ----------------------------------------------------------------

def _calc_vcov_hess(h: np.ndarray, ntheta: int):
    """vcov.merMod's ``calc.vcov.hess(h)``: ``solve(h)`` (dgesv), drop the first
    ``ntheta`` var-cov parameters, ``forceSymmetric(h + t(h))`` (uplo "U").
    None where R's ``tryCatch(solve(h), error=...)`` gives an NA matrix."""
    from .diagnostics import _solve_default
    try:
        hi = _solve_default(h)
    except ValueError:
        return None
    idx = np.arange(ntheta, h.shape[0])
    h2 = hi[np.ix_(idx, idx)]
    return h2 + h2.T                          # forceSymmetric(h + t(h)), uplo = "U"


def _npar(m: LmerMod) -> int:
    """lme4 2.1-0 vcov.merMod drops getParLength(object) var-cov parameters from the
    Hessian (2.0-6: length(theta), wrong for structured covariances, GH #996)."""
    return sum(len(rc.par) for rc in m.reCovs)


def _vcov_merMod(m: LmerMod, sigm: float, correlation: bool, use_hessian: bool | None):
    """vcov.merMod: the RX estimate ``V <- sigm^2 * pp$unsc()``, replaced by the
    finite-difference Hessian when it is available and wanted (a glmer fit),
    then ``as(V, "dpoMatrix")`` and (correlation) ``as(rr, "corMatrix")``.
    Returns (x, corr): x = the dpoMatrix ``@x`` slot (both triangles), corr =
    its ``@factors$correlation@x`` or None."""
    _no_rescale(m, "vcov()")
    ntheta = _npar(m)                         # lme4 2.1-0: getParLength(object)
    h = m.optinfo.derivs.Hessian if m.optinfo.derivs is not None else None
    hess_avail = h is not None and h.shape[0] > ntheta
    if use_hessian is None:
        use_hessian = hess_avail
    if use_hessian and not hess_avail:
        raise ValueError("'use.hessian'=TRUE specified, but Hessian is unavailable")
    V = (sigm * sigm) * m.pp.unsc()           # R: sigm^2 is sigm * sigm
    bad = True
    if hess_avail:
        Vh = _calc_vcov_hess(h, ntheta)
        bad = Vh is None or bool(np.isnan(Vh).any())
        if not bad and np.linalg.eigvalsh(Vh).min() <= 0:
            bad = True
        if not use_hessian and not bad:       # R's var.hess.tol warning
            tol = 1e-4
            if np.any(np.abs(V - Vh) > tol * Vh):
                warnings.warn("variance-covariance matrix computed from finite-difference "
                              "Hessian\nand from RX differ by >1e-04: consider "
                              "'use.hessian=TRUE'")
    if use_hessian and not bad:
        V = Vh
    elif use_hessian:                         # Track N2: R's fallback warning (nlmer fits)
        warnings.warn("variance-covariance matrix computed from finite-difference Hessian is\n"
                      "not positive definite or contains NA values: falling back to "
                      "var-cov estimated from RX")
    try:
        # shortcut: R's .dsy2dpo positive-definiteness test is approximated by
        # numpy's Cholesky; a borderline matrix may decide differently.
        np.linalg.cholesky(V)
    except np.linalg.LinAlgError as e:
        warnings.warn(f"Computed variance-covariance matrix problem: {e};\nreturning NA matrix")
        return np.full(V.shape, np.nan), (np.full(V.shape, np.nan) if correlation else None)
    corr = None
    if correlation and not np.isnan(sigm):
        sd = np.sqrt(np.diag(V))
        corr = V / sd[:, None] / sd[None, :]      # from@x/sd/rep(sd, each = n)
        np.fill_diagonal(corr, 1.0)
    elif correlation:
        corr = V.copy()
    return V, corr


def _vcov_dpo(m: LmerMod, sigm: float, correlation: bool):
    """vcov.merMod with R's default ``use.hessian``: the Hessian path for a
    glmer fit, the RX estimate for lmer."""
    return _vcov_merMod(m, sigm, correlation, None)


def _no_rescale(m: LmerMod, what: str) -> None:
    # Track K: lmerControl(check_scaleX="*rescale") fits a rescaled X; R unscales
    # vcov (scale_vcov) and model.matrix; not ported, so refuse rather than mislead
    if getattr(m.lf, "X_scale", None):
        raise NotImplementedError(f"{what} of a fit with a rescaled X (check.scaleX "
                                  "'*rescale') not implemented")


def _check_hessian(m: LmerMod, use_hessian) -> None:
    h = m.optinfo.derivs.Hessian if m.optinfo.derivs is not None else None
    hess_avail = h is not None and h.shape[0] > _npar(m)   # never for lmer
    if use_hessian and not hess_avail:
        raise ValueError("'use.hessian'=TRUE specified, but Hessian is unavailable")


def vcov(m: LmerMod, correlation: bool = True, sigm: float | None = None,
         use_hessian: bool | None = None, full: bool = False) -> np.ndarray:
    """R ``as.matrix(vcov(m))``: variance-covariance matrix of the fixed effects,
    rows/columns in ``list(m.fixef)`` order (DESIGN H1). The correlation R
    attaches (``@factors$correlation``) is ``summary(m).vcov_correlation``."""
    if full:
        return vcov_full(m, m.sigma if sigm is None else sigm)[0]
    _check_hessian(m, use_hessian)
    x, _ = _vcov_merMod(m, m.sigma if sigm is None else sigm, False, use_hessian)
    return np.triu(x) + np.triu(x, 1).T        # as.matrix(<dsy, uplo "U">)


def _csc_dense(A) -> np.ndarray:
    D = np.zeros(A.shape)
    D[A.i, np.repeat(np.arange(A.shape[1]), np.diff(A.p))] = A.x
    return D


def _matprod(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """base R ``x %*% y`` of finite double matrices (R 4.5.3 array.c matprod): BLAS
    dgemv for a one-column y or a one-row x, else dgemm (R's OpenBLAS, pitfall 26)."""
    import ctypes as C
    from .linpack import _b
    from .diagnostics import _blas_matprod, _PD
    (nrx, ncx), (nry, ncy) = x.shape, y.shape
    if 0 in (nrx, ncx, ncy):
        return np.zeros((nrx, ncy))
    if _may_have_nan_or_inf(x) or _may_have_nan_or_inf(y):
        z = np.zeros((nrx, ncy))                   # simple_matprod: a double sum from 0
        with np.errstate(invalid="ignore", over="ignore"):
            for j in range(ncx):
                z += x[:, j][:, None] * y[j][None, :]
        return z
    if ncy == 1 or nrx == 1:
        return _blas_matprod(x, nrx, ncx, y, nry, ncy).reshape(nrx, ncy)
    x, y = np.asfortranarray(x, dtype=np.float64), np.asfortranarray(y, dtype=np.float64)
    z = np.zeros((nrx, ncy), order="F")
    i = lambda v: C.byref(C.c_int(v))                         # noqa: E731
    d = lambda v: C.byref(C.c_double(v))                      # noqa: E731
    lib = _b()
    lib.dgemm_.restype = None
    lib.dgemm_(C.c_char_p(b"N"), C.c_char_p(b"N"), i(nrx), i(ncy), i(ncx), d(1.0),
               x.ctypes.data_as(_PD), i(nrx), y.ctypes.data_as(_PD), i(nry), d(0.0),
               z.ctypes.data_as(_PD), i(nrx), C.c_size_t(1), C.c_size_t(1))
    return np.ascontiguousarray(z)


def _may_have_nan_or_inf(x: np.ndarray) -> bool:
    """R array.c mayHaveNaNOrInf (column-major): the first value alone if the length
    is odd, then pairwise sums (a finite pair summing to Inf also counts)."""
    v = np.asarray(x, np.float64).ravel(order="F")
    if len(v) % 2 and not np.isfinite(v[0]):
        return True
    with np.errstate(over="ignore", invalid="ignore"):
        return not np.isfinite(v[len(v) % 2::2] + v[len(v) % 2 + 1::2]).all()


def _crossprod_sparse(M: np.ndarray, Mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Matrix ``crossprod(<dgCMatrix>)`` = cholmod_aat(t(M)): entry (i, j) sums
    M[t, i] * M[t, j] over t ascending where both are stored (``Mm``). Unstored
    products are exact zeros of finite values, so adding them keeps R's bits
    (shortcut: dense q x q result; R's is a dsCMatrix). Returns values and pattern."""
    acc = np.zeros((M.shape[1], M.shape[1]))
    for t in range(M.shape[0]):
        acc += M[t][:, None] * M[t][None, :]
    return acc, (Mm.T.astype(np.int64) @ Mm.astype(np.int64)) > 0


def _vcov_full(m: LmerMod, s: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """lme4 2.0-6 ``vcov_full(object, s)`` (lmer.R:2285) in R's operation order:
    ``RXtinv <- solve(t(RX))`` (LAPACK dgesv), ``solve(L, Lambdat, system = "L")``
    (cholmod_spsolve), ``-RXtinv %*% t(RZX)`` (dgemm), ``%*% LinvLambdat``
    (cholmod_sdmult), rbind/cbind (dense parts lose their zeros), ``s *``, and
    ``crossprod`` (cholmod_aat). Returns (Cmat, its sparsity pattern, names)."""
    from .accessors import ranef
    from .diagnostics import _crossprod_dense_by, _solve_default, chm_solve
    pp = m.pp.pp
    RXtinv = _solve_default(m.pp.RX().T)
    LinvLambdat = chm_solve(m.pp.L(), _csc_dense(pp.Lambdat), "L")
    B = _crossprod_dense_by(LinvLambdat, _matprod(-RXtinv, pp.RZX.T).T)
    q, p = LinvLambdat.shape[0], RXtinv.shape[0]
    D = np.block([[LinvLambdat, np.zeros((q, p))], [B, RXtinv]])
    Cmat, Cm = _crossprod_sparse(s * D, D != 0)
    names = [f"{g}.{lv}.{c}" for g, f in ranef(m, condVar=False).items()
             for lv in f.row_names for c in f.columns] + list(m.fixef)
    return Cmat, Cm, names


def vcov_full(m: LmerMod, s: float | None = None) -> tuple[np.ndarray, list[str]]:
    """R ``as.matrix(vcov(m, full = TRUE))`` with its dimnames: the joint
    covariance of (b, beta), rows in getME(m, "b") then fixef order, and R's
    names (``"<factor>.<level>.<column>"``, then the fixed-effect names)."""
    Cmat, _, names = _vcov_full(m, m.sigma if s is None else s)
    return Cmat, names


# ---- 4. coef, nobs, ngrps, df.residual, logLik, AIC, BIC, extractAIC, llikAIC ----

def coef(m: LmerMod) -> dict:
    """R ``coef(m)`` (coefMer): per grouping factor, fixef + ranef per level, as
    ``RanefFrame`` (columns in R's order: RE-only names first, then fixef's)."""
    from .lmlist import LmList4                     # Track Z2: coef.lmList4
    if isinstance(m, LmList4):
        from .lmlist import coef as coef_lmList
        return coef_lmList(m)
    from .accessors import RanefFrame, ranef
    fef = dict(m.fixef)
    ref = ranef(m, condVar=False)          # R coefMer: ranef(object, condVar = FALSE)
    refnames = [c for f in ref.values() for c in f.columns]
    miss = [c for c in dict.fromkeys(refnames) if c not in fef]
    fef = {**{c: 0.0 for c in miss}, **fef}
    out = {}
    for g, f in ref.items():
        nl = len(f.row_names)
        cols = {k: np.full(nl, v) for k, v in fef.items()}
        for nm, v in f.columns.items():
            cols[nm] = cols[nm] + v
        out[g] = RanefFrame(cols, list(f.row_names))
    return out


def nobs(m: LmerMod) -> int:
    """R ``nobs(m)`` = ``nrow(m@frame)``."""
    return len(m.y)


def ngrps(m: LmerMod) -> dict[str, int]:
    """R ``ngrps(m)``: number of levels per grouping factor (``m@flist`` order)."""
    return {g: len(f.levels) for g, f in m.flist.items()}


def npar(m: LmerMod) -> int:
    """lme4 ``npar.merMod``: length(beta) + length(par) + useSc, plus one for a
    Negative Binomial family's extra ``theta`` (glmer.nb)."""
    # getParLength: length(par) over the terms' Covariance objects (< theta for cs/ar1)
    k = len(m.fixef) + sum(len(rc.par) for rc in m.reCovs) + m.devcomp.dims["useSc"]
    fam = getattr(getattr(m, "family", None), "family", None) or ""
    return k + int("Negative Binomial" in fam)


def df_residual(m: LmerMod) -> int:
    """R ``df.residual(m)`` = nobs - npar."""
    return nobs(m) - npar(m)


class LogLik(float):
    """R ``logLik`` object: the value (a float) with R's attributes ``df``,
    ``nobs``, ``nall`` (DESIGN H2)."""
    df: int
    nobs: int
    nall: int

    def __new__(cls, value: float, df: int, nobs: int):
        self = super().__new__(cls, value)
        self.df, self.nobs, self.nall = df, nobs, nobs
        return self

    def __repr__(self) -> str:                    # stats print.logLik (digits 7)
        return f"'log Lik.' {rformat.format_num([float(self)])[0]} (df={self.df})"

    __str__ = __repr__


def logLik(m: LmerMod, REML: bool | None = None) -> LogLik:
    """R ``logLik(m, REML)`` = ``-devCrit(m, REML)/2`` with df and nobs."""
    from .driver import devCrit
    return LogLik(-devCrit(m, REML) / 2, npar(m), nobs(m))


def AIC(m: LmerMod, k: float = 2) -> float:
    """R ``AIC(m)`` (stats AIC.default/AIC.logLik): -2 logLik + k df."""
    ll = logLik(m)
    return -2 * float(ll) + k * ll.df


def BIC(m: LmerMod) -> float:
    """R ``BIC(m)``: -2 logLik + log(nobs) df."""
    ll = logLik(m)
    return -2 * float(ll) + math.log(ll.nobs) * ll.df


def extractAIC(m: LmerMod, scale: float = 0, k: float = 2) -> tuple[int, float]:
    """R ``extractAIC(m)`` = ``c(edf, -2 L + k edf)`` with ``L = logLik(refitML(m))``."""
    from .compare import refitML
    L = logLik(refitML(m))
    return L.df, -2 * float(L) + k * L.df


def llikAIC(m: LmerMod, chkREML: bool = True) -> dict:
    """lme4 ``llikAIC(m)``: ``{"logLik": LogLik, "AICtab": {name: value}}``;
    for a REML fit AICtab is ``{"REML": REML criterion}``, as R."""
    from .driver import devCrit
    llik = logLik(m)
    if chkREML and m.devcomp.dims["REML"]:
        tab = {"REML": m.devcomp.cmp["REML"]}
    else:
        tab = {"AIC": -2 * float(llik) + 2 * llik.df,
               "BIC": -2 * float(llik) + llik.df * math.log(llik.nobs),
               "logLik": float(llik), "-2*log(L)": devCrit(m), "df.resid": df_residual(m)}
    return {"logLik": llik, "AICtab": tab}


# ---- 5. predicates -----------------------------------------------------------------

def _diag_pos(nc: int) -> list[int]:
    """0-based positions of the diagonal of an nc x nc lower-triangular factor
    in its column-major theta block: cumsum(c(1, nc:2)) - 1."""
    return list(np.cumsum([1] + list(range(nc, 1, -1))) - 1)


def isSingular(m: LmerMod, tol: float = 1e-4) -> bool:
    """R ``isSingular(m, tol = getSingTol())``: some term's (Covariance.us)
    diagonal ``par`` element < tol."""
    par, it = m.theta, 0            # reCovs' par: upReCovs(.., pp$theta); us: par = theta
    for _, cn in m.cnms:
        nc = len(cn)
        if nc > 0 and min(par[it + i] for i in _diag_pos(nc)) < tol:
            return True
        it += nc * (nc + 1) // 2
    return False


def isREML(m: LmerMod) -> bool:
    return bool(m.devcomp.dims["REML"])


def isLMM(m: LmerMod) -> bool:
    return not isGLMM(m) and not isNLMM(m)


def isGLMM(m: LmerMod) -> bool:
    return bool(m.devcomp.dims["GLMM"])


def isNLMM(m: LmerMod) -> bool:
    return bool(m.devcomp.dims["NLMM"])


# ---- 6. getME, formula, model.matrix, model.frame, weights, family, na.action ----

def _csc_t(A):
    """Transpose of a CSC (R ``t()`` of a dgCMatrix: rows sorted per column)."""
    from .modular import CSC
    nr, nc = A.shape
    cols = np.repeat(np.arange(nc, dtype=np.int32), np.diff(A.p))
    order = np.lexsort((cols, A.i))           # new column = old row, then old column
    p = np.zeros(nr + 1, np.int32)
    np.cumsum(np.bincount(A.i, minlength=nr), out=p[1:])
    return CSC(A.x[order].copy(), cols[order].astype(np.int32), p, (nc, nr))


def _us_names(g: str, cn: list[str]) -> list[str]:
    """getParNames.us (old = TRUE): "g.c" on the diagonal, "g.ci.cj" below it,
    column-major."""
    nc = len(cn)
    names = [f"{g}.{cn[i]}.{cn[j]}" for j in range(nc) for i in range(j, nc)]
    for k, d in enumerate(_diag_pos(nc)):
        names[d] = f"{g}.{cn[k]}"
    return names


def _par_names_1(rc, g: str, cn: list[str]) -> list[str]:
    """covariance.R getParNames (old = TRUE) for one term's Covariance."""
    nc = len(cn)
    if rc.kind == "us":
        return _us_names(g, cn)
    if rc.hom and nc > 0:
        cn = ["*"]
    return [f"{g}.{c}" for c in cn] + ([f"{g}.rho"] if rc.kind != "diag" and nc > 1 else [])


def _theta_names_1(rc, g: str, cn: list[str]) -> list[str]:
    """covariance.R getThetaNames (old = TRUE) for one term's Covariance."""
    nc = len(cn)
    if rc.kind == "diag":
        return _par_names_1(rc, g, cn)
    if rc.kind == "cs" and rc.hom:      # rbind(diag names, "*" names)[seq_len(2 nc - 1)]
        return [x for c in cn for x in (f"{g}.{c}", f"{g}.*.{c}")][:2 * nc - 1]
    if rc.kind == "ar1" and rc.hom:
        if nc > 1:
            i = list(range(nc)) + list(range(1, nc))
            j = [0] * nc + [1] * (nc - 1)
        else:
            i = j = [nc - 1]
        ans = [f"{g}.{cn[a]}.{cn[b]}" for a, b in zip(i, j)]
        for k, pos in zip(range(min(2, nc)), (0, nc)):
            ans[pos] = f"{g}.{cn[k]}"
        return ans
    return _us_names(g, cn)


def _theta_names(m: LmerMod, par: bool = False) -> list[str]:
    """getThetaNames(m) (``par``: getParNames(m)) over the terms, old = TRUE."""
    f = _par_names_1 if par else _theta_names_1
    return [x for rc, (g, cn) in zip(m.reCovs, m.cnms) for x in f(rc, g, list(cn))]


# getME.merMod's formals()$name, in R's order ("ALL" returns them all)
GETME_NAMES = ("X", "Z", "Zt", "Ztlist", "mmList", "y", "mu", "u", "b", "Gp", "Tp", "L", "Lambda",
               "Lambdat", "Lind", "Tlist", "A", "RX", "RZX", "sigma", "flist", "fixef", "beta",
               "theta", "ST", "par", "REML", "is_REML", "n_rtrms", "n_rfacs", "N", "n", "p", "q",
               "npar", "p_i", "l_i", "q_i", "k", "m_i", "m", "cnms", "devcomp", "offset", "lower",
               "devfun", "devarg", "glmer.nb.theta")


def _vcomp_names(m: LmerMod) -> list:
    """unlist(getVCNames(object)$vcomp): per term, us: the diagonal par names;
    diag: all; cs/ar1: the first nc (R's NA, here None, past the end)."""
    out = []
    for rc, (g, cn) in zip(m.reCovs, m.cnms):
        nms, nc = _par_names_1(rc, g, list(cn)), len(cn)
        if rc.kind == "us":
            out += [nms[d] for d in _diag_pos(nc)]
        elif rc.kind == "diag" or nc <= 1:
            out += nms
        else:
            out += [nms[k] if k < len(nms) else None for k in range(nc)]
    return out


def _csc_rows(A, rows: np.ndarray):
    """Matrix ``A[rows, ]`` for ascending rows (a dgCMatrix row subset)."""
    from .modular import CSC
    new = np.full(A.shape[0], -1, np.int32)
    new[rows] = np.arange(len(rows), dtype=np.int32)
    keep = new[A.i] >= 0
    p = np.r_[0, np.cumsum([keep[A.p[j]:A.p[j + 1]].sum() for j in range(A.shape[1])])].astype(np.int32)
    return CSC(A.x[keep].copy(), new[A.i[keep]], p, (len(rows), A.shape[1]))


def _Ztlist(m: LmerMod, nl: list[int], nc: list[int]):
    """getME(m, "Ztlist"): per term and column j, ``Zt[Gp[i] + seq(j, n_i, by = nc_i), ]``,
    named by getVCNames' vcomp (R's setNames pads a shorter name vector with NA: None)."""
    Zt, gps = m.pp.pp.Zt, np.r_[0, np.cumsum(np.multiply(nl, nc))]
    mats = [_csc_rows(Zt, gps[i] + j + np.arange(0, nl[i] * nc[i], nc[i]))
            for i in range(len(nc)) for j in range(nc[i])]
    names = _vcomp_names(m)
    return _named((names + [None] * len(mats))[:len(mats)], mats)


def _ST(m: LmerMod) -> list[np.ndarray]:
    """vec2STlist(theta, n = lengths(cnms)): per term, L (lower.tri filled from theta,
    column-major), ``ST <- L %*% sdiag(1/sdiag(L))`` (R's matprod), ``diag(ST) <- diag(L)``."""
    out, it = [], 0
    for _, cn in m.cnms:
        nc = len(cn)
        L = np.eye(nc)
        r, c = np.triu_indices(nc)
        L[c, r] = m.theta[it:it + nc * (nc + 1) // 2]
        it += nc * (nc + 1) // 2
        with np.errstate(divide="ignore"):
            ST = _matprod(L, np.diag(1.0 / np.diag(L)))
        ST[np.diag_indices(nc)] = np.diag(L)
        out.append(ST)
    return out


def _mmList(m: LmerMod) -> list:
    """lme4 mmList.merMod: per bar of formula(m), ``model.matrix(~ lhs, frame)`` as a
    ModelMatrix, named by the deparsed bar, ordered by nlevels (decreasing, stable)
    if any increase (as _mmList_ncol). shortcut: a variable not in m.frame is
    evaluated from m.frame's columns (R: in the frame, then the formula's env)."""
    from .modular import parse_formula
    from .rformula import _Eval, data_column, model_matrix as _mm, parse, terms_formula
    bars = parse_formula(m.call["formula"]).bars
    ev = _Eval(m.frame)
    mms = []
    for b in bars:
        t = terms_formula(parse("~" + b.name.rsplit(" | ", 1)[0]))
        vals = [data_column(m.frame, nm) if nm in m.frame else ev(v)
                for v, nm in zip(t.variables, t.varnames)]
        asg: list = []
        if vals:
            X, cn = _mm(t, vals, assign_out=asg)
        else:                                       # ~ 1
            X, cn, asg = np.ones((len(m.y), 1)), ["(Intercept)"], [0]
        contr = {nm: "contr.poly" if getattr(v, "ordered", False) else "contr.treatment"
                 for nm, v in zip(t.varnames, vals)
                 if getattr(v, "levels", None) is not None or
                 (isinstance(v, np.ndarray) and v.dtype.kind in "UOb")}
        mms.append(ModelMatrix(X, cn, asg, contr or None))
    nl = [len(m.flist[b.gname].levels) for b in bars]
    order = list(range(len(bars)))
    if any(y > x for x, y in zip(nl, nl[1:])):
        order = sorted(order, key=lambda k: -nl[k])
    return _named([bars[k].name for k in order], [mms[k] for k in order])


def _u_slot(m: LmerMod) -> np.ndarray:
    """R ``object@u``: the live pp's u until getME(m, "devfun") moves the C objects."""
    return m._u_slot.copy() if hasattr(m, "_u_slot") else m.pp.u(1.0)


def _b_slot(m: LmerMod) -> np.ndarray:
    """R ``crossprod(PR$Lambdat, object@u)`` (live Lambdat, the u slot: cholmod_sdmult
    order); the C++ b() while devfun has not moved the C objects (same bits there)."""
    if not hasattr(m, "_u_slot"):
        return m.pp.b(1.0)
    from .prediction import _b_Zt
    return _b_Zt(m._u_slot, m.pp.pp.Lambdat)


def _devfun(m: LmerMod):
    """getME(m, "devfun") for an lmer fit (mkdevfun, lmerResp): ``devfun(par) =
    lmer_Deviance(pp$ptr(), resp$ptr(), mkTheta(par))`` on the fit's own C objects,
    so a call changes the fit's live state (getME(m, "u"), ...) exactly as in R."""
    if getattr(m, "GLMM", False):                    # Track Z1: mkGlmerDevfun (a fresh devfun)
        from .profiling import glmer_devfun
        return glmer_devfun(m)
    from ._capi import lmer_Deviance
    from .modular import mkMkTheta
    mkTheta = mkMkTheta(m.reCovs)
    if not hasattr(m, "_u_slot"):
        m._u_slot = m.pp.u(1.0)                    # R's object@u, which devfun never moves

    def devfun(par) -> float:
        return lmer_Deviance(m.pp, m.resp, mkTheta(np.array(par, dtype=np.float64)))
    return devfun


def _named(names: list[str], values: list):
    """An R named vector: dict (DESIGN H3); a list of (name, value) pairs if R's
    names repeat (e.g. Tp of ``(x || g)``), which a dict cannot hold (DESIGN M1)."""
    if len(set(names)) < len(names):
        return list(zip(names, values))
    return dict(zip(names, values))


def _mmList_ncol(m: LmerMod) -> tuple[list[str], list[int]]:
    """Names and ncol of lme4 ``mmList(m)`` (utilities.R:808): one per bar of the
    formula, in formula order, then ``order(nl, decreasing = TRUE)`` (stable) if
    any ``diff(nl) > 0``; mkReTrms orders cnms by ``rev(order(nl))`` instead
    (ties reversed), so the two orders can differ (pitfall 30)."""
    from .modular import parse_formula
    bars = parse_formula(m.call["formula"]).bars
    ncol = dict(zip(m.lf.reTrms.term_names, (len(c) for _, c in m.cnms)))
    nl = [len(m.flist[b.gname].levels) for b in bars]
    ord_ = list(range(len(bars)))
    if any(b > a for a, b in zip(nl, nl[1:])):
        ord_ = sorted(ord_, key=lambda k: -nl[k])
    return [bars[k].name for k in ord_], [ncol[bars[k].name] for k in ord_]


def _nb_theta(m: LmerMod) -> float:
    """getME(m, "glmer.nb.theta"): getNBdisp(m) for a GLMM with an NB family (Track Y4)."""
    from .glmer import isNBfamily
    fam = getattr(m, "family", None)
    if getattr(m, "GLMM", False) and fam is not None and isNBfamily(fam.family):
        return fam.theta
    return math.nan


def getME(m: LmerMod, name: str):
    """R ``getME(m, name)`` for the common names. Matrices: ``ndarray`` (dense,
    D1) or ``CSC`` (R dgCMatrix, D9 B3); R named vectors: ``dict`` (DESIGN H3).
    ``Zt``, ``Lambdat``, ``RZX``, ... are R's live ``m@pp`` fields, copied."""
    from .modular import _csc_copy, _csc_matmul
    pp, dims = m.pp.pp, m.devcomp.dims
    nc = [len(cn) for _, cn in m.cnms]
    nl = [len(m.flist[g].levels) for g, _ in m.cnms]
    if name == "ALL":
        return {nm: getME(m, nm) for nm in GETME_NAMES}
    simple = {
        "X": lambda: pp.X.copy(), "Zt": lambda: _csc_copy(pp.Zt), "Z": lambda: _csc_t(pp.Zt),
        "y": lambda: m.resp.resp.y.copy(), "mu": lambda: m.resp.resp.mu.copy(),
        "u": lambda: _u_slot(m), "b": lambda: _b_slot(m),
        "Lambdat": lambda: _csc_copy(pp.Lambdat), "Lambda": lambda: _csc_t(pp.Lambdat),
        "A": lambda: _csc_matmul(pp.Lambdat, pp.Zt), "Lind": lambda: pp.Lind.copy(),
        "RX": lambda: m.pp.RX(), "RZX": lambda: pp.RZX.copy(), "sigma": lambda: m.sigma,
        "Gp": lambda: np.r_[0, np.cumsum(np.multiply(nl, nc))].astype(np.int32),
        "flist": lambda: dict(m.flist), "fixef": lambda: dict(m.fixef),
        "beta": lambda: (m.beta if m.beta is not None else m.pp.beta(1.0)), "REML": lambda: dims["REML"],
        "is_REML": lambda: isREML(m), "n_rtrms": lambda: len(m.cnms),
        "n_rfacs": lambda: len(m.flist), "N": lambda: dims["N"], "n": lambda: dims["n"],
        "p": lambda: dims["p"], "q": lambda: dims["q"], "npar": lambda: dims.get("npar", len(m.lf.reTrms.lower)),   # R: %||% length(getLower)
        "k": lambda: len(m.cnms), "m": lambda: dims["nth"], "cnms": lambda: list(m.cnms),
        "devcomp": lambda: m.devcomp, "offset": lambda: m.resp.resp.offset.copy(),
        # Track U: the names H3 left out
        "L": lambda: m.pp.L(),                       # CHMfactor (DESIGN N3)
        "ST": lambda: _named([g for g, _ in m.cnms], _ST(m)),
        "Tlist": lambda: _named([g for g, _ in m.cnms], [rc.getLambda() for rc in m.reCovs]),
        "Ztlist": lambda: _Ztlist(m, nl, nc),
        "mmList": lambda: _mmList(m),
        "devfun": lambda: _devfun(m),
        "glmer.nb.theta": lambda: _nb_theta(m),      # NA_real_ for a non-NB model
    }
    if dims.get("NLMM") and name in ("mmList", "p_i", "q_i", "m_i"):
        # R 2.1-0: mmList's model.matrix() of the nlmer formula fails (Track N2)
        raise NotImplementedError("model frame and formula mismatch in model.matrix()")
    if dims.get("NLMM") and name == "devfun":
        def devfun(par):                             # R: mkdevfun's nlsResp branch reads rho$dpars
            raise NotImplementedError("object 'dpars' not found")
        return devfun
    if name == "devarg":
        nm = _theta_names(m, par=True) + ([] if isLMM(m) else list(m.fixef))
        val = np.asarray(m.optinfo.val).tolist()
        if len(nm) != len(val):                      # R's setNames() error (nlmer nAGQ = 0)
            raise ValueError(f"'names' attribute [{len(nm)}] must be the same length as "
                             f"the vector [{len(val)}]")
        return dict(zip(nm, val))
    if name in simple:
        return simple[name]()
    if name in ("theta", "lower", "par"):
        v = {"theta": m.theta, "lower": m.lf.reTrms.lower, "par": m.optinfo.val}[name]
        return dict(zip(_theta_names(m, par=name != "theta"), np.asarray(v).tolist()))
    if name in ("p_i", "l_i", "q_i", "m_i", "Tp"):
        tn, nc = _mmList_ncol(m) if name in ("p_i", "q_i", "m_i") else (None, None)
        li = list(ngrps(m).values())
        # R: q_i = p_i * l_i recycles l_i (one per factor) over the terms, with a warning
        if name == "q_i" and len(nc) % len(li):
            warnings.warn("longer object length is not a multiple of shorter object length")
        return {"p_i": lambda: dict(zip(tn, nc)), "l_i": lambda: ngrps(m),
                "q_i": lambda: {t: a * li[k % len(li)] for k, (t, a) in enumerate(zip(tn, nc))},
                "m_i": lambda: {t: a * (a + 1) // 2 for t, a in zip(tn, nc)},
                "Tp": lambda: _named(["beg__"] + [g for g, _ in m.cnms],   # Tpfun(cnms)
                                      np.r_[0, np.cumsum([len(c) * (len(c) + 1) // 2
                                                          for _, c in m.cnms])].tolist())
                }[name]()
    raise ValueError(f"getME: unknown name {name!r}")


_TOKEN = re.compile(r"\s*(%[^%]*%|\|\||[A-Za-z.][A-Za-z0-9._]*|`[^`]*`|[0-9.]+(?:[eE][-+]?[0-9]+)?"
                    r"|==|!=|<=|>=|<-|[-+*/^:|~(),=<>!&])")
_SPACED = {"~", "+", "-", "*", "|", "||", "==", "!=", "<=", ">=", "<-", "=", "<", ">", "&"}


def _deparse(formula: str) -> str:
    """R ``deparse()`` spacing of a formula string: binary ``~ + - * | ||``,
    ``%op%`` and comparisons spaced; ``/ ^ :`` and unary operators tight;
    ``", "`` between arguments (shortcut: no line breaking past 500 chars)."""
    toks, pos = [], 0
    s = formula.strip()
    while pos < len(s):
        mt = _TOKEN.match(s, pos)
        if not mt:
            raise ValueError(f"cannot deparse formula {formula!r} at {s[pos:]!r}")
        toks.append(mt.group(1))
        pos = mt.end()
    out, prev = "", None
    for t in toks:
        operand_before = prev is not None and (prev == ")" or re.match(r"[A-Za-z.0-9`]", prev))
        if (t in _SPACED or t.startswith("%")) and operand_before:
            out += f" {t} "
        elif t == ",":
            out += ", "
        else:
            out += t
        prev = t
    return out


def expand_double_verts(formula: str) -> str:
    """reformulas 0.4.4 ``expandDoubleVerts`` applied to the RHS, as lFormula does
    (lmer stores the result in ``m@call$formula``): ``(x || g)`` ->
    ``((1 | g) + (0 + x | g))``. A formula without ``||`` is returned unchanged."""
    from .rformula import Call, _call, deparse, parse, terms_formula
    if "||" not in formula:
        return formula

    def one(term):                                  # expandDoubleVert
        tt = terms_formula(_call("~", term.arg(0)))
        new = ["0+" + lab for lab in tt.term_labels]
        if tt.intercept:
            new = ["1"] + new
        g = deparse(term.arg(1))
        return parse("~(" + ")+(".join(f"{t}|{g}" for t in new) + ")").arg(0)

    def rec(term):
        if not isinstance(term, Call):
            return term
        args = list(term.args)
        if term.fn == "(":
            args[0] = (args[0][0], rec(args[0][1]))
            term = Call(term.fn, tuple(args))
        if term.fn == "||":
            return one(term)
        args[0] = (args[0][0], rec(args[0][1]))
        if len(args) == 2:                          # safe_length(term) == 3
            args[1] = (args[1][0], rec(args[1][1]))
        return Call(term.fn, tuple(args))

    f = parse(formula)
    if len(f.args) == 2:                            # RHSForm(formula) <- ...
        f = Call("~", (f.args[0], (None, rec(f.arg(1)))))
    else:
        f = Call("~", ((None, rec(f.arg(0))),))
    return deparse(f)


def deparse_lines(formula: str, cutoff: int = 60) -> list[str]:
    """R ``deparse(f)`` (width.cutoff = 60) as its vector of lines: R 4.5.3
    src/main/deparse.c deparse2buff / args2buff / linebreak over the
    ``rformula`` AST. A line may break after a spaced binary operator (PP_BINARY:
    ``~ + - * | || %op%`` ...) or after an argument's ``, `` once it is longer than
    ``cutoff``; each break indents the rest of that operand by 4 spaces."""
    from .rformula import Call, _SPACED, _TIGHT, deparse, parse
    lines: list[str] = []
    st = {"buf": "", "len": 0, "indent": 0, "start": True}

    def put(s: str) -> None:                       # print2buff
        if st["start"]:
            st["start"] = False
            for i in range(1, st["indent"] + 1):   # printtab2buff
                put("    " if i <= 4 else "  ")
        st["buf"] += s
        st["len"] += len(s)

    def writeline() -> None:
        lines.append(st["buf"])
        st.update(buf="", len=0, start=True)

    def linebreak(lb: list) -> None:
        if st["len"] > cutoff:
            if not lb[0]:
                lb[0] = True
                st["indent"] += 1
            writeline()

    def dep(e) -> None:
        if not isinstance(e, Call):
            put(deparse(e))
            return
        fn, args = e.fn, e.args
        plain = all(n is None for n, _ in args)
        if fn == "(" and len(args) == 1:
            put("("); dep(args[0][1]); put(")")
        elif plain and len(args) == 2 and fn in _TIGHT:            # PP_BINARY2
            dep(args[0][1]); put(fn); dep(args[1][1])
        elif plain and len(args) == 2 and (fn in _SPACED or fn.startswith("%")):
            lb = [False]
            dep(args[0][1]); put(" "); put(fn); put(" ")
            linebreak(lb)
            dep(args[1][1])
            if lb[0]:
                st["indent"] -= 1
        elif plain and len(args) == 1 and fn in ("-", "+", "!", "~"):   # PP_UNARY
            put(fn); dep(args[0][1])
        else:                                                      # PP_FUNCALL
            put(fn); put("(")
            lb = [False]
            for k, (n, a) in enumerate(args):
                if n is not None:
                    put(n); put(" = ")
                dep(a)
                if k < len(args) - 1:
                    put(", ")
                    linebreak(lb)
            if lb[0]:
                st["indent"] -= 1
            put(")")

    dep(parse(formula))
    writeline()
    return lines


def _rhs_terms(formula: str) -> tuple[str, list[str]]:
    from .modular import _split_top
    lhs, _, rhs = formula.partition("~")
    return lhs.strip(), _split_top(rhs)


def _is_bar(t: str) -> bool:
    return t.startswith("(") and "|" in t


def formula(m: LmerMod, fixed_only: bool = False, random_only: bool = False) -> str:
    """R ``formula(m)`` deparsed: the formula as given; ``fixed_only``
    (``nobars``) or ``random_only`` (``reOnly(response = TRUE)``)."""
    if fixed_only and random_only:
        raise ValueError("can't specify 'only fixed' and 'only random' terms")
    f = expand_double_verts(m.call["formula"])      # lFormula's (R's m@call$formula)
    if not (fixed_only or random_only):
        return _deparse(f)
    from .modular import parse_formula
    from .rformula import deparse, nobars_, parse
    lhs, _ = _rhs_terms(f)
    if fixed_only:                                  # getFixedFormula: RHS <- nobars(RHS)
        rhs = nobars_(parse(f).args[-1][1])
        keep = ["1" if rhs is None else deparse(rhs)]
    else:                                           # lme4_reOnly: (bar) per findbars_x term
        keep = []
        for b in parse_formula(m.call["formula"]).bars:
            t = b.name
            if b.special != "us":                   # shortcut: an explicit us() prints bare
                hom = "" if b.hom is None else f", hom = {'TRUE' if b.hom else 'FALSE'}"
                t = f"{b.special}({t}{hom})"
            keep.append(f"({t})")
    return _deparse(f"{lhs} ~ {' + '.join(keep)}")


class ModelMatrix(np.ndarray):
    """An R ``model.matrix`` with R's attributes (DESIGN U2): ``colnames``,
    ``assign`` (list of int) and ``contrasts`` (variable -> ``"contr.*"`` name or
    matrix; None = R has no such attribute). Arrays derived from it by numpy
    (slices, arithmetic) carry no attributes (None), as R drops them on subsetting."""
    colnames: list | None
    assign: list | None
    contrasts: dict | None

    def __new__(cls, x, colnames, assign, contrasts=None):
        obj = np.array(x, dtype=np.float64, copy=True, order="K").view(cls)
        obj.colnames, obj.assign, obj.contrasts = list(colnames), list(assign), contrasts
        return obj

    def __array_finalize__(self, obj) -> None:
        self.colnames = self.assign = self.contrasts = None


def _fixed_attrs(m: LmerMod) -> tuple[list[int], dict | None]:
    """attr(X, "assign") and attr(X, "contrasts") of lme4's X: model.matrix(fixedform,
    fr, contrasts) (model.matrix.default: every factor/character/logical variable of
    the fixed terms gets contrasts.arg[[v]], its own contrasts, or
    options("contrasts")), then chkRank.drop.cols keeps asgn[keep]."""
    from .rformula import RFactor, data_column, fixed_part
    c = m.call
    info: dict = {}
    fx = fixed_part(c["formula"], c["data"], c.get("contrasts"), c.get("subset"), c.get("weights"),
                    c.get("offset"), c.get("na_action", "na.omit"), assign_out=info)
    keep = [fx.X_colnames.index(nm) for nm in m.lf.X_colnames]   # names are unique
    assign = [info["assign"][k] for k in keep]
    t = terms(m)
    carg = c.get("contrasts") or {}
    contr = {}
    for k, nm in enumerate(t.varnames):
        if k == t.response - 1 and t.response:
            continue
        v = data_column(m.frame, nm) if nm in m.frame else None
        if isinstance(v, RFactor) or (isinstance(v, np.ndarray) and v.dtype.kind in "UOb"):
            if nm in carg:
                contr[nm] = carg[nm]
            elif isinstance(v, RFactor) and v.contrasts is not None:
                contr[nm] = v.contrasts
            else:
                contr[nm] = "contr.poly" if isinstance(v, RFactor) and v.ordered else "contr.treatment"
    return assign, (contr or None)


def model_matrix(m: LmerMod, type: str = "fixed"):
    """R ``model.matrix(m, type)``: "fixed" = ``m@pp$X`` as a :class:`ModelMatrix`
    (colnames ``list(m.fixef)``, R's ``assign`` and ``contrasts``); "random" =
    ``getME(m, "Z")`` (CSC); "randomListRaw" = ``getME(m, "mmList")``."""
    if type == "random":
        return getME(m, "Z")
    if type == "randomListRaw":
        return getME(m, "mmList")
    if type != "fixed":
        return None                                # R: switch(type[1], ...) without a default
    _no_rescale(m, "model_matrix()")
    assign, contr = _fixed_attrs(m)
    return ModelMatrix(m.pp.pp.X, list(m.fixef), assign, contr)


def terms(m: LmerMod, fixed_only: bool | None = None, random_only: bool = False):
    """R ``terms(m, fixed.only = TRUE, random.only = FALSE)`` (terms.merMod) as an
    ``rformula.Terms``: fixed only = terms of ``formula(m, fixed.only = TRUE)``;
    random only = terms of ``noSpecials(subbars(formula(m, random.only = TRUE)))``;
    neither = the model frame's terms (``subbars`` of the formula, data columns
    for '.'). ``fixed_only=None`` is R's missing (FALSE when ``random_only``).
    R's predvars / dataClasses attributes are not carried (DESIGN U3)."""
    from .rformula import no_specials_, parse, subbars, terms_formula
    if fixed_only is None:
        fixed_only = not random_only
    if fixed_only and random_only:
        raise ValueError("can't specify 'only fixed' and 'only random' terms")
    if fixed_only:
        return terms_formula(parse(formula(m, fixed_only=True)))
    if random_only:
        return terms_formula(no_specials_(subbars(parse(formula(m, random_only=True)))))
    data = m.call.get("data")
    return terms_formula(subbars(no_specials_(parse(expand_double_verts(m.call["formula"])))),
                         list(data) if data is not None else None)


def model_frame(m: LmerMod, fixed_only: bool = False) -> dict[str, np.ndarray]:
    """R ``model.frame(m)``: the formula's columns (response first) as given;
    ``fixed_only``: response + fixed-effects variables only."""
    if not fixed_only:
        return dict(m.frame)
    from .rformula import frame_varnames
    # shortcut: framenames = the stored frame's names; a '.' formula expands over
    # them rather than the original data columns (same set unless '.' is used).
    return {k: m.frame[k] for k in frame_varnames(m.call["formula"], list(m.frame), fixed_only=True)}


def weights(m: LmerMod, type: str = "prior") -> np.ndarray:
    """R ``weights(m, type)``: "prior" = resp$weights, "working" = pp$Xwts^2."""
    from .rformula import napredict         # Track K: R pads na.exclude rows with NA
    if type == "prior":
        return napredict(m.na_action, m.resp.resp.weights.copy())
    if type == "working":
        x = m.pp.pp.Xwts
        return napredict(m.na_action, x * x)
    raise ValueError(f"'arg' should be one of \"prior\", \"working\"; got {type!r}")


@dataclass
class Family:
    """R ``family`` object (the parts lmer users read)."""
    family: str
    link: str


def family(m: LmerMod) -> Family:
    """R ``family(m)``: for an lmer fit gaussian(link="identity"); for a glmer fit
    the fitted family (a ``glmer.GlmerFamily``, R's ``resp$family``)."""
    if getattr(m, "GLMM", False) and m.family is not None:
        return m.family
    return Family("gaussian", "identity")


def na_action(m: LmerMod):
    """R ``na.action(m)``: ``rformula.NaAction`` (omitted rows, R's class as
    ``kind``) or None (R NULL: nothing omitted). Track K."""
    return m.na_action


# ---- 7. methTitle, formatVC, cov2sdcor / sdcor2cov --------------------------------

def methTitle(dims: Mapping[str, int]) -> str:
    """lme4 ``methTitle(m@devcomp$dims)``. R's ``paste("maximum likelihood", NULL)``
    keeps the separator: the ML/LMM title ends in a space (as R prints it)."""
    glmm, nlmm = int(dims["GLMM"]), int(dims["NLMM"])
    kind = ("Linear", "Nonlinear", "Generalized linear", "Generalized nonlinear")[
        glmm * 2 + nlmm]
    if dims["REML"]:
        return f"{kind} mixed model fit by REML"
    ml = "maximum likelihood "
    if glmm:
        nAGQ = dims["nAGQ"]
        ml = "maximum likelihood " + (
            "(Laplace Approximation)" if nAGQ == 1 else
            f"(Adaptive Gauss-Hermite Quadrature, nAGQ = {nAGQ})")
    return f"{kind} mixed model fit by {ml}"


@dataclass
class CharMatrix:
    """An R character matrix: ``values`` (rows of strings) + dimnames (DESIGN H4)."""
    values: list[list[str]]
    rownames: list[str] | None
    colnames: list[str] | None

    def __str__(self) -> str:                     # print(x, quote = FALSE)
        return rformat.print_matrix(self.values, self.rownames, self.colnames)


def formatVC(varcor, digits: int = 5, comp=("Std.Dev.",), corr_digits: int | None = None,
             maxdim: int = 10) -> CharMatrix:
    """reformulas 0.4.4 ``formatVC(VarCorr(m), digits, comp)`` (default
    ``digits = max(3, getOption("digits") - 2)`` = 5, formatter = format)."""
    if isinstance(comp, str):
        comp = (comp,)
    opts = ("Variance", "Std.Dev.")
    use = []
    for c in comp:
        hits = [o for o in opts if o.startswith(c)]           # pmatch
        if len(hits) != 1:
            raise ValueError(f"Illegal 'comp': {c}")
        use.append(hits[0])
    corr_digits = max(2, digits - 2) if corr_digits is None else corr_digits
    termnames = list(varcor.groups)
    # get_sd: vcmat_ar1 / vcmat_homcs report their first standard deviation only
    sds = [list(v.stddev.items())[:1] if v.type in ("ar1", "homcs") else list(v.stddev.items())
           for v in varcor.groups.values()]
    corr = []
    for v in varcor.groups.values():          # format_corr methods by vcmat class
        nc = min(maxdim, len(v.names))
        if v.type == "diag" or len(v.names) == 0:
            corr.append([[""]])
            continue
        if v.type != "us":                    # format_corr_vcmat_onecorr
            x = v.correlation
            c = x[0, 0] if x.size == 1 else x[1, 0]
            cc = ("(not stored)" if x.size == 1 and math.isnan(c) else
                  rformat.format_num([rformat.rround(c, corr_digits)], nsmall=corr_digits)[0])
            tag = "cs" if v.type in ("cs", "homcs") else "ar1"
            corr.append([[f"{cc} ({tag})"]])
            continue
        x = rformat.rround(v.correlation[:nc, :nc], corr_digits)
        f = rformat.format_num(x, nsmall=corr_digits)
        cc = [[f[i, j] if i > j else "" for j in range(nc)] for i in range(nc)]
        if len(v.names) > maxdim:
            cc.append(["..."] * nc)
        corr.append(cc)
    if varcor.useSc:
        sds.append([("", varcor.sc)])
        termnames.append("Residual")
        corr.append([[""]])
    allsd = np.array([s for t in sds for _, s in t])
    cols = {}                                  # format_sdvar
    if "Variance" in use:
        cols["Variance"] = list(rformat.format_num(allsd * allsd, digits))
    if "Std.Dev." in use:
        cols["Std.Dev."] = list(rformat.format_num(allsd, digits))
    names = [n for t in sds for n, _ in t]
    rows = [[names[i]] + [c[i] for c in cols.values()] for i in range(len(names))]
    chunks, k = [], 0                          # split per term, trunc_rows
    for t in sds:
        ch = rows[k:k + len(t)]
        k += len(t)
        if len(ch) > maxdim:
            ch = ch[:maxdim] + [["..."] * len(ch[0])]
        chunks.append(ch)
    ncorr = max(len(c[0]) for c in corr)       # assemble_sdcor
    out = []
    for tn, ch, cc in zip(termnames, chunks, corr):
        nr = max(len(ch), len(cc))
        ch = ch + [[""] * len(ch[0])] * (nr - len(ch))
        cc = [r + [""] * (ncorr - len(r)) for r in cc] + [[""] * ncorr] * (nr - len(cc))
        for i in range(nr):
            out.append([tn if i == 0 else ""] + ch[i] + cc[i])
    colnames = ["Groups", "Name"] + list(cols)
    if all(v == "" for r in out for v in r[len(colnames):]):
        out = [r[:len(colnames)] for r in out]
    else:
        colnames += ["Corr"] + [""] * (ncorr - 1)
    return CharMatrix(out, [""] * len(out), colnames)


def cov2sdcor(V: np.ndarray) -> np.ndarray:
    """lme4 ``cov2sdcor(V)``: standard deviations on the diagonal, correlations off it."""
    V = np.asarray(V, dtype=np.float64)
    if V.ndim != 2 or V.shape[0] != V.shape[1]:
        raise ValueError("'V' is not a square numeric matrix")
    sd = np.sqrt(np.diag(V))
    Is = 1 / sd
    r = Is[:, None] * V * Is[None, :]          # Is * V * rep(Is, each = p)
    np.fill_diagonal(r, sd)
    if np.isnan(r).any():
        warnings.warn("NA values in sdcor matrix converted to 0")
        r[np.isnan(r)] = 0
    return r


def sdcor2cov(m: np.ndarray) -> np.ndarray:
    """lme4 ``sdcor2cov(m)``: the inverse of ``cov2sdcor``."""
    m = np.array(m, dtype=np.float64)
    sd = np.diag(m).copy()
    np.fill_diagonal(m, 1.0)
    return m * np.outer(sd, sd)


# ---- 2. summary object ------------------------------------------------------------

COR_MAX = 20     # getOption("lme4.summary.cor.max")


@dataclass
class SummaryMerMod:
    """R ``summary(m)`` (class ``summary.merMod``), R's element names. The
    coefficient matrix is ``coefficients`` (p x 3: Estimate, Std. Error,
    t value; rows ``coefficients_rownames``); ``vcov_correlation`` is R's
    ``vcov@factors$correlation`` (None when ``correlation=False``);
    ``corrSet``: None = R's NA (not given). ``str(s)`` is R's printed text."""
    methTitle: str
    objClass: str
    devcomp: Any
    isLmer: bool
    useScale: bool
    logLik: LogLik
    family: str | None
    link: str | None
    ngrps: dict
    coefficients: np.ndarray
    coefficients_rownames: list[str]
    coefficients_colnames: list[str]
    sigma: float
    vcov: np.ndarray
    vcov_correlation: np.ndarray | None
    varcor: Any
    AICtab: dict
    call: dict
    residuals: np.ndarray
    fitMsgs: list[str]
    optinfo: Any
    corrSet: bool | None

    def __str__(self) -> str:
        return print_summary(self)


def _obj_class(m: LmerMod) -> str:
    """class(m): lmerMod, glmerMod or nlmerMod."""
    if m.devcomp.dims.get("NLMM"):
        return "nlmerMod"
    return "glmerMod" if getattr(m, "GLMM", False) else "lmerMod"


def summary(m: LmerMod, correlation: bool | None = None,
            use_hessian: bool | None = None) -> SummaryMerMod:
    """R ``summary(m)`` (summary.merMod) for an lmer or glmer fit."""
    from .lmlist import LmList4                     # Track Z2: summary.lmList (nlme)
    if isinstance(m, LmList4):
        from .lmlist import summary as summary_lmList
        return summary_lmList(m)
    from .accessors import VarCorr
    from .pchisq import pnorm
    glmm = getattr(m, "GLMM", False)
    p = len(m.fixef)
    corrSet = correlation
    if correlation is None:
        correlation = p <= COR_MAX
    sig = m.sigma
    # R calls vcov twice: the standard errors with use.hessian, then $vcov with the
    # default (each call warns; Track N2)
    xse, _ = _vcov_merMod(m, sig, False, use_hessian)
    x, corr = _vcov_merMod(m, sig, correlation, None)
    est = np.array(list(m.fixef.values()))
    se = np.sqrt(np.diag(xse))
    useSc = bool(m.devcomp.dims["useSc"])
    if p > 0:
        cf3 = est / se
        coefs = np.column_stack([est, se, cf3])
        colnames = ["Estimate", "Std. Error", "t value" if useSc else "z value"]
        if glmm:                                       # Pr(>|z|) = 2*pnorm(abs(z), lower=FALSE)
            coefs = np.column_stack([coefs, np.array([2 * pnorm(abs(z), False, False) for z in cf3])])
            colnames.append("Pr(>|z|)")
    else:
        coefs, colnames = np.zeros((0, 2)), ["Estimate", "Std. Error"]
    la = llikAIC(m)
    return SummaryMerMod(
        methTitle=methTitle(m.devcomp.dims),
        objClass=_obj_class(m), devcomp=m.devcomp,
        isLmer=not glmm and not m.devcomp.dims.get("NLMM"), useScale=useSc, logLik=la["logLik"],
        family=(m.family.family if glmm else None),
        link=(m.family.link if glmm else None), ngrps=ngrps(m), coefficients=coefs,
        coefficients_rownames=list(m.fixef), coefficients_colnames=colnames,
        sigma=sig, vcov=np.triu(x) + np.triu(x, 1).T, vcov_correlation=corr,
        varcor=VarCorr(m), AICtab=la["AICtab"], call=dict(m.call),
        residuals=m.resp.resp.wtres / sig,     # residuals(m, "pearson", scaled = TRUE)
        fitMsgs=_merMod_msgs(m), optinfo=m.optinfo, corrSet=corrSet)


# ---- 2/3. printed text (print.summary.merMod, print.merMod) -----------------------

def _strwrap(x: str, width: int, exdent: int = 0) -> list[str]:
    """base R ``strwrap(x, width, exdent)`` for a single unindented paragraph.
    Each line is at most ``width`` columns; continuation lines start with
    ``exdent`` spaces (counted inside ``width``)."""
    lines, cur = [], ""
    for w in x.split():
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            cur = " " * exdent + w
    if cur:
        lines.append(cur)
    return lines


def _prt_methTit(mtit: str, cls: str) -> str:
    """.prt.methTit: wrapped form uses ``cat(mtit, " [", class, "]", sep="")``
    (no quotes around the class); the one-liner uses ``%s ['%s']``."""
    if len(mtit) + 5 + len(cls) > 80:
        lines = _strwrap(mtit, width=78, exdent=2)
        return "\n".join(lines) + f" [{cls}]\n"
    return f"{mtit} ['{cls}']\n"


def _prt_family(family: str | None, link: str | None) -> str:
    """.prt.family / ``cat.f(" Family:", f, if(!is.null(ll)) paste(" (",ll,")"))``."""
    if family is None:
        return ""
    parts = [" Family:", family]
    if link is not None:
        parts.append(f" ( {link} )")
    return " ".join(parts) + "\n"


def _prt_call(call: dict) -> str:
    """.prt.call: "Formula:", then "Weights:", " Offset:", " Subset:" for arguments
    given as R expression strings (deparsed as R does; Track Q). R's "   Data:
    <name>" line is omitted: Python cannot know the name of the data object (DESIGN
    H6); for the same reason so is the line of an argument given as an array
    (DESIGN Q3); no "Control:" line."""
    out = rformat.cat_fill("Formula:", *deparse_lines(expand_double_verts(call["formula"])))
    for key, label in (("weights", "Weights:"), ("offset", " Offset:"), ("subset", " Subset:")):
        if isinstance(call.get(key), str):
            out += rformat.cat_fill(label, *deparse_lines(call[key]))
    return out


def _merMod_msgs(m: LmerMod) -> list[str]:
    """lme4 .merMod.msgs: the X attributes msgRankdrop (chkRank.drop.cols dropped
    columns) and msgScaleX (checkScaleX), in that order, non-empty only. Not kept
    by lFormula here, so recomputed (Track Q): the dropped count from the fixed
    part rebuilt from m.call, the scale message from checkScaleX on the fit's X."""
    import warnings
    from .driver import LmerControl
    from .modular import checkScaleX
    from .rformula import fixed_part
    c = m.call
    if m.devcomp.dims.get("NLMM"):                # nlformula's X carries neither attribute
        return []
    ctrl = c.get("control") or LmerControl()
    msgs = []
    fx = fixed_part(c["formula"], c["data"], c.get("contrasts"), c.get("subset"),
                    c.get("weights"), c.get("offset"), c.get("na_action", "na.omit"),
                    allow_matrix=True)
    k = fx.X.shape[1] - len(m.lf.X_colnames)
    if k > 0:
        msgs.append(f"fixed-effect model matrix is rank deficient so dropping {k} "
                    + ("column / coefficient" if k == 1 else "columns / coefficients"))
    if m.lf.X_scale is not None:                  # a *rescale kind rescaled X
        msgs.append("Some predictor variables are on very different scales: "
                    "auto-rescaled (results NOT adjusted)")
    elif ctrl.check_scaleX in ("warning", "stop"):
        with warnings.catch_warnings(record=True) as w:   # its warning text = msgScaleX
            warnings.simplefilter("always")
            checkScaleX(m.lf.X, m.lf.X_colnames, "warning")
        msgs += [str(x.message) for x in w]
    return msgs


def _prt_aictab(tab: dict, digits: int) -> str:
    vals = {k: rformat.fround(v, digits) for k, v in tab.items()}
    if list(vals) == ["REML"]:
        return rformat.cat_fill("REML criterion at convergence:", rformat.cat_num(vals["REML"]))
    f = dict(zip(vals, rformat.format_num(list(vals.values()))))
    f["df.resid"] = rformat.format_num([vals["df.resid"]])[0]
    return rformat.print_named(list(f.values()), list(f))


def _prt_resids(resids: np.ndarray, digits: int) -> str:
    rq = rformat.zapsmall(rformat.quantile7(resids), digits + 1)
    return ("Scaled residuals: \n"
            + rformat.print_named_real(rq, ["Min", "1Q", "Median", "3Q", "Max"], digits) + "\n")


def _prt_VC(varcor, digits: int, comp) -> str:
    return "Random effects:\n" + str(formatVC(varcor, digits=digits, comp=comp))


def _prt_grps(ng: dict, n: int) -> str:
    return rformat.cat_fill(f"Number of obs: {n}, groups: ",
                            "; ".join(f"{k}, {v}" for k, v in ng.items()))


def _prt_warn(optinfo, summary: bool) -> str:
    cc = optinfo.conv.opt
    msgs = list(optinfo.conv.lme4.messages) if optinfo.conv.lme4 is not None else []
    warns = list(optinfo.warnings)
    if not (cc > 0 or msgs or warns):
        return ""
    msg = "(OK)" if cc == 0 else (f"({optinfo.message})" if optinfo.message is not None else "")
    convmsg = f"optimizer ({optinfo.optimizer}) convergence code: {cc} {msg}"
    if summary:
        return f"{convmsg} ; {len(warns)} optimizer warnings; {len(msgs)} lme4 warnings \n"
    return "\n".join([convmsg] + msgs + warns) + "\n" + "\n"


def _fancy_quote(sym: str) -> str:
    """base ``sQuote`` with default options (useFancyQuotes = TRUE, UTF-8)."""
    return "\u2018" + sym + "\u2019"


def _format_pval(pv, digits: int, eps: float = 2.220446049250313e-16) -> np.ndarray:
    """base ``format.pval(pv, digits, eps)``: p-values below ``eps`` print as
    ``< eps``; the rest are formatted in two groups (fixed / scientific) because
    R's ``format`` picks one common notation per vector."""
    pv = np.asarray(pv, dtype=float)
    ina = np.isnan(pv)
    w = pv[~ina]
    r = np.array([""] * len(w), dtype=object)
    is0 = w < eps
    if (~is0).any():
        nz = w[~is0]
        expo = np.floor(np.log10(np.where(nz > 0, nz, 1e-50)))
        fixp = (expo >= -3) | ((expo == -4) & (digits > 1))
        rr = np.array([""] * len(nz), dtype=object)
        if fixp.any():
            rr[fixp] = rformat.format_num(nz[fixp], digits=digits)
        if (~fixp).any():
            rr[~fixp] = rformat.format_num(nz[~fixp], digits=digits)
        r[~is0] = rr
    if is0.any():
        d2 = max(1, digits - 2)
        if (~is0).any():
            nc = max(len(s) for s in r[~is0])
            if d2 > 1 and d2 + 6 > nc:
                d2 = max(1, nc - 7)
            sep = "" if (d2 == 1 and nc <= 6) else " "
        else:
            sep = "" if d2 == 1 else " "
        r[is0] = "<" + sep + rformat.format_num([eps], digits=d2)[0]
    if not ina.any():
        return r
    out = np.array(["NA"] * len(pv), dtype=object)
    out[~ina] = r
    return out


def _signif_legend(
        cutpoints=(0.0, 0.001, 0.01, 0.05, 0.1, 1.0),
        symbols=("***", "**", "*", ".", " ")) -> str:
    """the ``attr(Signif, "legend")`` of stats ``symnum`` for P-value stars."""
    cps = [rformat.format_num([c])[0] for c in cutpoints]
    out = []
    for cp, sym in zip(cps, symbols):
        out += [cp, _fancy_quote(sym)]
    out.append(cps[-1])
    return " ".join(out)


def _pvalue_symbols(pv, cutpoints=(0.0, 0.001, 0.01, 0.05, 0.1, 1.0),
                    symbols=("***", "**", "*", ".", " ")) -> np.ndarray:
    """stats ``symnum(pv, corr = FALSE, na = FALSE, cutpoints, symbols)``."""
    bounds = list(cutpoints)
    labels = np.ones(len(pv), dtype=int)
    pos = np.asarray(pv) > bounds[0]
    labels[pos] = np.digitize(np.asarray(pv)[pos], bounds, right=True)
    w = max(len(s) for s in symbols)          # symnum pads on the right (left-justify)
    return np.array([symbols[i - 1].ljust(w) for i in labels], dtype=object)


def printCoefmat(x: np.ndarray, rownames: list[str], colnames: list[str], digits: int) -> str:
    """stats ``printCoefmat`` for the fit's coefficient matrix. lmer's is
    Estimate / Std. Error / t value (no P values, no stars); glmer's adds
    ``Pr(>|z|)`` and (when any p < 0.1) a stars column plus the legend."""
    nr, nc = x.shape
    hasP = nc >= 4 and bool(colnames) and colnames[nc - 1].startswith("Pr(")
    dig_tst = max(1, min(5, digits - 1))
    k = nc - int(hasP) - 1                    # cs.ind = 1:k, tst.ind = k+1
    Cf = [["" for _ in range(nc + int(hasP))] for _ in range(nr)]
    cs = x[:, :k]
    acs = np.abs(cs)
    if np.isfinite(acs).any():
        a = acs[np.isfinite(acs) & (acs != 0)]
        digmin = 1 + (np.floor(np.log10([a.min(), a.max()])) if a.size else np.zeros(2))
        f = rformat.format_num(rformat.rround(cs, max([1.0] + list(digits - digmin))), digits)
        for i in range(nr):
            for j in range(k):
                Cf[i][j] = f[i, j]
    ft = rformat.format_num(rformat.rround(x[:, k], dig_tst), digits)
    for i in range(nr):
        Cf[i][k] = ft[i]
    if hasP:
        pv = x[:, nc - 1]
        okp = ~np.isnan(pv)
        fp = _format_pval(pv[okp], dig_tst)
        for i, s in zip(np.nonzero(okp)[0], fp):
            Cf[i][nc - 1] = s
        if okp.any() and bool(np.any(pv[okp] < 0.1)):
            sym = _pvalue_symbols(pv)
            for i in range(nr):
                Cf[i][nc] = sym[i]
            stars = _signif_legend()
        else:
            stars = None
    else:
        stars = None
    # zero-vs-formatted mismatch in the coefficient / test columns (okP = all but P)
    jmax = nc - 1 if hasP else nc
    idx = [(i, j) for j in range(jmax) for i in range(nr) if not np.isnan(x[i, j])]
    bad = [(i, j) for i, j in idx
           if Cf[i][j] and (x[i, j] == 0) != (float(Cf[i][j]) == 0)]
    if bad:
        f = rformat.format_num([x[i, j] for i, j in bad], max(1, digits - 1))
        for (i, j), s in zip(bad, f):
            Cf[i][j] = s
    for i in range(nr):
        for j in range(nc):
            if np.isnan(x[i, j]):
                Cf[i][j] = "NaN"
    out = rformat.print_matrix(Cf, rownames, colnames + ([""] if hasP and stars else []),
                               right=True)
    if stars is not None:
        out += "---\nSignif. codes:  " + stars + "\n"
    return out


def print_summary(s: SummaryMerMod, digits: int = 4, correlation: bool | None = None,
                  ranef_comp=("Variance", "Std.Dev."), show_resids: bool = True) -> str:
    """R ``print(summary(m))`` (print.summary.merMod) as a string, R's defaults
    (``digits = max(3, getOption("digits") - 3)``; differences: DESIGN H6)."""
    out = _prt_methTit(s.methTitle, s.objClass) + _prt_family(s.family, s.link)
    out += _prt_call(s.call) + "\n"
    out += _prt_aictab(s.AICtab, 1) + "\n"
    if show_resids:
        out += _prt_resids(s.residuals, digits)
    out += _prt_VC(s.varcor, digits, ranef_comp)
    out += _prt_grps(s.ngrps, s.devcomp.dims["n"])
    p = s.coefficients.shape[0]
    if p > 0:
        out += "\nFixed effects:\n"
        out += printCoefmat(s.coefficients, s.coefficients_rownames, s.coefficients_colnames, digits)
        hasCor = s.vcov_correlation is not None
        if correlation is None:
            correlation = hasCor and (s.corrSet is True or p <= COR_MAX)
            if not correlation and p > COR_MAX and s.corrSet is None:
                from .driver import log
                log.info(f"\nCorrelation matrix not shown by default, as p = {p} > {COR_MAX}.\n"
                         "Use print(x, correlation=TRUE)  or\n    vcov(x)        if you need it\n")
        if correlation:
            corF = s.vcov_correlation
            if corF is None:
                raise NotImplementedError("print(correlation=TRUE) of a summary(correlation=FALSE)")
            if p > 1:
                rn = s.coefficients_rownames
                f = rformat.format_num(rformat.rround(corF, 3), nsmall=3)
                M = [[f[i, j] if i > j else "" for j in range(p - 1)] for i in range(1, p)]
                out += "\nCorrelation of Fixed Effects:\n"
                out += rformat.print_matrix(M, rformat.abbreviate(rn, 11)[1:],
                                            rformat.abbreviate(rn, 6)[:-1])
    if s.fitMsgs and any(s.fitMsgs):
        out += "fit warnings:\n" + "\n".join(s.fitMsgs) + "\n"
    return out + _prt_warn(s.optinfo, summary=False)


def print_merMod(m: LmerMod, digits: int = 4, ranef_comp=("Std.Dev.",)) -> str:
    """R ``print(m)`` / ``show(m)`` (print.merMod) as a string (DESIGN H5, H6)."""
    from .accessors import VarCorr
    glmm = getattr(m, "GLMM", False)
    out = _prt_methTit(methTitle(m.devcomp.dims), _obj_class(m))
    if glmm:
        out += _prt_family(m.family.family, m.family.link)
    out += _prt_call(m.call)
    out += _prt_aictab(llikAIC(m)["AICtab"], 4)
    out += _prt_VC(VarCorr(m), digits, ranef_comp)
    out += _prt_grps(ngrps(m), m.devcomp.dims["n"])
    if m.fixef:
        out += "Fixed Effects:\n"
        f = rformat.format_num(list(m.fixef.values()), digits)
        out += rformat.print_named(list(f), list(m.fixef), gap=2)
    else:
        out += "No fixed effect coefficients\n"
    if fitMsgs := _merMod_msgs(m):
        out += "fit warnings:\n" + "\n".join(fitMsgs) + "\n"
    return out + _prt_warn(m.optinfo, summary=True)
