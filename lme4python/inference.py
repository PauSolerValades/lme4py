"""Inference and summary of a fitted ``LmerMod`` (Track H, WP-INF), ported from R
(lme4 2.0-6, reformulas 0.4.4, Matrix 1.7-5).

Sources (lme4 2.0-6 tarball):
  R/lmer.R      vcov.merMod (2199-2290), summary.merMod (2335-2408)
Findings and DESIGN choices (H*): docs/tracks/TRACK_H_NOTES.md.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Mapping

import numpy as np

from .driver import LmerMod
from .modular import parse_formula


def _model_frame(formula: str, data: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """R ``m@frame``: the formula's variables, response first, in order of
    appearance (each once), as the user gave them (DESIGN D9 B1)."""
    f = parse_formula(formula)
    names = dict.fromkeys([f.response] + f.fixed + [v for b in f.bars for v in b.vars + b.group])
    return {k: np.asarray(data[k]) for k in names}


# ---- 1. vcov ----------------------------------------------------------------

def _vcov_dpo(m: LmerMod, sigm: float, correlation: bool):
    """vcov.merMod for an lmer fit: ``V <- sigm^2 * pp$unsc()``, then
    ``as(V, "dpoMatrix")`` and (correlation) ``as(rr, "corMatrix")``.
    Returns (x, corr): x = the dpoMatrix ``@x`` slot (R keeps both triangles),
    corr = its ``@factors$correlation@x`` or None."""
    x = (sigm * sigm) * m.pp.unsc()           # R: sigm^2 is sigm * sigm
    try:
        # shortcut: R's .dsy2dpo positive-definiteness test is approximated by
        # numpy's Cholesky; a borderline matrix may decide differently.
        np.linalg.cholesky(x)
    except np.linalg.LinAlgError as e:
        warnings.warn(f"Computed variance-covariance matrix problem: {e};\nreturning NA matrix")
        return np.full(x.shape, np.nan), (np.full(x.shape, np.nan) if correlation else None)
    corr = None
    if correlation and not np.isnan(sigm):
        sd = np.sqrt(np.diag(x))
        corr = x / sd[:, None] / sd[None, :]      # from@x/sd/rep(sd, each = n)
        np.fill_diagonal(corr, 1.0)
    elif correlation:
        corr = x.copy()
    return x, corr


def _check_hessian(m: LmerMod, use_hessian) -> None:
    h = m.optinfo.derivs.Hessian if m.optinfo.derivs is not None else None
    hess_avail = h is not None and h.shape[0] > len(m.theta)   # never for lmer
    if use_hessian and not hess_avail:
        raise ValueError("'use.hessian'=TRUE specified, but Hessian is unavailable")


def vcov(m: LmerMod, correlation: bool = True, sigm: float | None = None,
         use_hessian: bool | None = None, full: bool = False) -> np.ndarray:
    """R ``as.matrix(vcov(m))``: variance-covariance matrix of the fixed effects,
    rows/columns in ``list(m.fixef)`` order (DESIGN H1). The correlation R
    attaches (``@factors$correlation``) is ``summary(m).vcov_correlation``."""
    if full:
        raise NotImplementedError("vcov(full=TRUE) (joint with the random effects) not implemented")
    _check_hessian(m, use_hessian)
    x, _ = _vcov_dpo(m, m.sigma if sigm is None else sigm, False)
    return np.triu(x) + np.triu(x, 1).T        # as.matrix(<dsy, uplo "U">)


# ---- 4. coef, nobs, ngrps, df.residual, logLik, AIC, BIC, extractAIC, llikAIC ----

def _one_term(m: LmerMod, what: str) -> None:
    if len(m.cnms) != 1:
        raise NotImplementedError(
            f"{what} for models with {len(m.cnms)} random-effects terms needs multi-term "
            "ranef/VarCorr (WP-RE); one term only")


def coef(m: LmerMod) -> dict:
    """R ``coef(m)`` (coefMer): per grouping factor, fixef + ranef per level, as
    ``RanefFrame`` (columns in R's order: RE-only names first, then fixef's)."""
    from .accessors import RanefFrame, ranef
    _one_term(m, "coef()")
    fef = dict(m.fixef)
    ref = ranef(m)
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
    """lme4 ``npar.merMod``: length(beta) + length(par) + useSc."""
    # getParLength: length(par) over the terms' Covariance.us objects = length(theta)
    return len(m.fixef) + len(m.theta) + m.devcomp.dims["useSc"]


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

    def __repr__(self) -> str:
        return f"'log Lik.' {float(self)!r} (df={self.df})"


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
    if m.REML:
        raise NotImplementedError("extractAIC() of a REML fit needs refitML() (WP-CMP) "
                                  "with the bobyqa optimizer (WP-OPT)")
    L = logLik(m)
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
