"""Inference and summary of a fitted ``LmerMod`` (Track H, WP-INF), ported from R
(lme4 2.0-6, reformulas 0.4.4, Matrix 1.7-5).

Sources (lme4 2.0-6 tarball):
  R/lmer.R      vcov.merMod (2199-2290), summary.merMod (2335-2408)
Findings and DESIGN choices (H*): docs/tracks/TRACK_H_NOTES.md.
"""
from __future__ import annotations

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
