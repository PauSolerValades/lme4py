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
from .linpack import daxpy, ddot, dqrdc2


# R's NA_real_ (a NaN with low word 1954): kept apart from NaN, as R prints them apart
NA_REAL = float(np.array([0x7FF00000000007A2], dtype=np.uint64).view(np.float64)[0])


def is_na(x) -> np.ndarray:
    """R's ``R_IsNA``: NaN whose low 32 bits are 1954 (NaN that is not NA: False)."""
    a = np.atleast_1d(np.asarray(x, dtype=np.float64))
    return np.isnan(a) & ((a.view(np.uint64) & np.uint64(0xFFFFFFFF)) == 1954)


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
    coef[k:] = NA_REAL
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


def _r_var(x: np.ndarray) -> float:
    from .driver import _r_var as v
    return v(x)


def summary_lm(z: LmFit) -> dict:
    """R ``summary.lm(z)`` (correlation = FALSE): R's list as a dict with R's names in
    R's order; ``coefficients`` = (matrix p x 4, rownames, colnames)."""
    from .pt import pt
    p = z.rank
    rdf = z.df_residual
    if p == 0:
        raise NotImplementedError("summary.lm of a rank-0 fit not implemented")
    n = z.qr.shape[0]
    r = z.residuals
    f = z.fitted_values
    if z.offset is not None:
        f = f - z.offset
    w = z.weights
    if w is None:
        if z.intercept:
            d = f - _r_mean(f)
            mss = _r_sum(d * d)
        else:
            mss = _r_sum(f * f)
        rss = _r_sum(r * r)
    else:
        if z.intercept:
            m = _r_sum(w * f / _r_sum(w))
            d = f - m
            mss = _r_sum(w * (d * d))
        else:
            mss = _r_sum(w * (f * f))
        rss = _r_sum(w * (r * r))
        r = np.sqrt(w) * r
    with np.errstate(invalid="ignore", divide="ignore"):
        resvar = np.float64(rss) / rdf
    if math.isfinite(resvar):
        mf = _r_mean(f)
        if resvar < (mf * mf + _r_var(f)) * 1e-30:
            warnings.warn("essentially perfect fit: summary may be unreliable")
    R = chol2inv(z.qr, p)
    with np.errstate(invalid="ignore"):
        se = np.sqrt(np.diag(R) * resvar)
    names = list(z.coefficients)
    piv = [names[k - 1] for k in z.pivot[:p]]
    est = np.array([z.coefficients[k] for k in piv])
    with np.errstate(invalid="ignore", divide="ignore"):
        tval = est / se
    pval = np.array([2 * pt(abs(t), rdf, False) for t in tval])
    ans = {"residuals": r,
           "coefficients": (np.column_stack([est, se, tval, pval]), piv,
                            ["Estimate", "Std. Error", "t value", "Pr(>|t|)"]),
           "aliased": {k: bool(np.isnan(v)) for k, v in z.coefficients.items()},
           "sigma": float(np.sqrt(resvar)),
           "df": (p, rdf, z.qr.shape[1])}
    if p != int(z.intercept):
        df_int = 1 if z.intercept else 0
        with np.errstate(invalid="ignore", divide="ignore"):
            ans["r.squared"] = float(np.float64(mss) / (mss + rss))
            ans["adj.r.squared"] = float(1 - (1 - ans["r.squared"]) * (np.float64(n - df_int) / rdf))
            ans["fstatistic"] = (float((np.float64(mss) / (p - df_int)) / resvar), p - df_int, rdf)
    else:
        ans["adj.r.squared"] = 0.                   # R: r.squared <- adj.r.squared <- 0
        ans["r.squared"] = 0.
    ans["cov.unscaled"] = (R, piv)
    if w is not None:
        ans = {"weights": w, **ans}
    return ans


def _outer(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """R ``x %o% y`` = tcrossprod(x, y): a k = 1 matrix product, so each entry is
    0 + x[i] * y[j] (BLAS / simple_tcrossprod accumulate from +0: -0 becomes +0)."""
    with np.errstate(invalid="ignore"):
        return 0.0 + x[:, None] * y[None, :]


def _format_perc(probs, digits: int = 3) -> list[str]:
    """stats:::.format_perc: paste(format(100 * probs, trim = TRUE, scientific = FALSE,
    digits = digits), "%")."""
    from .rformat import encodeReal, formatReal
    x = [100 * p for p in probs]
    w, d, e = formatReal(x, digits, scipen=1000)
    return [encodeReal(v, 0, d, 0).strip() + " %" for v in x]


def confint_lm(z: LmFit, level: float = 0.95) -> tuple[np.ndarray, list[str], list[str]]:
    """R ``confint.lm(z, level = level)``: (matrix, rownames, colnames); aliased
    coefficients get NA rows (vcov(complete = TRUE))."""
    from .pt import qt
    s = summary_lm(z)
    R, piv = s["cov.unscaled"]
    names = list(z.coefficients)
    sig2 = s["sigma"] * s["sigma"]
    V = np.full((len(names), len(names)), NA_REAL)
    idx = [names.index(k) for k in piv]
    V[np.ix_(idx, idx)] = sig2 * R
    with np.errstate(invalid="ignore"):
        ses = np.sqrt(np.diag(V))
    a = (1 - level) / 2
    a = [a, 1 - a]
    fac = np.array([qt(p, z.df_residual) for p in a])
    if np.any(np.isnan(fac)):
        warnings.warn("NaNs produced")
    cf = np.array(list(z.coefficients.values()))
    with np.errstate(invalid="ignore"):                  # NA (a signalling NaN) operands
        ci = cf[:, None] + _outer(ses, fac)
    return ci, names, _format_perc(a, 3)


# ---- glm (binomial / poisson / gaussian families of R's stats, family.c) ----------------

_EPS = 2.220446049250313e-16
_THRESH, _MTHRESH, _INVEPS = 30., -30., 1 / 2.220446049250313e-16


def _vexp(x) -> np.ndarray:
    return np.array([math.exp(v) for v in np.asarray(x, np.float64)])     # libm (pitfall 115)


def _vlog(x) -> np.ndarray:
    return np.array([math.log(v) if v > 0 else (-math.inf if v == 0 else -math.nan)
                     for v in np.asarray(x, np.float64)])


def _y_log_y(y: float, mu: float) -> float:
    return y * math.log(y / mu) if y != 0. else 0.


class _Family:
    """The stats family functions glm.fit calls, for one family/link pair."""

    def __init__(self, family: str, link: str):
        if (family, link) not in (("binomial", "logit"), ("poisson", "log"),
                                  ("gaussian", "identity")):
            raise NotImplementedError(f"glm family {family}({link}) not implemented in lmList")
        self.family, self.link = family, link

    def linkfun(self, mu):
        if self.link == "logit":
            return _vlog(mu / (1 - mu))
        if self.link == "log":
            return _vlog(mu)
        return np.asarray(mu, np.float64)

    def linkinv(self, eta):
        if self.link == "logit":
            out = []
            for e in eta:
                t = _EPS if e < _MTHRESH else (_INVEPS if e > _THRESH else math.exp(e))
                out.append(t / (1 + t))
            return np.array(out)
        if self.link == "log":
            return np.maximum(_vexp(eta), _EPS)
        return np.asarray(eta, np.float64)

    def mu_eta(self, eta):
        if self.link == "logit":
            out = []
            for e in eta:
                opexp = 1 + math.exp(e)
                out.append(_EPS if (e > _THRESH or e < _MTHRESH) else
                           math.exp(e) / (opexp * opexp))
            return np.array(out)
        if self.link == "log":
            return np.maximum(_vexp(eta), _EPS)
        return np.ones(len(eta))

    def variance(self, mu):
        if self.family == "binomial":
            return mu * (1 - mu)
        if self.family == "poisson":
            return mu
        return np.ones(len(mu))

    def dev_resids(self, y, mu, wt):
        mu = np.broadcast_to(np.asarray(mu, np.float64), y.shape)
        if self.family == "binomial":
            return np.array([2 * w * (_y_log_y(a, m) + _y_log_y(1 - a, 1 - m))
                             for a, m, w in zip(y, mu, wt)])
        if self.family == "poisson":
            r = mu * wt
            p = y > 0
            with np.errstate(divide="ignore", invalid="ignore"):
                full = wt * (y * _vlog(y / mu) - (y - mu))
            r = np.where(p, full, r)
            return 2 * r
        return wt * ((y - mu) * (y - mu))

    def valid(self, eta, mu) -> bool:
        if self.family == "binomial":
            return bool(np.all(np.isfinite(mu)) and np.all((mu > 0) & (mu < 1)))
        if self.family == "poisson":
            return bool(np.all(np.isfinite(mu)) and np.all(mu > 0))
        return True


def glm(formula: str, data: Mapping[str, Any], family, weights=None, offset=None) -> LmFit:
    """R ``glm(formula, family, data, weights, offset)`` (glm.fit, glm.control
    defaults epsilon = 1e-8, maxit = 25) for binomial-logit (vector or two-column
    response), poisson-log and gaussian-identity."""
    from .inference import _matprod
    from .rformula import fixed_part
    fam = _Family(family.family, family.link)
    fx = fixed_part(formula, data, weights=weights, offset=offset, allow_matrix=True)
    x = np.asarray(fx.X, np.float64)
    Y = np.asarray(fx.y, np.float64)
    nobs = Y.shape[0]
    nvars = x.shape[1]
    w0 = (np.ones(nobs) if fx.weights is None else np.asarray(fx.weights, np.float64))
    off = np.zeros(nobs) if fx.offset is None else np.asarray(fx.offset, np.float64)
    if nvars == 0:
        raise NotImplementedError("glm with an empty model not implemented")
    # family$initialize
    weights = w0
    if fam.family == "binomial":
        if Y.ndim == 2:
            if np.any(np.abs(Y - np.round(Y)) > 1e-3):
                warnings.warn("non-integer counts in a binomial glm!")
            n = Y[:, 0] + Y[:, 1]
            with np.errstate(invalid="ignore", divide="ignore"):
                y = Y[:, 0] / n
            y[n == 0] = 0
            weights = weights * n
            mustart = (n * y + 0.5) / (n + 1)
        else:
            y = Y
            if np.any((y < 0) | (y > 1)):
                raise ValueError("y values must be 0 <= y <= 1")
            mustart = (weights * y + 0.5) / (weights + 1)
    elif fam.family == "poisson":
        y = Y
        if np.any(y < 0):
            raise ValueError("negative values not allowed for the 'Poisson' family")
        mustart = y + 0.1
    else:
        y = Y
        mustart = y.copy()
    eta = fam.linkfun(mustart)
    mu = fam.linkinv(eta)
    if not fam.valid(eta, mu):
        raise ValueError("cannot find valid starting values: please specify some")
    devold = _r_sum(fam.dev_resids(y, mu, weights))
    boundary = conv = False
    start = np.zeros(nvars)        # (coefold: only read by the step halving, not ported)
    eps_ctrl, maxit = 1e-8, 25
    fit = None
    coef = start
    for it in range(1, maxit + 1):
        good = weights > 0
        varmu = fam.variance(mu)[good]
        if np.any(np.isnan(varmu)):
            raise ValueError("NAs in V(mu)")
        if np.any(varmu == 0):
            raise ValueError("0s in V(mu)")
        mev = fam.mu_eta(eta)
        if np.any(np.isnan(mev[good])):
            raise ValueError("NAs in d(mu)/d(eta)")
        good = (weights > 0) & (mev != 0)
        if not good.any():
            conv = False
            warnings.warn(f"no observations informative at iteration {it}")
            break
        z = (eta - off)[good] + (y - mu)[good] / mev[good]
        w = np.sqrt((weights[good] * (mev[good] * mev[good])) / fam.variance(mu)[good])
        fit = Cdqrls(x[good] * w[:, None], z * w, min(1e-7, eps_ctrl / 1000))
        if not np.all(np.isfinite(fit["coefficients"])):
            conv = False
            warnings.warn(f"non-finite coefficients at iteration {it}")
            break
        if nobs < fit["rank"]:
            raise ValueError(f"X matrix has rank {fit['rank']}, but only {nobs} observations")
        start = start.copy()
        start[fit["pivot"] - 1] = fit["coefficients"]
        eta = _matprod(x, start[:, None])[:, 0]
        eta = eta + off
        mu = fam.linkinv(eta)
        dev = _r_sum(fam.dev_resids(y, mu, weights))
        boundary = False
        if not math.isfinite(dev):
            raise NotImplementedError("glm.fit step halving (non-finite deviance) not implemented")
        if not fam.valid(eta, mu):
            raise NotImplementedError("glm.fit step halving (out of bounds) not implemented")
        if abs(dev - devold) / (0.1 + abs(dev)) < eps_ctrl:
            conv = True
            coef = start
            break
        devold = dev
        coef = start
    if not conv:
        warnings.warn("glm.fit: algorithm did not converge")
    if boundary:
        warnings.warn("glm.fit: algorithm stopped at boundary value")
    eps = 10 * _EPS
    if fam.family == "binomial" and (np.any(mu > 1 - eps) or np.any(mu < eps)):
        warnings.warn("glm.fit: fitted probabilities numerically 0 or 1 occurred")
    if fam.family == "poisson" and np.any(mu < eps):
        warnings.warn("glm.fit: fitted rates numerically 0 occurred")
    coef = np.array(coef, dtype=np.float64)
    if fit["rank"] < nvars:
        coef[fit["pivot"][fit["rank"]:] - 1] = NA_REAL
    residuals = (y - mu) / fam.mu_eta(eta)
    wt = np.zeros(nobs)
    wt[good] = w * w
    intercept = "(Intercept)" in fx.X_colnames        # attr(terms, "intercept") > 0
    wtdmu = _r_sum(weights * y) / _r_sum(weights) if intercept else fam.linkinv(off)
    nulldev = _r_sum(fam.dev_resids(y, wtdmu, weights))
    n_ok = nobs - int(np.sum(weights == 0))
    if offset is not None and intercept:
        raise NotImplementedError("glm with an offset (null deviance refit) not implemented")
    d = np.sqrt(np.maximum(fam.dev_resids(y, mu, weights), 0))
    out = LmFit(dict(zip(fx.X_colnames, coef.tolist())), residuals, mu, fit["rank"],
                n_ok - fit["rank"], fit["qr"], fit["qraux"], fit["pivot"], intercept,
                wt, None if fx.offset is None else off, y, family=fam, prior_weights=weights,
                deviance=dev, null_deviance=nulldev, iter=it, df_null=n_ok - int(intercept),
                converged=conv, boundary=boundary)
    # residuals.glm(type = "deviance"): all 0 when df.residual is 0 (a saturated group)
    out.extra["deviance_resid"] = np.where(y > mu, d, -d) if out.df_residual > 0 else np.zeros(len(mu))
    return out


def summary_glm(z: LmFit) -> dict:
    """R ``summary.glm(z)`` for dispersion-1 families (binomial, poisson); gaussian
    estimates the dispersion (t tests)."""
    from .pchisq import pnorm
    from .pt import pt
    df_r = z.df_residual
    est_disp = False
    if z.family.family in ("poisson", "binomial"):
        dispersion = 1.
    elif df_r > 0:
        est_disp = True
        r = z.residuals
        dispersion = _r_sum((z.weights * (r * r))[z.weights > 0]) / df_r
    else:
        est_disp = True
        dispersion = math.nan
    p = z.rank
    names = list(z.coefficients)
    piv = [names[k - 1] for k in z.pivot[:p]]
    coef_p = np.array([z.coefficients[k] for k in piv])
    cu = chol2inv(z.qr, p)
    cov = dispersion * cu
    s_err = np.sqrt(np.diag(cov))
    tvalue = coef_p / s_err
    if not est_disp:
        pv = np.array([2 * pnorm(-abs(t), True, False) for t in tvalue])
        cols = ["Estimate", "Std. Error", "z value", "Pr(>|z|)"]
    else:
        pv = np.array([2 * pt(-abs(t), df_r) for t in tvalue])
        cols = ["Estimate", "Std. Error", "t value", "Pr(>|t|)"]
    return {"family": z.family, "deviance": z.deviance, "aic": None, "contrasts": None,
            "df.residual": df_r, "null.deviance": z.null_deviance, "df.null": z.df_null,
            "iter": z.iter, "deviance.resid": z.extra["deviance_resid"],
            "coefficients": (np.column_stack([coef_p, s_err, tvalue, pv]), piv, cols),
            "aliased": {k: bool(np.isnan(v)) for k, v in z.coefficients.items()},
            "dispersion": dispersion, "df": (p, df_r, z.qr.shape[1]),
            "cov.unscaled": (cu, piv), "cov.scaled": (cov, piv)}
