"""Model construction for lmer, ported from R (lme4 2.0-6, reformulas 0.4.4).

Builds what R's ``lFormula()`` returns and the arrays R's ``mkLmerDevfun()``
hands to the C++ core (``merPredD$new`` / ``lmerResp$new``), for one formula
shape only (DESIGN D5): ``y ~ x + (x | g)`` with numeric ``x``.

Sources (line numbers: lme4 2.0-6 tarball, reformulas 0.4.4 tarball):
  lme4/R/modular.R      mkFormula, lFormula, mkLmerDevfun, chkRank.drop.cols,
                        checkScaleX, checkNlevels, checkZdims
  lme4/R/covariance.R   upReTrms, Covariance.us methods
  lme4/R/AllClass.R     merPredD / lmResp / lmerResp ``initialize``
  lme4/R/utilities.R    mkRespMod
  reformulas/R/mkReTrms.R  mkReTrms, mkBlist
Notes, findings and DESIGN choices: docs/tracks/TRACK_B_NOTES.md.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass
class CSC:
    """R ``dgCMatrix`` slots: ``x`` float64, ``i`` int32 0-based rows, ``p`` int32."""
    x: np.ndarray
    i: np.ndarray
    p: np.ndarray
    shape: tuple[int, int]


@dataclass
class ReTrms:
    """Subset of R's ``reTrms`` (mkReTrms + upReTrms) used downstream."""
    Zt: CSC
    Lambdat: CSC        # x holds placeholders (= Lind); the core sets theta via Lind
    Lind: np.ndarray    # int32, 1-based as in R
    theta: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    cnms: dict[str, list[str]]
    # R reTrms$flist reduced to each factor's levels (accessors; Track E notes E3)
    flist: dict[str, np.ndarray] | None = None


@dataclass
class LFormula:
    """R ``lFormula()`` result. ``y`` is ``model.response(fr)`` (no model frame)."""
    X: np.ndarray       # Fortran order (pitfall 2)
    X_colnames: list[str]
    y: np.ndarray
    reTrms: ReTrms
    REML: bool


@dataclass
class MerPredD:
    """Arguments of ``merPredDCreate``, in its order (R/AllClass.R initializePtr).
    The C++ core keeps views of these buffers and writes into some of them."""
    X: np.ndarray
    Lambdat: CSC
    LamtUt: CSC
    Lind: np.ndarray
    RZX: np.ndarray
    Ut: CSC
    Utr: np.ndarray
    V: np.ndarray
    VtV: np.ndarray
    Vtr: np.ndarray
    Xwts: np.ndarray
    Zt: CSC
    beta0: np.ndarray
    delb: np.ndarray
    delu: np.ndarray
    theta: np.ndarray
    u0: np.ndarray


@dataclass
class LmerResp:
    """Fields of R's ``lmerResp`` (``lmer_Create`` arguments, then ``REML``)."""
    y: np.ndarray
    weights: np.ndarray
    offset: np.ndarray
    mu: np.ndarray
    sqrtXwt: np.ndarray
    sqrtrwt: np.ndarray
    wtres: np.ndarray
    REML: np.ndarray    # int32, length 1 (R integer field)


# ---- formula (DESIGN D2: R formula string; D5: one shape) -------------------

_NAME = r"[A-Za-z.][A-Za-z0-9._]*"
_SHAPE = re.compile(
    rf"^\s*({_NAME})\s*~\s*({_NAME})\s*\+\s*\(\s*({_NAME})\s*\|\s*({_NAME})\s*\)\s*$")
_SUPPORTED = "only formulas of the shape `y ~ x + (x | g)` (plain column names) are implemented (DESIGN D5)"
# (test on the formula string, name of the missing feature); first match wins
_MISSING = [
    (lambda f: "~" not in f or not f.split("~", 1)[0].strip(), "one-sided formulas (no response)"),
    (lambda f: "||" in f, "double-bar `||` random-effects terms"),
    (lambda f: f.count("|") > 1, "more than one random-effects term"),
    (lambda f: re.search(r"\b(us|diag|cs|ar1)\s*\(", f), "covariance-structure specials (us/diag/cs/ar1)"),
    (lambda f: re.search(r"[*:/^%]", f), "interaction / nesting operators"),
    (lambda f: re.search(r"(^|[~+(|\s-])[01](?![\w.])|-", f), "explicit intercept terms (0, 1, -1)"),
    (lambda f: re.search(rf"{_NAME}\s*\(", f), "function calls / transformations in formulas"),
    (lambda f: f.split("~", 1)[1].count("+") > 1, "more than one fixed-effects term"),
]


def parse_formula(formula: str) -> tuple[str, str, str, str]:
    """``"y ~ x + (z | g)"`` -> ``("y", "x", "z", "g")``."""
    m = _SHAPE.match(formula)
    if m:
        return m.groups()
    if "~" in formula and "|" not in formula:
        # R: reformulas::mkReTrms stop() (an error in R too, not a missing feature)
        raise ValueError("No random effects terms specified in formula")
    for test, feature in _MISSING:
        if test(formula):
            raise NotImplementedError(f"{feature} not implemented; {_SUPPORTED}; got {formula!r}")
    raise NotImplementedError(f"{_SUPPORTED}; got {formula!r}")


# ---- data (DESIGN: mapping column name -> 1-D array; see notes) -------------

def _column(data: Mapping[str, Any], name: str) -> np.ndarray:
    if name not in data:
        raise KeyError(f"object '{name}' not found")   # R's model.frame message
    a = np.asarray(data[name])
    if a.ndim != 1:
        raise ValueError(f"column '{name}' must be 1-D, got shape {a.shape}")
    return a


def _isna(a: np.ndarray) -> np.ndarray:
    if a.dtype.kind == "f":
        return np.isnan(a)
    if a.dtype.kind == "O":
        return np.array([v is None or (isinstance(v, float) and v != v) for v in a], bool)
    return np.zeros(a.shape, bool)


def _numeric(a: np.ndarray, name: str) -> np.ndarray:
    if a.dtype.kind not in "biuf":
        # R would build contrasts (model.matrix) for a factor/character column
        raise NotImplementedError(f"non-numeric covariate '{name}' (factor contrasts) not implemented")
    return a.astype(np.float64)


# ---- random-effects terms (reformulas mkReTrms/mkBlist, lme4 upReTrms) -------

def _us_theta_index(nc: int) -> np.ndarray:
    """getThetaIndex.us (covariance.R): 1-based theta index of each stored
    entry of the nc x nc upper-triangular Lambdat block, column-major."""
    snc = np.arange(1, nc + 1)
    a = np.repeat(np.arange(1 - nc, 1), snc)
    cs = np.cumsum(np.arange(nc, 0, -1))
    b = cs[np.concatenate([np.arange(m) for m in snc])]
    return (a + b).astype(np.int32)


def _us_diag(nc: int) -> np.ndarray:
    """0-based ``cumsum(c(1L, nc:2L)) - 1``: diagonal positions in par/theta."""
    return np.cumsum(np.r_[1, np.arange(nc, 1, -1)])[:nc] - 1


def mkReTrms(x: np.ndarray, g: np.ndarray, xname: str, gname: str) -> ReTrms:
    """One term ``(x | g)``: reformulas::mkReTrms(calc.lambdat=FALSE) + lme4 upReTrms."""
    # mkBlist: ff <- factor(g); levels = sorted unique values (DESIGN: collation, notes)
    levels, codes = np.unique(g, return_inverse=True)
    nl = len(levels)
    mm = np.column_stack([np.ones_like(x), x])          # model.matrix(~ x)
    cnms = {gname: ["(Intercept)", xname]}
    n, nc = mm.shape
    # sm <- KhatriRao(fac2sparse(ff), t(mm)); Zt <- drop0(Zt): row = level*nc + col,
    # exact zeros not stored (Zt has 342 entries for sleepstudy, not 360)
    rows = codes[:, None] * nc + np.arange(nc)
    keep = mm != 0
    Zt = CSC(mm[keep].astype(np.float64), rows[keep].astype(np.int32),
             np.r_[0, np.cumsum(keep.sum(1))].astype(np.int32), (nl * nc, n))
    # upReTrms with one Covariance.us(nc) term
    thIdx = _us_theta_index(nc)
    theta = np.zeros(nc * (nc + 1) // 2)
    theta[_us_diag(nc)] = 1.0
    lower = np.full(theta.size, -np.inf)
    lower[_us_diag(nc)] = 0.0
    dp = np.tile(np.arange(1, nc + 1), nl)                                    # getLambdat.dp
    Li = (np.repeat(np.arange(nl) * nc, thIdx.size)
          + np.tile(np.concatenate([np.arange(m) for m in range(1, nc + 1)]), nl))  # getLambdat.i
    Lind = np.tile(thIdx, nl).astype(np.int32)
    Lambdat = CSC(Lind.astype(np.float64), Li.astype(np.int32),
                  np.r_[0, np.cumsum(dp)].astype(np.int32), (nl * nc, nl * nc))
    return ReTrms(Zt, Lambdat, Lind, theta, lower, np.full(theta.size, np.inf), cnms,
                  {gname: levels})


# ---- lFormula -----------------------------------------------------------------

def lFormula(formula: str, data: Mapping[str, Any], REML: bool = True) -> LFormula:
    """R ``lFormula(formula, data, REML)`` with default control and no
    subset/weights/offset/na.action/contrasts."""
    yname, xname, zname, gname = parse_formula(formula)
    if zname != xname:
        # supportable, but the fixed and random covariates would need separate checks
        raise NotImplementedError("random-effects covariate different from the fixed one not implemented")
    cols = {k: _column(data, k) for k in (yname, xname, gname)}
    lengths = {k: len(v) for k, v in cols.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"variable lengths differ: {lengths}")
    if any(_isna(v).any() for v in cols.values()):
        # R's default na.action = na.omit would drop those rows
        raise NotImplementedError("missing values (R's na.action) not implemented")
    n = lengths[yname]
    if n == 0:
        raise ValueError("0 (non-NA) cases")
    x = _numeric(cols[xname], xname)
    y = cols[yname]
    if y.dtype.kind not in "biuf":
        raise ValueError("response must be numeric")     # mkRespMod
    y = y.astype(np.float64)

    reTrms = mkReTrms(x, cols[gname], xname, gname)
    bar = f"{xname} | {gname}"
    # checkNlevels (defaults: check.nlev.gtr.1 = check.nobs.vs.nlev = "stop")
    nlev = reTrms.Zt.shape[0] // len(reTrms.cnms[gname])
    if nlev < 2:
        raise ValueError("grouping factors must have > 1 sampled level")
    if nlev >= n:
        raise ValueError("number of levels of each grouping factor must be < number of "
                         f"observations (problems: {gname})")
    # checkZdims (check.nobs.vs.nRE = "stop", allow.n = FALSE)
    q = reTrms.Zt.shape[0]
    if n <= q:
        raise ValueError(f"number of observations (={n}) <= number of random effects (={q}) "
                         f"for term ({bar}); the random-effects parameters and the residual "
                         "variance (or scale parameter) are probably unidentifiable")

    X = np.asfortranarray(np.column_stack([np.ones(n), x]))   # model.matrix(~ x, fr)
    # chkRank.drop.cols: qr(X, tol = 1e-7, LAPACK = FALSE) rank < p => drop columns.
    # shortcut: for X = [1, x], dqrdc2 rank 1 iff |x - mean(x)| < 1e-7 |x| (|x| := 1 if 0);
    # port the general LINPACK pivoting when X gains columns.
    nx = np.linalg.norm(x) or 1.0
    if np.linalg.norm(x - x.mean()) < 1e-7 * nx:
        raise NotImplementedError("rank-deficient fixed-effects model matrix (R drops columns) not implemented")
    # checkScaleX (check.scaleX = "warning"): non-0/1 columns, sd ratios and sd vs 1
    cont = [j for j in range(X.shape[1]) if not np.all(np.isin(X[:, j], (0.0, 1.0)))]
    sd = X[:, cont].std(axis=0, ddof=1)
    logcomp = np.abs(np.log(sd[:, None] / sd[None, :]))[np.tril_indices(len(sd), -1)]
    if np.any(np.r_[logcomp, np.abs(np.log(sd))] > np.log(1e3)):
        warnings.warn("Some predictor variables are on very different scales: consider rescaling. "
                      "\nYou may also use (g)lmerControl(autoscale = TRUE) to improve numerical stability.")
    return LFormula(X, ["(Intercept)", xname], y, reTrms, REML)


# ---- construction state (mkLmerDevfun up to the devfun) ----------------------

def _csc_copy(A: CSC) -> CSC:
    return CSC(A.x.copy(), A.i.copy(), A.p.copy(), A.shape)


def _csc_matmul(A: CSC, B: CSC) -> CSC:
    """Sparse ``A %*% B`` keeping the symbolic pattern: R's Matrix product stores
    entries that cancel to 0 (checked in R; see notes), and updateLamtUt
    (predModule.cpp) requires every structural entry of Lambdat %*% Ut."""
    xs, rs, p = [], [], [0]
    for j in range(B.shape[1]):
        acc: dict[int, float] = {}
        for kk in range(B.p[j], B.p[j + 1]):
            k, v = B.i[kk], B.x[kk]
            for ii in range(A.p[k], A.p[k + 1]):
                acc[int(A.i[ii])] = acc.get(int(A.i[ii]), 0.0) + A.x[ii] * v
        for r in sorted(acc):
            rs.append(r)
            xs.append(acc[r])
        p.append(len(rs))
    return CSC(np.array(xs, np.float64), np.array(rs, np.int32), np.array(p, np.int32),
               (A.shape[0], B.shape[1]))


def merPredD(X: np.ndarray, Zt: CSC, Lambdat: CSC, Lind: np.ndarray, theta: np.ndarray,
             n: int) -> MerPredD:
    """R ``merPredD$new(Zt, theta, Lambdat, Lind, n, X)`` (AllClass.R initialize),
    no optional arguments. Every buffer is fresh: the core writes into them."""
    N, p = X.shape
    q = Zt.shape[0]
    if not (theta.size > 0 and Lind.size > 0
            and np.array_equal(np.unique(Lind), np.arange(1, theta.size + 1))):
        raise ValueError("Lind must index every element of theta (1-based)")
    if n != N:
        raise NotImplementedError("n != nrow(X) (Ut via sparseMatrix(gl(n, 1, N))) not implemented")
    Lambdat = _csc_copy(Lambdat)
    Ut = _csc_copy(Zt)                                   # Zt + 0
    return MerPredD(
        X=np.array(X, np.float64, order="F"), Lambdat=Lambdat,
        LamtUt=_csc_matmul(Lambdat, Ut), Lind=np.array(Lind, np.int32),
        RZX=np.zeros((q, p), order="F"), Ut=Ut, Utr=np.zeros(q),
        V=np.zeros((n, p), order="F"), VtV=np.zeros((p, p), order="F"), Vtr=np.zeros(p),
        Xwts=np.ones(N), Zt=_csc_copy(Zt), beta0=np.zeros(p), delb=np.zeros(p),
        delu=np.zeros(q), theta=np.array(theta, np.float64), u0=np.zeros(q))


def mkRespMod(y: np.ndarray, REML: int) -> LmerResp:
    """R ``mkRespMod(fr, REML)`` for lmer, no weights/offset (utilities.R), then
    ``lmerResp$new`` / ``lmResp`` initialize (AllClass.R)."""
    y = np.array(y, np.float64)
    if not np.all(np.isfinite(y)):
        raise ValueError("NA/NaN/Inf in 'y'")
    n = y.size
    weights = np.ones(n)
    mu = np.zeros(n)
    sqrtrwt = np.sqrt(weights)
    return LmerResp(y=y, weights=weights, offset=np.zeros(n), mu=mu,
                    sqrtXwt=np.sqrt(weights), sqrtrwt=sqrtrwt, wtres=sqrtrwt * (y - mu),
                    REML=np.array([REML], np.int32))


def mkLmerConstruction(lf: LFormula) -> tuple[MerPredD, LmerResp]:
    """The ``pp`` and ``resp`` that R's ``mkLmerDevfun`` builds, before the core
    is created. (R then evaluates devfun once; that is the core's job.)"""
    if lf.REML:
        raise NotImplementedError("REML not implemented (current slice: REML=FALSE)")
    rt = lf.reTrms
    pp = merPredD(lf.X, rt.Zt, rt.Lambdat, rt.Lind, rt.theta, n=lf.X.shape[0])
    # REMLpass <- if (REML) p else 0L. The "all (Intercept)" start-value branch of
    # mkLmerDevfun is never taken here: cnms always includes x.
    return pp, mkRespMod(lf.y, REML=0)
