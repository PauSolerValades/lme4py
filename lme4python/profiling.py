"""profile() for lmer fits (Track O, WP-CI), ported from R: lme4 2.0-6.
(Module name: ``profile`` would be shadowed by the exported function, pitfall 22.)

Sources (lme4 2.0-6 tarball):
  R/profile.R     profile.merMod (19-430), get.which, .modelMatrixDrop, devfun2
                  (500-585), confint.thpr (724-790), varianceProf (1260-1285)
  R/covariance.R  getVC/setVC (855-980), getProfPar/setProfPar/getProfLower/Upper
                  (987-1160), convParToProfPar/convProfParToPar (1380-1410), semichol
  R/AllClass.R    merPredD/lmerResp copy() and new() (what devfun2 and the
                  fixed-effect profiles construct)
  splines         interpSpline / backSpline (lme4python/splines.py)
Findings and DESIGN choices (O*): docs/tracks/TRACK_O_NOTES.md.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import splines
from ._capi import lmer_Deviance, lmerRespPtr, merPredDPtr
from .accessors import _tcrossprod
from .modular import CSC, LmerResp, MerPredD, _csc_matmul, merPredD, mkMkTheta
from .qgamma import qchisq
from .linpack import dqrdc2
from .rlapack import chol, eigen_sym


# ---- covariance.R: profile-scale parameters (sd/cor) <-> par -------------------

def _check_kind(rc, profscale: str) -> None:
    if profscale != "sdcor":
        raise NotImplementedError("prof_scale='varcov' not implemented")


def _us_i0(nc: int) -> list[tuple[int, int]]:
    """Strictly lower-triangular (row, col) positions, column-major (R's i0)."""
    return [(i, j) for j in range(nc) for i in range(j + 1, nc)]


def getVC(rc) -> tuple[np.ndarray, np.ndarray]:
    """getVC: (standard deviations, correlations) of the relative factor."""
    nc, par = rc.nc, np.asarray(rc.par, dtype=np.float64)
    if rc.kind == "diag":
        return par.copy(), np.zeros(0)
    if nc <= 1:
        return par.copy(), np.zeros(0)
    if rc.kind in ("cs", "ar1"):                             # par = (sd..., rho) (Track T)
        return par[:-1].copy(), par[-1:].copy()
    L = np.zeros((nc, nc))
    L[np.triu_indices(nc)[::-1]] = par                     # L[i1] <- par (column-major lower)
    S = _tcrossprod(L)
    vcomp = np.sqrt(np.diag(S))
    with np.errstate(divide="ignore", invalid="ignore"):          # R: NaN (0/0) silently
        ccomp = np.array([np.float64(S[i, j]) / vcomp[i] / vcomp[j] for i, j in _us_i0(nc)])
    return vcomp, ccomp


def setVC(rc, vcomp: np.ndarray, ccomp: np.ndarray):
    """setVC: par from (sd, cor); us: semichol(correlation) scaled by column."""
    nc = rc.nc
    if rc.kind == "diag" or nc <= 1:
        return rc.setPar(vcomp)
    if rc.kind in ("cs", "ar1"):                             # par <- c(vcomp, ccomp)
        return rc.setPar(np.r_[vcomp, ccomp])
    S = np.eye(nc)
    for (i, j), v in zip(_us_i0(nc), ccomp):
        S[j, i] = v                                          # S[i0] <- ccomp (upper triangle)
    R = semichol(S)
    RS = R * np.asarray(vcomp)[None, :]                      # * rep(vcomp, each = nc)
    return rc.setPar(np.array([RS[j, i] for j in range(nc) for i in range(j, nc)]))


def semichol(x: np.ndarray, tol: float = 256 * 2.0 ** -53) -> np.ndarray:
    """covariance.R semichol: chol(x), else (positive semidefinite x) the R factor of
    qr(sqrt(values) * t(vectors)) from eigen(t(x), symmetric = TRUE)."""
    try:
        return chol(x)
    except ValueError:
        pass
    values, vectors = eigen_sym(np.asarray(x).T)
    lo, hi = values.min(), values.max()
    if hi < 0 or lo < -tol * hi:
        raise ValueError("'x' is not positive semidefinite")
    if lo < 0:
        values = np.where(values < 0, 0.0, values)
    qr, _, _, _ = dqrdc2(np.sqrt(values)[:, None] * vectors.T)
    k = min(qr.shape)
    return np.triu(qr[:k])                                   # qr.R()


def getProfPar(rc, profscale: str, sc: float | None) -> np.ndarray:
    _check_kind(rc, profscale)
    vcomp, ccomp = getVC(rc)
    if sc is not None:
        vcomp = vcomp * sc
    return np.r_[vcomp, ccomp]


def setProfPar(rc, profscale: str, sc: float | None, value: np.ndarray, pos: int):
    _check_kind(rc, profscale)
    np_, nc = len(rc.par), rc.nc
    if np_ > len(value) - pos:
        raise ValueError("attempt to read past end of 'value'")
    if rc.kind == "diag":
        vcomp = value if np_ == len(value) else value[pos:pos + np_]
        return rc.setPar(vcomp / sc if sc is not None else vcomp)
    if rc.kind in ("cs", "ar1"):
        nc = int(nc > 0) if rc.hom else nc                  # nc.
    vcomp = value[pos:pos + nc]
    ccomp = value[pos + nc:pos + np_]
    if sc is not None:
        vcomp = vcomp / sc
    return setVC(rc, vcomp, ccomp)


def getProfLower(rc, profscale: str) -> np.ndarray:
    _check_kind(rc, profscale)
    if rc.kind != "us":
        return rc.getLower()
    nc = rc.nc
    return np.r_[np.zeros(nc), np.full(nc * (nc - 1) // 2, -1.0)]


def getProfUpper(rc, profscale: str) -> np.ndarray:
    _check_kind(rc, profscale)
    if rc.kind != "us":
        return rc.getUpper()
    nc = rc.nc
    return np.r_[np.full(nc, np.inf), np.full(nc * (nc - 1) // 2, 1.0)]


def _positions(reCovs) -> list[int]:
    return list(np.cumsum([0] + [len(r.par) for r in reCovs])[:-1])


def convParToProfPar(value, reCovs, profscale: str = "sdcor", sc: float | None = None) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    L = [getProfPar(rc.setPar(value[pos:pos + len(rc.par)]), profscale, sc)
         for rc, pos in zip(reCovs, _positions(reCovs))]
    return np.concatenate(L + ([np.array([sc])] if sc is not None else []))


def convProfParToPar(value, reCovs, profscale: str = "sdcor", sc: float | None = None) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return np.concatenate([np.asarray(setProfPar(rc, profscale, sc, value, pos).par, dtype=np.float64)
                           for rc, pos in zip(reCovs, _positions(reCovs))])


# ---- R's reference-class copy()/new() of the C objects ----------------------------

def _csc_c(A: CSC) -> CSC:
    return CSC(A.x.copy(), A.i.copy(), A.p.copy(), A.shape)


def pp_copy(src: MerPredD) -> merPredDPtr:
    """``pp$copy()``: merPredD$new(<deep copies of every field>, n = nrow(V));
    initialize recomputes Ut = Zt + 0 and LamtUt = Lambdat %*% Ut (pattern), then
    initializePtr (Create, setTheta, updateXwts, updateDecomp)."""
    Lambdat, Zt = _csc_c(src.Lambdat), _csc_c(src.Zt)
    Ut = _csc_c(src.Zt)
    pp = MerPredD(X=src.X.copy(order="F"), Lambdat=Lambdat, LamtUt=_csc_matmul(Lambdat, Ut),
                  Lind=src.Lind.copy(), RZX=src.RZX.copy(order="F"), Ut=Ut, Utr=src.Utr.copy(),
                  V=src.V.copy(order="F"), VtV=src.VtV.copy(order="F"), Vtr=src.Vtr.copy(),
                  Xwts=src.Xwts.copy(), Zt=Zt, beta0=src.beta0.copy(), delb=src.delb.copy(),
                  delu=src.delu.copy(), theta=src.theta.copy(), u0=src.u0.copy())
    ptr = merPredDPtr(pp)
    ptr.initializePtr()
    return ptr


def resp_copy(src: LmerResp) -> lmerRespPtr:
    """``resp$copy()`` (lmerResp): every field deep-copied; ptr created lazily in R
    at the first use (same calls: lmer_Create, updateMu(mu - offset), setREML)."""
    r = LmerResp(*(np.array(getattr(src, f)) for f in
                   ("y", "weights", "offset", "mu", "sqrtXwt", "sqrtrwt", "wtres", "REML")))
    ptr = lmerRespPtr(r)
    ptr.initializePtr()
    return ptr


# ---- devfun2 (profile.R) ----------------------------------------------------------

@dataclass
class Devfun2:
    """R ``devfun2(fm, useSc, signames)`` for an LMM: the deviance as a function of
    (sd/cor parameters, sigma), profiled over the fixed effects; attributes as R."""
    fm: Any
    resp: lmerRespPtr
    pp: merPredDPtr               # environment(dd)$pp (a copy of fm@pp)
    mkTheta: Any
    ldW: float
    n: int
    optimum: dict                 # attr "optimum": name -> value (sd/cor, sigma, fixef)
    basedev: float
    paropt: np.ndarray
    stderr: np.ndarray

    def __call__(self, pars) -> float:
        pars = np.asarray(pars, dtype=np.float64)
        pp = pp_copy(self.fm.pp.pp)                   # fresh copy of the predictor
        sig = float(pars[-1])
        try:
            thpars = convProfParToPar(pars, self.fm.reCovs, "sdcor", sc=sig)
        except NotImplementedError:
            raise
        except Exception:                             # R: try(..., silent = TRUE) -> NA
            return math.nan
        lmer_Deviance(pp, self.resp, self.mkTheta(thpars))
        sigsq = sig * sig                              # sig^2
        return (pp.ldL2() - self.ldW + (self.resp.wrss() + pp.sqrL(1.0)) / sigsq
                + self.n * math.log(2 * math.pi * sigsq))


def devfun2(fitted, signames: bool = True):
    from .compare import refitML
    from .confint import profnames
    from .driver import _r_sum
    from .inference import isLMM, summary
    if not isLMM(fitted):                                # GLMM (Track Z1)
        return devfun2_glmm(fitted, signames)
    fm = refitML(fitted)
    mkTheta = mkMkTheta(fm.reCovs)
    basedev = -2 * float(fm.logLik)
    stdErr = summary(fm).coefficients[:, 1].copy()
    pp = pp_copy(fm.pp.pp)
    sig = fm.sigma
    opt = getProfPar_merMod(fm.reCovs, "sdcor", sig)
    names = profnames(fm, signames, useSc=True)
    optimum = dict(zip(names, opt.tolist()))
    optimum.update(fm.fixef)
    resp = resp_copy(fm.resp.resp)
    n = pp.pp.V.shape[0]
    ldW = _r_sum([math.log(w) for w in resp.resp.weights])
    paropt = np.array(fm.optinfo.val, dtype=np.float64)[:len(fm.lf.reTrms.lower)]
    return Devfun2(fm, resp, pp, mkTheta, ldW, n, optimum, basedev, paropt, stdErr)


# ---- devfun2 for a GLMM (Track Z1) -------------------------------------------------------

def glmer_devfun(m):
    """R ``getME(m, "devfun")`` for a glmer fit (lmer.R:2147): ``mkGlmerDevfun(object@frame,
    X, reTrms (the fit's theta), family, nAGQ, verbose, control = glmerControl(compDev,
    tolPwrss))``, i.e. a fresh devfun whose PIRLS starts from mustart at the fitted theta;
    over (theta, beta) for nAGQ > 0, over theta only for nAGQ = 0.
    (R passes the fit's own Lambdat, which the new pp then overwrites; Python copies,
    DESIGN D9: the fit is left unchanged.)"""
    import dataclasses
    from .driver import glmerControl
    from .glmer import mkGlmerDevfun
    lf = dataclasses.replace(m.lf, reTrms=dataclasses.replace(m.lf.reTrms, theta=m.theta.copy()))
    control = dataclasses.replace(glmerControl(), compDev=bool(m.devcomp.dims["compDev"]),
                                  tol_pwrss=m.devcomp.cmp["tolPwrss"])
    return mkGlmerDevfun(lf, m.family, int(m.devcomp.dims["nAGQ"]), control,
                         verbose=int((m.call or {}).get("verbose", 0)))


@dataclass
class Devfun2Glmm:
    """R ``devfun2(fm, useSc = FALSE)`` for a GLMM: the deviance of the devfun
    ``d0 = getME(fm, "devfun")`` as a function of (sd/cor parameters, fixed effects)."""
    fm: Any
    d0: Any
    pp: merPredDPtr               # environment(dd)$pp (a copy of fm@pp)
    np_: int
    nf: int
    n: int
    optimum: dict
    basedev: float
    paropt: np.ndarray
    stderr: np.ndarray

    def __call__(self, pars) -> float:
        pars = np.asarray(pars, dtype=np.float64)
        if len(pars) != self.np_ + self.nf:
            raise ValueError("length(pars) == np + nf is not TRUE")
        try:
            thpars = convProfParToPar(pars, self.fm.reCovs, "sdcor", sc=None)
        except NotImplementedError:
            raise
        except Exception:                             # R: try(..., silent = TRUE) -> NA
            return math.nan
        return self.d0(np.r_[thpars, pars[self.np_:]])


def devfun2_glmm(fm, signames: bool = True) -> Devfun2Glmm:
    from .confint import profnames
    from .inference import summary
    basedev = -2 * float(fm.logLik)                   # refitML(fm) is fm (not REML)
    hasSc = bool(fm.devcomp.dims["useSc"])
    stdErr = summary(fm).coefficients[:, 1].copy()
    pp = pp_copy(fm.pp.pp)
    opt = getProfPar_merMod(fm.reCovs, "sdcor", None)
    optimum = dict(zip(profnames(fm, signames, useSc=False), opt.tolist()))
    optimum.update(fm.fixef)
    np_ = len(fm.theta) + (1 if hasSc else 0)
    n = pp.pp.V.shape[0]
    d0 = glmer_devfun(fm)
    paropt = np.array(fm.optinfo.val, dtype=np.float64)[:len(fm.lf.reTrms.lower)]
    return Devfun2Glmm(fm, d0, pp, np_, len(fm.fixef), n, optimum, basedev, paropt, stdErr)


def getProfPar_merMod(reCovs, profscale: str, sc: float | None) -> np.ndarray:
    L = [getProfPar(rc, profscale, sc) for rc in reCovs]
    return np.concatenate(L + ([np.array([sc])] if sc is not None else []))


# ---- profile.merMod ------------------------------------------------------------------

@dataclass
class Profile:
    """R ``profile(m)`` (class ``thpr``, a data frame): ``columns`` = the numeric
    columns in R's order (``.zeta``, ``.sig01``, ..., ``.sigma``, fixed effects),
    ``par`` = the ``.par`` column (profiled parameter of each row), and R's
    attributes ``forward`` / ``backward`` (name -> splines.PolySpline, or the
    exception R stores as an error object), ``lower``, ``upper`` (DESIGN O3)."""
    columns: dict[str, np.ndarray]
    par: list[str]
    forward: dict[str, Any] = field(default_factory=dict)
    backward: dict[str, Any] = field(default_factory=dict)
    lower: np.ndarray = None
    upper: np.ndarray = None


def _r_chr15(v: float) -> str:
    """as.character(<double>) for paste(): 15 significant digits (only equality of
    these strings matters to unique())."""
    return "NA" if math.isnan(v) else repr(float(f"{v:.15g}"))


def _unique_rows(M: np.ndarray) -> np.ndarray:
    """unique(<matrix>): duplicated.matrix compares rows pasted with 15 digits."""
    seen, keep = set(), []
    for r in range(M.shape[0]):
        key = tuple(_r_chr15(v) for v in M[r])
        if key not in seen:
            seen.add(key)
            keep.append(r)
    return M[keep]


def _sign(x: float) -> float:
    x = float(x)
    return math.nan if math.isnan(x) else float((x > 0) - (x < 0))


def profile(fitted, which=None, alphamax: float = 0.01, maxpts: int = 100, delta=None,
            delta_cutoff: float = 1 / 8, verbose: int = 0, devtol: float = 1e-9,
            devmatchtol: float = 1e-5, maxmult: float = 10, startmethod: str = "prev",
            optimizer: str | None = None, control: dict | None = None, signames: bool = True,
            prof_scale: str = "sdcor") -> Profile:
    """R ``profile(fitted, which, alphamax, maxpts, delta, delta.cutoff, verbose,
    devtol, devmatchtol, maxmult, startmethod, optimizer, control, signames,
    prof.scale)`` (profile.merMod) for an lmer or glmer fit, serial (parallel = "no");
    a GLMM profiles theta and the fixed effects in one loop (devfun2's GLMM branch).
    ``which``: names, ``"theta_"`` / ``"beta_"`` (DESIGN O2)."""
    from .driver import optwrap
    from .confint import get_which
    from .nlmm import check_nlmm, is_nlmm
    if is_nlmm(fitted):                  # R: devfun2's summary() (its warnings), then its error
        from .inference import summary
        summary(fitted)
        check_nlmm(fitted, "profile")
    if prof_scale != "sdcor":
        raise NotImplementedError("prof_scale='varcov' not implemented")
    if verbose:
        raise NotImplementedError("verbose > 0 not implemented")
    if optimizer is None:
        optimizer = fitted.optinfo.optimizer
    control_internal = dict(fitted.optinfo.control) if optimizer == fitted.optinfo.optimizer else {}
    for k in ("xst", "xt"):
        control_internal.pop(k, None)
    if control is not None:
        control_internal.update(control)
    control = control_internal
    from .inference import isGLMM, isLMM
    lmm = isLMM(fitted)
    useSc = lmm                                          # isLMM || isNLMM
    dd = devfun2(fitted, signames=signames)
    if isGLMM(fitted) and fitted.devcomp.dims["useSc"]:
        raise RuntimeError("can't (yet) profile GLMMs with non-fixed scale parameters")
    if not devtol >= 0:
        raise ValueError("devtol >= 0 is not TRUE")
    base = dd.basedev
    paropt = dd.paropt.copy()
    stderr = dd.stderr
    pp = dd.pp
    X_orig = pp.pp.X
    n = dd.n
    p = len(pp.pp.beta0)
    names = list(dd.optimum)
    opt = np.array(list(dd.optimum.values()), dtype=np.float64)
    nptot = len(opt)
    nvp = nptot - p
    which = get_which(which, nvp, nptot, names)
    ncol = 1 + nptot
    res = np.tile(np.r_[0.0, opt], (maxpts, 1))
    cutoff = math.sqrt(qchisq(1 - alphamax, nptot))
    if delta is None:
        delta = cutoff * delta_cutoff

    def nextpar(mat, cc, r, absstep, lower=-math.inf, upper=math.inf, minstep=1e-6):
        pvals = mat[[r - 1, r], cc]
        zeta = mat[[r - 1, r], 0]
        num = pvals[1] - pvals[0]
        denom = zeta[1] - zeta[0]
        if math.isnan(denom) or denom == 0:
            warnings.warn("Last two rows have identical or NA .zeta values: using minstep")
            step = minstep
        else:
            step = absstep * num / denom
            if step < 0:
                warnings.warn("unexpected decrease in profile: using minstep")
                step = minstep
            elif r > 0 and abs(step) > (maxstep := abs(maxmult * num)):
                step = _sign(step) * maxstep
        return min(upper, max(lower, pvals[1] + _sign(num) * step))

    def nextstart(mat, pind, r):
        if startmethod == "global":
            s = opt[:npar1]
        elif startmethod == "prev":
            s = mat[r, 1:1 + npar1]
        elif startmethod == "extrap":
            raise ValueError("not yet implemented")
        else:
            raise ValueError("invalid nextstart method")
        return np.delete(s, pind) if pind < len(s) else s.copy()

    def mkpar(np_, w, pw, pmw):
        par = np.zeros(np_)
        par[w] = pw
        par[np.arange(np_) != w] = pmw
        return par

    def fillmat(mat, lowcut, upcut, zetafun, cc):
        nr = mat.shape[0]
        i = 1
        while (i < nr - 1 and not math.isnan(mat[i, cc]) and lowcut < mat[i, cc] < upcut
               and not math.isnan(curzeta := abs(mat[i, 0])) and curzeta <= cutoff):
            np_ = nextpar(mat, cc, i, delta, lowcut, upcut)
            ns = nextstart(mat, cc - 1, i)
            mat[i + 1, :] = zetafun(np_, ns)
            i += 1
        return mat[~np.isnan(mat[:, 0])]

    reCovs = fitted.reCovs
    sc_lo, sc_up = ([0.0], [np.inf]) if useSc else ([], [])
    lower = np.concatenate([getProfLower(rc, prof_scale) for rc in reCovs] + [sc_lo, np.full(p, -np.inf)])
    upper = np.concatenate([getProfUpper(rc, prof_scale) for rc in reCovs] + [sc_up, np.full(p, np.inf)])
    npar1 = nvp if lmm else nptot
    b0 = dd(opt[:npar1])
    if not abs(b0 - base) / abs(b0) <= devmatchtol:        # all.equal(target = b0, base, tol)
        raise RuntimeError(
            "Profiling over both the residual variance and\nfixed effects is not numerically "
            "consistent with\nprofiling over the fixed effects only (relative difference: "
            f"{abs(dd(opt[:npar1]) / base - 1):1.4g});\nconsider adjusting devmatchtol")
    seqnvp = [w for w in range(npar1) if w in which]
    lowvp, upvp = lower[:npar1], upper[:npar1]
    ans: dict[str, np.ndarray] = {}
    forspl: dict[str, Any] = {}
    bakspl: dict[str, Any] = {}

    def splines_for(pname, x, z):
        f, b = profSplines(x, z)
        if isinstance(b, Exception):
            warnings.warn(f"non-monotonic profile for {pname}")
        return f, b

    for w in seqnvp:
        pw = opt[w]
        lowcut, upcut = lower[w], upper[w]

        def zeta(xx, start, w=w, pw=pw):
            def fn(x):
                return dd(mkpar(npar1, w, xx, x))
            try:
                ores = optwrap(optimizer, fn, start, lower=np.delete(lowvp, w),
                               upper=np.delete(upvp, w), control=control)
            except NotImplementedError:
                raise
            except Exception:                         # R: tryCatch(error = NULL)
                ores = None
            if ores is None:
                devdiff = pars = math.nan
            else:
                devdiff = ores["fval"] - base
                pars = ores["par"]
            if math.isnan(devdiff):
                warnings.warn("NAs detected in profiling")
                return np.full(ncol, math.nan)
            if devdiff < -devtol:
                raise RuntimeError("profiling detected new, lower deviance "
                                   f"(deviance diff = {abs(devdiff):1.3g}, tolerance = {devtol:1.3g})")
            if devdiff < 0:
                warnings.warn(f"slightly lower deviances (diff={devdiff:g}) detected")
            if devdiff <= 0:
                devdiff = devtol
            zz = _sign(xx - pw) * math.sqrt(devdiff)
            r = np.r_[zz, mkpar(npar1, w, xx, pars)]
            return np.r_[r, pp.beta(1.0)] if lmm else r

        pres, nres = res.copy(), res.copy()
        shiftpar = 1e-3 if pw == 0 else pw * 1.01
        # lme4 2.1-0: pw*1.01 can fall outside the bounds: step halfway to the bound
        # instead, or away from the bound if pw is on it
        if shiftpar >= upcut:
            shiftpar = (pw + upcut) / 2 if pw < upcut else 2 * pw - shiftpar
        elif shiftpar <= lowcut:
            shiftpar = (pw + lowcut) / 2 if pw > lowcut else 2 * pw - shiftpar
        nres[0, :] = pres[1, :] = zeta(shiftpar, np.delete(opt[:npar1], w))
        upperf = fillmat(pres, lowcut, upcut, zeta, w + 1)
        lowerf = fillmat(nres, lowcut, upcut, zeta, w + 1) if pw > lowcut else nres
        bres = _unique_rows(np.vstack([upperf, lowerf]))
        pname = names[w]
        bres = bres[np.argsort(bres[:, w + 1], kind="stable")]
        ans[pname] = bres
        forspl[pname], bakspl[pname] = splines_for(pname, bres[:, w + 1], bres[:, 0])

    # fixed effects, profiled separately (LMM)
    reCovs_f = fitted.reCovs
    mkTheta = mkMkTheta(reCovs_f)
    offset_orig = fitted.resp.resp.offset.copy()
    fitted_lower = fitted.lf.reTrms.lower.copy()
    fp = [j for j in range(p) if j + nvp in which] if lmm else []
    rr = None
    if fp:
        w0 = fitted.resp.resp.weights.copy()
        y = fitted.resp.resp.y.copy()
        # new(lmerResp, y) then rr$setWeights(w0): weights, sqrtrwt = sqrt(w0) and ldW (the
        # constructor's same Eigen sum); sqrtXwt stays 1, as in R (Track T)
        rr_buf = LmerResp(y=y, weights=w0, offset=np.zeros(len(y)),
                          mu=np.zeros(len(y)), sqrtXwt=np.ones(len(y)), sqrtrwt=np.sqrt(w0),
                          wtres=y * 1.0, REML=np.array([0], np.int32))
        rr = lmerRespPtr(rr_buf)
        rr.initializePtr()                            # rr$setWeights(...) creates it
    for j in fp:
        est = opt[nvp + j]
        std = stderr[j]
        Xw = X_orig[:, j].copy()
        Xdrop = np.delete(X_orig, j, axis=1)
        src = pp.pp
        pp1 = merPredDPtr(merPredD(Xdrop, src.Zt, src.Lambdat, src.Lind, src.theta, n=Xdrop.shape[0]))
        pp1.initializePtr()

        def fe_zeta(fw, start=None, j=j, est=est, Xw=Xw, pp1=pp1):
            rr.resp.offset[:] = Xw * fw + offset_orig       # rr$setOffset(): writes the buffer

            def devfun(par):
                return lmer_Deviance(pp1, rr, mkTheta(np.array(par, dtype=np.float64)))
            ores = optwrap(optimizer, devfun, paropt, lower=fitted_lower)
            fv = ores["fval"]
            sig = math.sqrt((rr.wrss() + pp1.sqrL(1.0)) / n)
            ppars = convParToProfPar(ores["par"], fitted.reCovs, prof_scale, sc=sig)
            with np.errstate(invalid="ignore"):
                z = _sign(fw - est) * math.sqrt(fv - base) if fv - base >= 0 else math.nan
            return np.r_[z, ppars, mkpar(p, j, fw, pp1.beta(1.0))]

        pres, nres = res.copy(), res.copy()
        nres[0, :] = pres[1, :] = fe_zeta(est + delta * std)
        poff = nvp + 1 + j
        upperf = fillmat(pres, -math.inf, math.inf, fe_zeta, poff)
        lowerf = fillmat(nres, -math.inf, math.inf, fe_zeta, poff)
        bres = _unique_rows(np.vstack([upperf, lowerf]))
        nj = names[nvp + j]
        ans[nj] = bres[np.argsort(bres[:, poff], kind="stable")]
        forspl[nj], bakspl[nj] = splines_for(nj, bres[:, poff], bres[:, 0])

    allrows = np.vstack(list(ans.values())) if ans else np.zeros((0, ncol))
    par = [k for k, v in ans.items() for _ in range(v.shape[0])]
    cols = dict(zip([".zeta"] + names, (allrows[:, k].copy() for k in range(ncol))))
    return Profile(cols, par, forspl, bakspl, lower[seqnvp], upper[seqnvp])


# ---- varianceProf / logProf (profile.R) ------------------------------------------------

def _rename(pr: Profile, sig: list[str], new: dict[str, str]) -> Profile:
    ren = lambda k: new.get(k, k)
    return Profile({ren(k): v.copy() for k, v in pr.columns.items()}, [ren(p) for p in pr.par],
                   {ren(k): v for k, v in pr.forward.items()},
                   {ren(k): v for k, v in pr.backward.items()}, pr.lower, pr.upper)


def _refit_splines(x: Profile, nm: str, rows) -> None:
    x.forward[nm], x.backward[nm] = profSplines(x.columns[nm][rows], x.columns[".zeta"][rows])


# ---- lme4 2.1-0 profSplines: monotone Hermite fallback (profile.R) -----------------------

def _r_all(v: np.ndarray):
    """R all() of a logical vector with NA (nan in ``v``'s source): False / None (NA) / True."""
    v = list(v)
    if any(x is False for x in v):
        return False
    return None if any(x is None for x in v) else True


def _r_cmp(a: np.ndarray, op) -> list:
    """Elementwise R comparison: NA (nan) operands give NA (None)."""
    return [None if math.isnan(x) else bool(op(x)) for x in a]


def _r_or(a, b):
    """R ``a || b`` (b evaluated lazily)."""
    if a is True:
        return True
    bv = b()
    return bv if a is False else (True if bv is True else None)


def _r_and(a, b):
    """R ``a && b`` (b evaluated lazily)."""
    if a is False:
        return False
    bv = b()
    return bv if a is True else (False if bv is False else None)


def splineDerivRange(sp) -> tuple[np.ndarray, np.ndarray]:
    """profile.R splineDerivRange: exact (lo, hi) of the first derivative of a cubic
    polySpline on each interval between knots."""
    kn = sp.knots
    cf = sp.coefficients
    h = np.diff(kn)
    k = len(h)
    c1, c2, c3 = cf[:k, 1], cf[:k, 2], cf[:k, 3]
    qh = c1 + 2 * c2 * h + 3 * c3 * (h * h)                # R: h^2 = h * h
    with np.errstate(invalid="ignore"):
        lo = np.minimum(c1, qh)                             # pmin/pmax: NA propagates
        hi = np.maximum(c1, qh)
    with np.errstate(divide="ignore", invalid="ignore"):
        ds = -c2 / (3 * c3)
        # shortcut: an NA in `inside` (NaN coefficients) is FALSE here; R would stop
        # ("NAs are not allowed in subscripted assignments"); unreachable for profiles
        inside = (c3 != 0) & (ds > 0) & (ds < h)
        qs = (c1 - (c2 * c2) / (3 * c3))[inside]
    lo[inside] = np.minimum(lo[inside], qs)
    hi[inside] = np.maximum(hi[inside], qs)
    return lo, hi


def isMonotoneSpline(sp):
    """profile.R isMonotoneSpline (R's NA as None)."""
    if sp is None or isinstance(sp, Exception):
        return False
    lo, hi = splineDerivRange(sp)
    return _r_or(_r_all(_r_cmp(lo, lambda x: x >= 0)),
                 lambda: _r_all(_r_cmp(hi, lambda x: x <= 0)))


def monoHermiteSpline(x: np.ndarray, y: np.ndarray) -> "splines.PolySpline":
    """profile.R monoHermiteSpline: the monotone cubic Hermite interpolant (Fritsch-Butland
    slopes, as PCHIP) as a polySpline (NA outside the knots, not natural)."""
    o = np.argsort(x, kind="stable")                        # order(x)
    x, y = x[o], y[o]
    n = len(x)
    h = np.diff(x)
    s = np.diff(y) / h
    m = np.zeros(n)
    m[0] = s[0]
    m[n - 1] = s[n - 2]
    if n > 2:
        k = np.arange(1, n - 1)
        w1 = 2 * h[k] + h[k - 1]
        w2 = h[k] + 2 * h[k - 1]
        m[k] = (w1 + w2) / (w1 / s[k - 1] + w2 / s[k])
    i = np.arange(n - 1)
    coeff = np.column_stack([y, m, np.r_[(3 * s - 2 * m[i] - m[i + 1]) / h, 0.0],
                             np.r_[(m[i] + m[i + 1] - 2 * s) / (h * h), 0.0]])
    return splines.PolySpline(x.copy(), np.asfortranarray(coeff))


def profSplines(x: np.ndarray, z: np.ndarray):
    """lme4 2.1-0 profile.R profSplines(.zeta ~ <par>, data): (forward, backward) splines;
    an error object (Exception) where R's tryCatch keeps one. When the natural splines are
    not monotone but the profile points are, monotone Hermite splines instead."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    forspl = None
    try:
        forspl = splines.interpSpline(x, z, na_omit=True)
        bakspl = splines.backSpline(forspl)
    except Exception as e:                             # R: tryCatch(error = function(e) e)
        bakspl = e
    mono = _r_and(isMonotoneSpline(forspl), lambda: isMonotoneSpline(bakspl))
    if mono is None:
        raise ValueError("missing value where TRUE/FALSE needed")
    if not mono:
        keep = ~(np.isnan(x) | np.isnan(z))                # na.omit(data[, c(pname, ".zeta")])
        o = np.argsort(x[keep], kind="stable")
        dx, dzeta = x[keep][o], z[keep][o]
        dz = np.diff(dzeta)
        if len(dx) >= 2 and len(np.unique(dx)) == len(dx) and (np.all(dz > 0) or np.all(dz < 0)):
            forspl = monoHermiteSpline(dx, dzeta)
            bakspl = monoHermiteSpline(dzeta, dx)
    return forspl, bakspl


def varianceProf(pr: Profile, ranef: bool = True) -> Profile:
    """R ``varianceProf(x, ranef)``: the profile on the variance scale (``.sigNN``
    -> ``.sigsqNN`` squared, ``.sigma`` -> ``.sigmasq``), splines recomputed."""
    import re
    pat = r"^\.sig" if ranef else r"^\.sigma"
    sigs = [k for k in pr.columns if re.match(pat, k)]
    if not sigs:
        return pr
    sigP = r"^(\.sig(ma)?)" if ranef else r"^(\.sigma)"
    x = _rename(pr, sigs, {k: re.sub(sigP, r"\1sq", k, count=1) for k in pr.columns})
    for old in sigs:
        nm = re.sub(sigP, r"\1sq", old, count=1)
        x.columns[nm] = x.columns[nm] * x.columns[nm]                 # x^2
        _refit_splines(x, nm, [k for k, p in enumerate(x.par) if p == nm])
    return x


def logProf(pr: Profile, base: float = math.e, ranef: bool = True) -> Profile:
    """R ``logProf(x, base, ranef)`` (``log(pr)``): ``.sigNN`` -> ``.lsigNN`` on the
    log scale; rows with a non-finite log are dropped, splines recomputed."""
    import re
    sigP = r"^\.sig" if ranef else r"^\.sigma"
    repP = ".lsig" if ranef else ".lsigma"
    sigs = [k for k in pr.columns if re.match(sigP, k)]
    if not sigs:
        return pr
    x = _rename(pr, sigs, {k: re.sub(sigP, repP, k, count=1) for k in pr.columns})
    lb = 1.0 if base == math.e and math.log(base) == 1.0 else math.log(base)

    def rlog(v):
        if base == 10:
            return math.log10(v) if v > 0 else (-math.inf if v == 0 else math.nan)
        if base == 2:
            return math.log2(v) if v > 0 else (-math.inf if v == 0 else math.nan)
        return (math.log(v) if v > 0 else (-math.inf if v == 0 else math.nan)) / lb
    new = [re.sub(sigP, repP, k, count=1) for k in sigs]
    for nm in new:
        x.columns[nm] = np.array([rlog(float(v)) for v in x.columns[nm]])
        rows = [k for k, p in enumerate(x.par) if p == nm and math.isfinite(x.columns[nm][k])]
        _refit_splines(x, nm, rows)
    keep = np.all(np.isfinite(np.column_stack([x.columns[nm] for nm in new])), axis=1)
    x.columns = {k: v[keep] for k, v in x.columns.items()}
    x.par = [p for p, k in zip(x.par, keep) if k]
    return x
