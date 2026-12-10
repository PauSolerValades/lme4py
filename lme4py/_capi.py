"""ctypes binding to liblme4core.so (src/lme4_capi.h, DESIGN D6/D10).

Mirrors R's reference classes ``merPredD`` / ``lmerResp`` (lme4 2.0-6
R/AllClass.R): ``initializePtr`` and the methods the lmer path calls, with R's
names. The C core keeps views of the numpy buffers held by the ``MerPredD`` /
``LmerResp`` dataclasses and writes into them, as R's core writes into R's
vectors. So buffers are passed as-is (never copied): a wrong dtype or layout
raises instead of being converted, and the dataclass is kept alive as long as
the C object.
"""
from __future__ import annotations

import ctypes as C
import math
import os
import warnings
import weakref
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .modular import CSC, LmerResp, MerPredD

CAPI_VERSION = 12

_P = C.POINTER(C.c_double)
_PI = C.POINTER(C.c_int)


class _dvec(C.Structure):
    _fields_ = [("x", _P), ("len", C.c_int)]


class _ivec(C.Structure):
    _fields_ = [("x", _PI), ("len", C.c_int)]


class _dmat(C.Structure):
    _fields_ = [("x", _P), ("nrow", C.c_int), ("ncol", C.c_int)]


class _chmfactor(C.Structure):                    # v5: lme4_chmfactor (a view)
    _fields_ = ([(k, C.c_int) for k in ("n", "minor", "ordering", "is_ll", "is_super",
                                         "is_monotonic")]
                + [("Perm", _PI), ("ColCount", _PI), ("nzmax", C.c_int)]
                + [(k, _PI) for k in ("p", "i", "nz", "next", "prev")] + [("x", _P)]
                + [(k, C.c_int) for k in ("nsuper", "ssize", "xsize", "maxcsize", "maxesize")]
                + [(k, _PI) for k in ("super", "pi", "px", "s")])


@dataclass
class CHMfactor:
    """R ``getME(m, "L")`` / ``pp$L()``: Matrix's ``dCHMsimpl`` / ``dCHMsuper`` as
    CHF2M fills it (slot names kept; DESIGN N3). ``type`` = (ordering, is_ll,
    is_super, is_monotonic, maxcsize, maxesize) as R's ``type`` slot; ``perm`` is
    None for the natural ordering (R: empty); 0-based indices as in R's slots."""
    Dim: tuple[int, int]
    perm: np.ndarray | None
    colcount: np.ndarray
    type: tuple[int, ...]
    x: np.ndarray
    p: np.ndarray | None = None      # simplicial
    i: np.ndarray | None = None
    nz: np.ndarray | None = None
    nxt: np.ndarray | None = None
    prv: np.ndarray | None = None
    super: np.ndarray | None = None  # supernodal
    pi: np.ndarray | None = None
    px: np.ndarray | None = None
    s: np.ndarray | None = None


def _ints(ptr, n: int) -> np.ndarray:
    return np.ctypeslib.as_array(ptr, shape=(n,)).astype(np.int32) if n else np.empty(0, np.int32)


# v11 (Track N1): lme4_nlmod_fn(env, lp, n, npar, mu, gradient) -> status
_NLMOD = C.CFUNCTYPE(C.c_int, C.c_void_p, _P, C.c_int, C.c_int, _P, _P)
# v12 (Track Q1): lme4_link_fn(env, x, n, out), lme4_dist_fn(env, y, mu, wt, n, out)
_LINKFN = C.CFUNCTYPE(C.c_int, C.c_void_p, _P, C.c_int, _P)
_DISTFN = C.CFUNCTYPE(C.c_int, C.c_void_p, _P, _P, _P, C.c_int, _P)


class _family_fns(C.Structure):                   # v12: lme4_family_fns
    _fields_ = [("linkfun", _LINKFN), ("linkinv", _LINKFN), ("mu_eta", _LINKFN),
                ("variance", _LINKFN), ("dev_resids", _DISTFN), ("env", C.c_void_p)]


class _csc(C.Structure):
    _fields_ = [("values", _P), ("rowind", _PI), ("colptr", _PI),
                ("nrow", C.c_int), ("ncol", C.c_int), ("nnz", C.c_int)]


def _find_library() -> Path:
    # $LME4PYTHON_LIB wins; then the installed wheel's _lib/ (hatch_build.py, Track X
    # DESIGN); then the dev build (zig-out/, old build/).
    env = os.environ.get("LME4PYTHON_LIB")
    if env:
        path = Path(env)
    else:
        here = Path(__file__).resolve().parent
        path = here / "_lib" / "liblme4core.so"
        if not path.is_file():
            path = here.parent / "zig-out" / "lib" / "liblme4core.so"
        if not path.is_file():
            path = here.parent / "build" / "liblme4core.so"
    if not path.is_file():
        raise ImportError(f"lme4 core library not found at {path}; run `zig build`")
    return path


class _CoreLib(C.CDLL):
    """The core library. BLAS/LAPACK names (``dgemm_``, ``openblas_set_num_threads``)
    resolve through its dependencies (dlsym); the wheel's scipy-openblas32 prefixes
    every symbol with ``scipy_``, so fall back to that name (Track X)."""

    def __getitem__(self, name):
        try:
            return super().__getitem__(name)
        except AttributeError as e:
            try:
                return super().__getitem__("scipy_" + name)
            except AttributeError:
                raise e from None


def _load() -> C.CDLL:
    lib = _CoreLib(str(_find_library()))
    lib.lme4_capi_version.restype = C.c_int
    lib.lme4_last_error.restype = C.c_char_p
    if lib.lme4_capi_version() != CAPI_VERSION:
        raise ImportError(f"lme4 core C API v{lib.lme4_capi_version()}, need v{CAPI_VERSION}")
    lib.lme4_last_warning_count.restype = C.c_int                  # v7 (Track V)
    lib.lme4_last_warning.argtypes, lib.lme4_last_warning.restype = [C.c_int], C.c_char_p
    sig = {
        "lme4_merPredDCreate": [_dmat, _csc, _csc, _ivec, _dmat, _csc, _dvec, _dmat, _dmat,
                                _dvec, _dvec, _csc, _dvec, _dvec, _dvec, _dvec, _dvec,
                                C.POINTER(C.c_void_p)],
        "lme4_lmer_Create": [_dvec] * 7 + [C.POINTER(C.c_void_p)],
        "lme4_merPredDsetTheta": [C.c_void_p, _P, C.c_int],
        "lme4_merPredDupdateXwts": [C.c_void_p, _P, C.c_int],
        "lme4_merPredDupdateDecomp": [C.c_void_p, _P, C.c_int, C.c_int],
        "lme4_lm_updateMu": [C.c_void_p, _P, C.c_int, _P],
        "lme4_lmer_setREML": [C.c_void_p, C.c_int],
        "lme4_lmer_Deviance": [C.c_void_p, C.c_void_p, _P, C.c_int, _P],
        "lme4_lm_wrss": [C.c_void_p, _P],
        "lme4_merPredDldL2": [C.c_void_p, _P],
        "lme4_merPredDldRX2": [C.c_void_p, _P],
        "lme4_merPredDsqrL": [C.c_void_p, C.c_double, _P],
        "lme4_merPredDL": [C.c_void_p, C.POINTER(_chmfactor)],
        "lme4_merPredDcondVar": [C.c_void_p, C.c_int, _PI, _PI, _PI, _PI, _PI, C.c_int, _P],
        "lme4_glm_Create": [C.c_char_p, C.c_char_p, C.c_double, C.POINTER(_family_fns)]
                            + [_dvec] * 9
                            + [C.POINTER(C.c_void_p)],
        "lme4_glm_setTheta": [C.c_void_p, C.c_double],
        "lme4_glm_updateWts": [C.c_void_p, _P],
        "lme4_glm_updateMu": [C.c_void_p, _P, C.c_int, _P],
        "lme4_glm_setOffset": [C.c_void_p, _P, C.c_int],
        "lme4_glm_mu": [C.c_void_p, _P],
        "lme4_glm_eta": [C.c_void_p, _P],
        "lme4_glm_resDev": [C.c_void_p, _P],
        "lme4_glm_wrss": [C.c_void_p, _P],
        "lme4_glm_aic": [C.c_void_p, _P],
        "lme4_glm_Laplace": [C.c_void_p, C.c_double, C.c_double, C.c_double, _P],
        "lme4_glmFamily_Create": [C.c_char_p, C.c_char_p, C.c_double,
                                   C.POINTER(_family_fns), C.POINTER(C.c_void_p)],
        "lme4_pwrssUpdate": [C.c_void_p, C.c_void_p, C.c_int, C.c_double, C.c_int, C.c_int],
        "lme4_glmerLaplace": [C.c_void_p, C.c_void_p, C.c_int, C.c_double, C.c_int,
                              C.c_int, C.c_int, C.c_int, C.c_double, _P],
        "lme4_glmerAGQ": [C.c_void_p, C.c_void_p, C.c_double, C.c_int, _dmat, _ivec,
                          C.c_double, C.c_int, C.c_int, C.c_double, _P],
        "lme4_glm_phi": [C.c_void_p, _P],
        # v11 (Track N1): nlmer
        "lme4_nls_Create": [_dvec] * 8 + [_NLMOD, C.c_void_p, C.c_int, C.POINTER(C.c_void_p)],
        "lme4_nls_Laplace": [C.c_void_p, C.c_double, C.c_double, C.c_double, _P],
        "lme4_nls_updateMu": [C.c_void_p, _P, C.c_int, _P],
        "lme4_nls_wrss": [C.c_void_p, _P],
        "lme4_nlmerLaplace": [C.c_void_p, C.c_void_p, _P, C.c_int, _P, C.c_int, _P, C.c_int,
                              C.c_int, C.c_int, C.c_double, C.c_int, _P],
    }
    for name in ("devResid", "muEta", "sqrtWrkWt", "variance", "wrkResids", "wrkResp",
                 "wtWrkResp"):
        sig[f"lme4_glm_{name}"] = [C.c_void_p, _P]
    for name in ("link", "linkInv", "muEta", "variance"):
        sig[f"lme4_glmFamily_{name}"] = [C.c_void_p, _P, C.c_int, _P]
    sig["lme4_glmFamily_devResid"] = [C.c_void_p, _P, _P, _P, C.c_int, _P]
    for name in ("beta", "u", "b", "linPred"):
        sig[f"lme4_merPredD{name}"] = [C.c_void_p, C.c_double, _P]
    for name in ("RX", "unsc"):                    # v4 (Track H): p x p
        sig[f"lme4_merPredD{name}"] = [C.c_void_p, _P]
    # v5 (Track P): NelderMead_*
    sig["lme4_NelderMead_Create"] = [_dvec] * 5 + [C.POINTER(C.c_void_p)]
    sig["lme4_NelderMead_newf"] = [C.c_void_p, C.c_double, _PI]
    for name, t in (("setForce_stop", C.c_int), ("setFtol_abs", C.c_double),
                    ("setFtol_rel", C.c_double), ("setIprint", C.c_int),
                    ("setMaxeval", C.c_int), ("setMinf_max", C.c_double),
                    ("value", _P), ("xeval", _P), ("xpos", _P)):
        sig[f"lme4_NelderMead_{name}"] = [C.c_void_p, t]
    for name, args in sig.items():
        f = getattr(lib, name)
        f.argtypes, f.restype = args, C.c_int
    for name in ("lme4_merPredD_free", "lme4_lmerResp_free", "lme4_NelderMead_free",
                 "lme4_glmResp_free", "lme4_glmFamily_free", "lme4_nlsResp_free"):
        getattr(lib, name).argtypes, getattr(lib, name).restype = [C.c_void_p], None
    return lib


_lib = _load()


def blas_kind() -> str:
    """Which BLAS the loaded core uses: ``"system"`` (dev build, conda OpenBLAS) or
    ``"scipy-openblas"`` (installed wheel: scipy-openblas32, names prefixed
    ``scipy_``). Tests use this to keep the dev build bitwise vs R and switch to the
    documented tolerances for installed wheels (DESIGN E6 option A)."""
    try:
        _lib["scipy_dgemm_"]        # only scipy-openblas32 exports the scipy_ names
    except AttributeError:
        return "system"
    return "scipy-openblas"


def _check(status: int) -> None:
    # v7: the call's warnings first (R: Rf_warning before a later Rf_error), as R's text (C4)
    for k in range(_lib.lme4_last_warning_count()):
        warnings.warn(_lib.lme4_last_warning(k).decode(), stacklevel=3)
    if status == 0:
        return
    msg = (_lib.lme4_last_error() or b"").decode()
    raise (ValueError if status == -1 else RuntimeError)(msg)   # -1 = LME4_ERR_ARGUMENT


def _buf(a: np.ndarray, dtype: str, name: str, ndim: int) -> np.ndarray:
    if not (isinstance(a, np.ndarray) and a.dtype == np.dtype(dtype) and a.ndim == ndim
            and a.flags.f_contiguous and a.flags.writeable):
        raise TypeError(f"{name}: need a writeable, column-major {dtype} array of {ndim} dims "
                        f"(the core writes into it; no implicit copy)")
    return a


def _dv(a, name):
    a = _buf(a, "<f8", name, 1)
    return _dvec(a.ctypes.data_as(_P), a.size)


def _iv(a, name):
    a = _buf(a, "<i4", name, 1)
    return _ivec(a.ctypes.data_as(_PI), a.size)


def _dm(a, name):
    a = _buf(a, "<f8", name, 2)
    return _dmat(a.ctypes.data_as(_P), a.shape[0], a.shape[1])


def _cs(m: CSC, name):
    x, i, p = _buf(m.x, "<f8", name + ".x", 1), _buf(m.i, "<i4", name + ".i", 1), \
        _buf(m.p, "<i4", name + ".p", 1)
    return _csc(x.ctypes.data_as(_P), i.ctypes.data_as(_PI), p.ctypes.data_as(_PI),
                m.shape[0], m.shape[1], x.size)


def _in(v, name) -> tuple:
    """Read-only double input (copied by the core into its own storage, as in R)."""
    a = np.ascontiguousarray(v, dtype="<f8").ravel()
    return a, a.ctypes.data_as(_P), a.size


class merPredDPtr:
    """R: merPredD$ptr() and the methods lmer uses (AllClass.R)."""

    def __init__(self, pp: MerPredD):
        self.pp = pp                       # keeps the mapped buffers alive
        h = C.c_void_p()
        _check(_lib.lme4_merPredDCreate(
            _dm(pp.X, "X"), _cs(pp.Lambdat, "Lambdat"), _cs(pp.LamtUt, "LamtUt"),
            _iv(pp.Lind, "Lind"), _dm(pp.RZX, "RZX"), _cs(pp.Ut, "Ut"), _dv(pp.Utr, "Utr"),
            _dm(pp.V, "V"), _dm(pp.VtV, "VtV"), _dv(pp.Vtr, "Vtr"), _dv(pp.Xwts, "Xwts"),
            _cs(pp.Zt, "Zt"), _dv(pp.beta0, "beta0"), _dv(pp.delb, "delb"),
            _dv(pp.delu, "delu"), _dv(pp.theta, "theta"), _dv(pp.u0, "u0"), C.byref(h)))
        self.h = h.value
        weakref.finalize(self, _lib.lme4_merPredD_free, self.h)
        self._p, self._q, self._n = pp.X.shape[1], pp.Zt.shape[0], pp.X.shape[0]

    def initializePtr(self) -> None:
        """Rest of R's merPredD$initializePtr after merPredDCreate."""
        self.setTheta(self.pp.theta)
        self.updateXwts(self.pp.Xwts)
        _check(_lib.lme4_merPredDupdateDecomp(self.h, None, 0, 0))

    def setTheta(self, theta) -> None:
        a, p, n = _in(theta, "theta")
        _check(_lib.lme4_merPredDsetTheta(self.h, p, n))

    def updateXwts(self, wts) -> None:
        a, p, n = _in(wts, "wts")
        _check(_lib.lme4_merPredDupdateXwts(self.h, p, n))

    def _vec(self, name: str, fac: float, size: int) -> np.ndarray:
        out = np.empty(size)
        _check(getattr(_lib, f"lme4_merPredD{name}")(self.h, fac, out.ctypes.data_as(_P)))
        return out

    def beta(self, fac: float) -> np.ndarray: return self._vec("beta", fac, self._p)
    def u(self, fac: float) -> np.ndarray: return self._vec("u", fac, self._q)
    def b(self, fac: float) -> np.ndarray: return self._vec("b", fac, self._q)
    def linPred(self, fac: float) -> np.ndarray: return self._vec("linPred", fac, self._n)

    def _scalar(self, fn, *args) -> float:
        out = C.c_double()
        _check(fn(self.h, *args, C.byref(out)))
        return out.value

    def sqrL(self, fac: float) -> float: return self._scalar(_lib.lme4_merPredDsqrL, fac)
    def ldL2(self) -> float: return self._scalar(_lib.lme4_merPredDldL2)
    def ldRX2(self) -> float: return self._scalar(_lib.lme4_merPredDldRX2)

    def _mat(self, name: str) -> np.ndarray:      # v4 (Track H): R merPredDRX / merPredDunsc
        out = np.empty((self._p, self._p), order="F")
        _check(getattr(_lib, f"lme4_merPredD{name}")(self.h, out.ctypes.data_as(_P)))
        return out

    def RX(self) -> np.ndarray: return self._mat("RX")
    def unsc(self) -> np.ndarray: return self._mat("unsc")

    def L(self) -> CHMfactor:
        """v5 (Track N): R ``pp$L()`` = ``.Call(merPredDL, ptr)``, copied as R's CHF2M does."""
        f = _chmfactor()
        _check(_lib.lme4_merPredDL(self.h, C.byref(f)))
        n, sup = f.n, bool(f.is_super)
        if f.minor < n:                            # CHF2M's check (LL': not positive)
            raise RuntimeError(f"leading principal minor of order {f.minor + 1} is not positive")
        typ = (f.ordering, 1 if sup else f.is_ll, int(sup), 1 if sup else f.is_monotonic,
               f.maxcsize if sup else 0, f.maxesize if sup else 0)
        x = np.ctypeslib.as_array(f.x, shape=(f.xsize if sup else f.nzmax,)).copy()
        out = CHMfactor((n, n), None if f.ordering == 0 else _ints(f.Perm, n),   # 0 = CHOLMOD_NATURAL
                        _ints(f.ColCount, n), typ, x)
        if sup:
            out.super, out.pi, out.px = (_ints(getattr(f, k), f.nsuper + 1) for k in ("super", "pi", "px"))
            out.s = _ints(f.s, f.ssize)
        else:
            out.p, out.i, out.nz = _ints(f.p, n + 1), _ints(f.i, f.nzmax), _ints(f.nz, n)
            out.nxt, out.prv = _ints(f.next, n + 2), _ints(f.prev, n + 2)
        return out

    def condVar(self, terms: list, nlevs, nctot, offsets) -> list[np.ndarray]:
        """v5 (Track N): R ``.Call(merPredDcondVar, ptr, rePos$new(m))``, rePos's
        fields as arguments (``terms``: per factor, its 1-based term numbers).
        Returns per factor an nctot x nctot x nlevs array (unscaled)."""
        ia = lambda v: np.ascontiguousarray(v, dtype="<i4")
        tp = ia(np.cumsum([0] + [len(t) for t in terms]))
        tt, nl, nc, off = ia([k for t in terms for k in t]), ia(nlevs), ia(nctot), ia(offsets)
        out = np.empty(int(np.sum(nc.astype(np.int64) ** 2 * nl)))
        p = lambda a: a.ctypes.data_as(_PI)
        _check(_lib.lme4_merPredDcondVar(self.h, len(terms), p(nl), p(nc), p(tp), p(tt),
                                         p(off), off.size, out.ctypes.data_as(_P)))
        res, k = [], 0
        for c, n in zip(nc.tolist(), nl.tolist()):
            res.append(out[k:k + c * c * n].reshape((c, c, n), order="F"))
            k += c * c * n
        return res


class lmerRespPtr:
    """R: lmerResp$ptr() and the methods lmer uses (AllClass.R)."""

    def __init__(self, resp: LmerResp):
        self.resp = resp
        h = C.c_void_p()
        _check(_lib.lme4_lmer_Create(
            _dv(resp.y, "y"), _dv(resp.weights, "weights"), _dv(resp.offset, "offset"),
            _dv(resp.mu, "mu"), _dv(resp.sqrtXwt, "sqrtXwt"), _dv(resp.sqrtrwt, "sqrtrwt"),
            _dv(resp.wtres, "wtres"), C.byref(h)))
        self.h = h.value
        weakref.finalize(self, _lib.lme4_lmerResp_free, self.h)

    def initializePtr(self) -> None:
        """Rest of R's lmerResp$initializePtr after lmer_Create."""
        self.updateMu(self.resp.mu - self.resp.offset)
        _check(_lib.lme4_lmer_setREML(self.h, int(self.resp.REML[0])))

    def updateMu(self, gamma) -> float:
        a, p, n = _in(gamma, "gamma")
        out = C.c_double()
        _check(_lib.lme4_lm_updateMu(self.h, p, n, C.byref(out)))
        return out.value

    def wrss(self) -> float:
        out = C.c_double()
        _check(_lib.lme4_lm_wrss(self.h, C.byref(out)))
        return out.value


def lmer_Deviance(pp: merPredDPtr, resp: lmerRespPtr, theta) -> float:
    """R: .Call(lmer_Deviance, pp$ptr(), resp$ptr(), theta)."""
    a, p, n = _in(theta, "theta")
    out = C.c_double()
    _check(_lib.lme4_lmer_Deviance(pp.h, resp.h, p, n, C.byref(out)))
    return out.value


class NelderMead:
    """R: the ``NelderMead`` reference class (AllClass.R) over lme4's C++
    Nelder_Mead (src/core/optimizer.cpp; C API v5, Track P). R's methods, R's names."""

    def __init__(self, lower, upper, xst, x0, xt):
        lower, upper, xst, x0, xt = (np.array(v, dtype="<f8").ravel()
                                     for v in (lower, upper, xst, x0, xt))
        n = lower.size
        for ok, what in ((n > 0, "(n <- length(lower <- as.numeric(lower))) > 0L"),
                         (upper.size == n, "length(upper <- as.numeric(upper)) == n"),
                         (np.all(lower < upper), "all(lower < upper)"),
                         (xst.size == n, "length(xst <- as.numeric(xst)) == n"),
                         (np.all(xst != 0), "all(xst != 0)"),
                         (x0.size == n, "length(x0 <- as.numeric(x0)) == n"),
                         (np.all(x0 >= lower), "all(x0 >= lower)"),
                         (np.all(x0 <= upper), "all(x0 <= upper)"),
                         (np.all(np.isfinite(x0)), "all(is.finite(x0))"),
                         (xt.size == n, "length(xt <- as.numeric(xt)) == n"),
                         (np.all(xt > 0), "all(xt > 0)")):
            if not ok:                                  # R stopifnot()
                raise ValueError(f"{what} is not TRUE")
        self._n = n
        h = C.c_void_p()
        dv = [_dvec(a.ctypes.data_as(_P), a.size) for a in (lower, upper, xst, x0, xt)]
        _check(_lib.lme4_NelderMead_Create(*dv, C.byref(h)))   # the core copies them
        self.h = h.value
        weakref.finalize(self, _lib.lme4_NelderMead_free, self.h)

    def newf(self, value: float) -> int:
        st = C.c_int()
        _check(_lib.lme4_NelderMead_newf(self.h, float(value), C.byref(st)))
        return st.value

    def setForceStop(self, stp: bool = True) -> None:
        _check(_lib.lme4_NelderMead_setForce_stop(self.h, int(bool(stp))))

    def setFtolAbs(self, fta: float) -> None:
        _check(_lib.lme4_NelderMead_setFtol_abs(self.h, float(fta)))

    def setFtolRel(self, ftr: float) -> None:
        _check(_lib.lme4_NelderMead_setFtol_rel(self.h, float(ftr)))

    def setMaxeval(self, mxev: int) -> None:
        _check(_lib.lme4_NelderMead_setMaxeval(self.h, int(mxev)))    # Rf_asInteger

    def setMinfMax(self, minf: float) -> None:
        _check(_lib.lme4_NelderMead_setMinf_max(self.h, float(minf)))

    def setIprint(self, iprint: int) -> None:
        _check(_lib.lme4_NelderMead_setIprint(self.h, int(iprint)))   # Rf_asInteger

    def value(self) -> float:
        out = C.c_double()
        _check(_lib.lme4_NelderMead_value(self.h, C.byref(out)))
        return out.value

    def _vec(self, name: str) -> np.ndarray:
        out = np.empty(self._n)
        _check(getattr(_lib, f"lme4_NelderMead_{name}")(self.h, out.ctypes.data_as(_P)))
        return out

    def xeval(self) -> np.ndarray: return self._vec("xeval")
    def xpos(self) -> np.ndarray: return self._vec("xpos")


class _FamilyFns:
    """R's family list closures as the v12 callbacks (Track Q1, DESIGN D42): the C core
    calls them where lme4's C++ Rf_evals the closure. ``closures`` maps callback names
    (linkfun, linkinv, mu_eta, variance, dev_resids) to numpy functions; missing ones
    are NULL. A closure's exception is stored (``error``) and the callback returns 1, so
    nothing unwinds through C; ``run`` re-raises it after the C call (as N1-5)."""

    def __init__(self, closures: dict):
        self.error = None
        self._keep = []

        def wrap(f, nin):
            def cb(env, *args):                         # never unwinds into C
                try:
                    n, out = args[nin], args[nin + 1]
                    xs = [np.ctypeslib.as_array(a, shape=(n,)) if n else np.empty(0)
                          for a in args[:nin]]
                    r = np.asarray(f(*xs), dtype=np.float64)
                    if r.shape != (n,):
                        raise ValueError(f"family closure returned shape {r.shape}, need ({n},)")
                    if n:
                        np.ctypeslib.as_array(out, shape=(n,))[:] = r
                    return 0
                except BaseException as e:   # noqa: BLE001 -- carried to the caller
                    self.error = e
                    return 1
            fn = (_DISTFN if nin == 3 else _LINKFN)(cb)
            self._keep.append(fn)                       # alive as long as the handle
            return fn
        self.struct = _family_fns(**{k: wrap(f, 3 if k == "dev_resids" else 1)
                                     for k, f in closures.items()})

    def run(self, status: int) -> None:
        err, self.error = self.error, None
        try:
            _check(status)
        except (ValueError, RuntimeError):
            if err is not None:
                raise err from None
            raise
        if err is not None:      # R: a closure's error always stops; never seen swallowed
            raise err


def _r_family(family: str, link: str) -> _FamilyFns:
    from .glmer import family_closures                  # the R closure ports (glmer.py)
    return _FamilyFns(family_closures(family, link))


class glmRespPtr:
    """R: glmResp$ptr() (AllClass.R) over the v8 C API. Fields as R's ``glm_Create``
    arguments; the core holds its own storage, but the numpy buffers are kept alive.
    v12: the family's R closures (``glmer.family_closures``) go with it, as R's list."""

    def __init__(self, family, link, theta, y, weights, offset, mu, sqrtXwt, sqrtrwt,
                 wtres, eta, nv):
        arrs = [np.ascontiguousarray(v, dtype="<f8").ravel()
                for v in (y, weights, offset, mu, sqrtXwt, sqrtrwt, wtres, eta, nv)]
        self._keep = arrs
        self._fns = _r_family(family, link)
        h = C.c_void_p()
        self._run(_lib.lme4_glm_Create(family.encode(), link.encode(), float(theta),
                                       C.byref(self._fns.struct),
                                       *[_dv(a, n) for a, n in zip(arrs, "y weights offset mu "
                                         "sqrtXwt sqrtrwt wtres eta n".split())], C.byref(h)))
        self.h = h.value
        weakref.finalize(self, _lib.lme4_glmResp_free, self.h)

    def _run(self, status: int) -> None:
        self._fns.run(status)

    def _scalar(self, fn, *args) -> float:
        out = C.c_double()
        self._run(fn(self.h, *args, C.byref(out)))
        return out.value

    def _vec(self, name, size) -> np.ndarray:
        out = np.empty(size)
        self._run(getattr(_lib, f"lme4_glm_{name}")(self.h, out.ctypes.data_as(_P)))
        return out

    def setTheta(self, theta) -> None: self._run(_lib.lme4_glm_setTheta(self.h, float(theta)))
    def updateWts(self) -> float: return self._scalar(_lib.lme4_glm_updateWts)
    def updateMu(self, gamma) -> float:
        a, p, n = _in(gamma, "gamma")
        return self._scalar(_lib.lme4_glm_updateMu, p, n)
    def setOffset(self, offset) -> None:
        a, p, n = _in(offset, "offset")
        self._run(_lib.lme4_glm_setOffset(self.h, p, n))
    def mu(self, size) -> np.ndarray: return self._vec("mu", size)
    def eta(self, size) -> np.ndarray: return self._vec("eta", size)
    def devResid(self, size) -> np.ndarray: return self._vec("devResid", size)
    def wrkResids(self, size) -> np.ndarray: return self._vec("wrkResids", size)
    def sqrtWrkWt(self, size) -> np.ndarray: return self._vec("sqrtWrkWt", size)
    def resDev(self) -> float: return self._scalar(_lib.lme4_glm_resDev)
    def wrss(self) -> float: return self._scalar(_lib.lme4_glm_wrss)
    def aic(self) -> float: return self._scalar(_lib.lme4_glm_aic)
    def phi(self) -> float: return self._scalar(_lib.lme4_glm_phi)      # v10 (lme4 2.1-0)
    def Laplace(self, ldL2, ldRX2, sqrL) -> float:
        return self._scalar(_lib.lme4_glm_Laplace, float(ldL2), float(ldRX2), float(sqrL))


class glmFamilyPtr:
    """R: glmFamily reference class over the v8 C API; v12: with the family's R closures
    (``glmer.family_closures``) for what lme4's C++ has no class for; ``closures`` (name ->
    numpy function, as ``family_closures`` returns) replaces them (R: a user's family list)."""

    def __init__(self, family, link, theta=1.0, closures=None):
        self._fns = _r_family(family, link) if closures is None else _FamilyFns(closures)
        h = C.c_void_p()
        self._fns.run(_lib.lme4_glmFamily_Create(family.encode(), link.encode(), float(theta),
                                                 C.byref(self._fns.struct), C.byref(h)))
        self.h = h.value
        weakref.finalize(self, _lib.lme4_glmFamily_free, self.h)

    def _arr(self, name, x) -> np.ndarray:
        a, p, n = _in(x, "x")
        out = np.empty(n)
        self._fns.run(getattr(_lib, f"lme4_glmFamily_{name}")(self.h, p, n,
                                                              out.ctypes.data_as(_P)))
        return out

    def linkFun(self, mu): return self._arr("link", mu)
    def linkInv(self, eta): return self._arr("linkInv", eta)
    def muEta(self, eta): return self._arr("muEta", eta)
    def variance(self, mu): return self._arr("variance", mu)

    def devResid(self, y, mu, wt) -> np.ndarray:
        iy, im, iw = _in(y, "y"), _in(mu, "mu"), _in(wt, "wt")   # arrays alive in the call
        n = iy[2]
        if not (im[2] == iw[2] == n):
            raise ValueError("devResid: y, mu, wt must have the same length")
        out = np.empty(n)
        self._fns.run(_lib.lme4_glmFamily_devResid(self.h, iy[1], im[1], iw[1], n,
                                                   out.ctypes.data_as(_P)))
        return out


def glmerLaplace(pp, resp, nAGQ, tol, maxit, verbose=0, dispProfile=True,
                 maxPhiIter=100, qEff=math.nan) -> float:
    """R (2.1-0): .Call(glmerLaplace, pp$ptr(), resp$ptr(), nAGQ, tol, maxit, verbose,
    dispProfile, maxPhiIter, qEff); defaults as glmerLaplaceHandle's (qEff NA = nan)."""
    out = C.c_double()
    resp._run(_lib.lme4_glmerLaplace(pp.h, resp.h, int(nAGQ), float(tol), int(maxit),
                                  int(verbose), int(bool(dispProfile)), int(maxPhiIter),
                                  float(qEff), C.byref(out)))
    return out.value


def glmerAGQ(pp, resp, tol, maxit, GQmat, fac, verbose=0, dispProfile=True,
             maxPhiIter=100, qEff=math.nan) -> float:
    """R (2.1-0): .Call(glmerAGQ, pp$ptr(), resp$ptr(), tol, maxit, GQmat, grpFac, verbose,
    dispProfile, maxPhiIter, qEff). ``GQmat`` dense column-major; ``fac`` 1-based codes."""
    g = np.asfortranarray(GQmat, dtype=np.float64)
    f = np.ascontiguousarray(fac, dtype="<i4").ravel()
    out = C.c_double()
    resp._run(_lib.lme4_glmerAGQ(pp.h, resp.h, float(tol), int(maxit),
                              _dm(g, "GQmat"), _iv(f, "fac"), float(verbose),
                              int(bool(dispProfile)), int(maxPhiIter), float(qEff),
                              C.byref(out)))
    return out.value


class nlsRespPtr:
    """R: nlsResp$ptr() (AllClass.R) over the v11 C API (Track N1, DESIGN D39).
    ``resp`` holds R's fields (y, weights, offset, mu, sqrtXwt, sqrtrwt, wtres, gam),
    mapped and mutated by the core. ``model(lp)`` replaces R's evaluation of
    ``nlmod`` in ``nlenv``: given the linear predictor (n * npar values, block p =
    parameter p) it returns ``(value, gradient)``, shapes (n,) and (n, npar). An
    exception raised by ``model`` is re-raised by the core call that ran it."""

    def __init__(self, resp, model, npar: int):
        self.resp, self.model, self.error = resp, model, None

        def cb(env, lp, n, npar_, mu, grad):           # never unwinds into C
            try:
                lpa = np.ctypeslib.as_array(lp, shape=(n * npar_,)).copy()
                val, gr = model(lpa)
                val = np.asarray(val, dtype=np.float64)
                gr = np.asarray(gr, dtype=np.float64)
                if val.shape != (n,):
                    raise ValueError("dimension mismatch")      # R's invalid_argument
                if gr.shape != (n, npar_):
                    raise ValueError(f"model gradient has shape {gr.shape}, "
                                     f"need ({n}, {npar_})")
                np.ctypeslib.as_array(mu, shape=(n,))[:] = val
                np.ctypeslib.as_array(grad, shape=(n * npar_,))[:] = gr.ravel(order="F")
                return 0
            except BaseException as e:   # noqa: BLE001 -- carried to the caller
                self.error = e
                return 1
        self._cb = _NLMOD(cb)                           # kept alive with the handle
        h = C.c_void_p()
        self._run(_lib.lme4_nls_Create(
            _dv(resp.y, "y"), _dv(resp.weights, "weights"), _dv(resp.offset, "offset"),
            _dv(resp.mu, "mu"), _dv(resp.sqrtXwt, "sqrtXwt"), _dv(resp.sqrtrwt, "sqrtrwt"),
            _dv(resp.wtres, "wtres"), _dv(resp.gam, "gam"), self._cb, None, int(npar),
            C.byref(h)))
        self.h = h.value
        weakref.finalize(self, _lib.lme4_nlsResp_free, self.h)
        self.updateMu(resp.gam)                         # R: .Call(nls_updateMu, Ptr, gam)

    def _run(self, status: int) -> None:
        err, self.error = self.error, None
        try:
            _check(status)
        except (ValueError, RuntimeError):
            if err is not None:
                raise err from None
            raise

    def _scalar(self, fn, *args) -> float:
        out = C.c_double()
        self._run(fn(self.h, *args, C.byref(out)))
        return out.value

    def updateMu(self, gamma) -> float:
        a, p, n = _in(gamma, "gamma")
        return self._scalar(_lib.lme4_nls_updateMu, p, n)

    def wrss(self) -> float: return self._scalar(_lib.lme4_nls_wrss)

    def Laplace(self, ldL2, ldRX2, sqrL) -> float:
        return self._scalar(_lib.lme4_nls_Laplace, float(ldL2), float(ldRX2), float(sqrL))


def nlmerLaplace(pp, resp: nlsRespPtr, theta, u0, beta0, verbose, uOnly, tol, maxit) -> float:
    """R: .Call(nlmerLaplace, pp$ptr(), resp$ptr(), theta, u0, beta0, verbose, uOnly,
    tolPwrss, maxit) (external.cpp; the core copies theta/u0/beta0)."""
    t, tp, tn = _in(theta, "theta")     # t, u, b keep the inputs alive during the call
    u, up, un = _in(u0, "u0")
    b, bp, bn = _in(beta0, "beta0")
    out = C.c_double()
    resp._run(_lib.lme4_nlmerLaplace(pp.h, resp.h, tp, tn, up, un, bp, bn, int(verbose),
                                     int(bool(uOnly)), float(tol), int(maxit), C.byref(out)))
    return out.value
