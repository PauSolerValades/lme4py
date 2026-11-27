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


def _theta_names(m: LmerMod) -> list[str]:
    """getThetaNames / getParNames.us (old = TRUE): "g.c" on the diagonal,
    "g.ci.cj" below it, column-major."""
    _one_term(m, "names of theta")
    out = []
    for g, cn in m.cnms:
        nc = len(cn)
        names = [f"{g}.{cn[i]}.{cn[j]}" for j in range(nc) for i in range(j, nc)]
        for k, d in enumerate(_diag_pos(nc)):
            names[d] = f"{g}.{cn[k]}"
        out += names
    return out


_GETME_NOT = ("L", "Ztlist", "mmList", "ST", "Tlist", "devfun", "devarg", "glmer.nb.theta", "ALL")


def getME(m: LmerMod, name: str):
    """R ``getME(m, name)`` for the common names. Matrices: ``ndarray`` (dense,
    D1) or ``CSC`` (R dgCMatrix, D9 B3); R named vectors: ``dict`` (DESIGN H3).
    ``Zt``, ``Lambdat``, ``RZX``, ... are R's live ``m@pp`` fields, copied."""
    from .modular import _csc_copy, _csc_matmul
    pp, dims = m.pp.pp, m.devcomp.dims
    nc = [len(cn) for _, cn in m.cnms]
    nl = [len(m.flist[g].levels) for g, _ in m.cnms]
    if name in _GETME_NOT:
        raise NotImplementedError(f"getME(m, {name!r}) not implemented")
    simple = {
        "X": lambda: pp.X.copy(), "Zt": lambda: _csc_copy(pp.Zt), "Z": lambda: _csc_t(pp.Zt),
        "y": lambda: m.resp.resp.y.copy(), "mu": lambda: m.resp.resp.mu.copy(),
        "u": lambda: m.pp.u(1.0), "b": lambda: m.pp.b(1.0),
        "Lambdat": lambda: _csc_copy(pp.Lambdat), "Lambda": lambda: _csc_t(pp.Lambdat),
        "A": lambda: _csc_matmul(pp.Lambdat, pp.Zt), "Lind": lambda: pp.Lind.copy(),
        "RX": lambda: m.pp.RX(), "RZX": lambda: pp.RZX.copy(), "sigma": lambda: m.sigma,
        "Gp": lambda: np.r_[0, np.cumsum(np.multiply(nl, nc))].astype(np.int32),
        "flist": lambda: dict(m.flist), "fixef": lambda: dict(m.fixef),
        "beta": lambda: m.pp.beta(1.0), "REML": lambda: dims["REML"],
        "is_REML": lambda: isREML(m), "n_rtrms": lambda: len(m.cnms),
        "n_rfacs": lambda: len(m.flist), "N": lambda: dims["N"], "n": lambda: dims["n"],
        "p": lambda: dims["p"], "q": lambda: dims["q"], "npar": lambda: dims["npar"],
        "k": lambda: len(m.cnms), "m": lambda: dims["nth"], "cnms": lambda: list(m.cnms),
        "devcomp": lambda: m.devcomp, "offset": lambda: m.resp.resp.offset.copy(),
    }
    if name in simple:
        return simple[name]()
    if name in ("theta", "lower", "par"):
        v = {"theta": m.theta, "lower": m.lf.reTrms.lower, "par": m.optinfo.val}[name]
        return dict(zip(_theta_names(m), np.asarray(v).tolist()))
    if name in ("p_i", "l_i", "q_i", "m_i", "Tp"):
        _one_term(m, f"getME(m, {name!r})")
        tn = m.lf.reTrms.term_names
        return {"p_i": lambda: dict(zip(tn, nc)), "l_i": lambda: ngrps(m),
                "q_i": lambda: {t: a * b for t, a, b in zip(tn, nc, nl)},
                "m_i": lambda: {t: a * (a + 1) // 2 for t, a in zip(tn, nc)},
                "Tp": lambda: dict(zip(["beg__"] + [g for g, _ in m.cnms],
                                       np.r_[0, np.cumsum([a * (a + 1) // 2 for a in nc])].tolist()))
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
    f = m.call["formula"]
    if not (fixed_only or random_only):
        return _deparse(f)
    lhs, terms = _rhs_terms(f)
    keep = [t for t in terms if _is_bar(t) == random_only] or ["1"]
    return _deparse(f"{lhs} ~ {' + '.join(keep)}")


def model_matrix(m: LmerMod) -> np.ndarray:
    """R ``model.matrix(m)`` (type "fixed") = ``m@pp$X``; column names are
    ``list(m.fixef)`` (R's colnames)."""
    return m.pp.pp.X.copy()


def model_frame(m: LmerMod, fixed_only: bool = False) -> dict[str, np.ndarray]:
    """R ``model.frame(m)``: the formula's columns (response first) as given;
    ``fixed_only``: response + fixed-effects variables only."""
    if not fixed_only:
        return dict(m.frame)
    f = parse_formula(m.call["formula"])
    return {k: m.frame[k] for k in dict.fromkeys([f.response] + f.fixed)}


def weights(m: LmerMod, type: str = "prior") -> np.ndarray:
    """R ``weights(m, type)``: "prior" = resp$weights, "working" = pp$Xwts^2."""
    if type == "prior":
        return m.resp.resp.weights.copy()
    if type == "working":
        x = m.pp.pp.Xwts
        return x * x
    raise ValueError(f"'arg' should be one of \"prior\", \"working\"; got {type!r}")


@dataclass
class Family:
    """R ``family`` object (the parts lmer users read)."""
    family: str
    link: str


def family(m: LmerMod) -> Family:
    """R ``family(m)`` for an lmer fit: gaussian(link = "identity")."""
    return Family("gaussian", "identity")


def na_action(m: LmerMod):
    """R ``na.action(m)``: None (no missing values handling yet, WP-DATA)."""
    return None
