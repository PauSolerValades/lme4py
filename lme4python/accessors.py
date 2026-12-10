"""Accessors of a fitted ``LmerMod``, ported from R (lme4 2.0-6):
``ranef`` (incl. ``condVar``, Track N), ``VarCorr`` (+ ``as.data.frame``), ``fitted``,
``residuals`` (all lmer types, Track N); any number of random-effects terms (Track J).

Sources (lme4 2.0-6 tarball):
  R/lmer.R      ranef.merMod (1245-1316), fitted.merMod (935-947),
  R/utilities.R condVar (702-718), arrange.condVar (926-949), bdiag_to_*;
  R/AllClass.R  rePos (808-839); src/predModule.cpp merPredD::condVar (C API v5),
                residuals.merMod / residuals.lmResp (1618-1649)
  R/VarCorr.R   mkVarCorr (1-62), VarCorr.merMod (64-86),
                as.data.frame.VarCorr.merMod (88-133)
  R base        make.names / make.unique (behaviour checked in R 4.5.3)
  R/covariance.R  getLambda (Covariance classes: modular.Covariance)
Shapes (DESIGN, D1/D3) and findings: docs/tracks/TRACK_E_NOTES.md (E1-E6),
  TRACK_J_NOTES.md.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .driver import LmerMod
from .rformula import napredict


@dataclass
class RanefFrame:
    """One R ``data.frame`` of ``ranef()``: ``columns`` = term name -> values
    (one per level), ``row_names`` = levels as R prints them (notes E1).
    ``pandas.DataFrame(f.columns, index=f.row_names)`` rebuilds R's frame."""
    columns: dict[str, np.ndarray]
    row_names: list[str]
    # attr(, "postVar") (condVar = TRUE; DESIGN N1): nc x nc x nlevels array, or, for a
    # factor with several terms, term name -> array (R's named list); None = no attribute.
    postVar: np.ndarray | dict[str, np.ndarray] | None = None


class RanefVector(dict):
    """``ranef(drop = TRUE)`` element for a one-column frame: R's named vector
    as ``dict[level -> value]``, plus R's ``attr(, "postVar")`` (length-nlevels
    array, R's ``drop()`` of the 1 x 1 x n array) or None (DESIGN N1)."""
    postVar: np.ndarray | None = None


@dataclass
class VcMat:
    """One element of R ``VarCorr()`` (class ``vcmat_us``): the covariance
    matrix, its ``stddev`` and ``correlation`` attributes; ``names`` = dimnames."""
    cov: np.ndarray
    stddev: dict[str, float]
    correlation: np.ndarray
    names: list[str]
    type: str = "us"     # class vcmat_<type>: us, diag, cs, homcs, ar1, hetar1


@dataclass
class VarCorrMerMod:
    """R ``VarCorr.merMod``: named list of ``VcMat`` + attributes ``sc``, ``useSc``."""
    groups: dict[str, VcMat]
    sc: float
    useSc: bool

    def as_data_frame(self, order: str = "cov.last") -> dict[str, list | np.ndarray]:
        """R ``as.data.frame(VarCorr(m), order=)`` (VarCorr.R): columns ``grp``,
        ``var1``, ``var2`` (lists of str, R ``NA`` -> None), ``vcov``, ``sdcor``
        (ndarrays); R's row names are 1..n. ``pandas.DataFrame(d)`` rebuilds it.
        One row per variance, then (cov.last) the covariances column by column, or
        (lower.tri) the lower triangle column-major; a ``Residual`` row if useSc."""
        if order not in ("cov.last", "lower.tri"):
            raise ValueError("'order' should be one of \"cov.last\", \"lower.tri\"")
        grp, v1, v2, vcov, sdcor = [], [], [], [], []
        for g, S in self.groups.items():
            nc, cn = len(S.names), S.names
            lower = [(i, j) for j in range(nc) for i in range(j + 1, nc)]   # ij0, column-major
            if order == "cov.last":
                cells = [(j, j) for j in range(nc)] + lower
            else:
                cells = [(i, j) for j in range(nc) for i in range(j, nc)]   # ij1
            for i, j in cells:
                grp.append(g)
                v1.append(cn[j])
                v2.append(None if i == j else cn[i])
                vcov.append(S.cov[i, j])
                sdcor.append(S.stddev[cn[i]] if i == j else S.correlation[i, j])
        if self.useSc:
            grp.append("Residual"); v1.append(None); v2.append(None)
            vcov.append(self.sc * self.sc); sdcor.append(self.sc)
        return {"grp": grp, "var1": v1, "var2": v2, "vcov": np.array(vcov),
                "sdcor": np.array(sdcor)}


def _fma(a: float, b: float, c: float) -> float:
    """Correctly rounded a*b + c (math.fma from Python 3.13). Finite inputs only."""
    return float(Fraction(a) * Fraction(b) + Fraction(c))


_fma = getattr(math, "fma", _fma)


def _tcrossprod(L: np.ndarray) -> np.ndarray:
    """R ``tcrossprod(L)`` as R 4.5.3's OpenBLAS ``dsyrk`` computes it (notes E5):
    upper triangle, C[i, j] = fma-chain over l of L[i, l] * L[j, l], then mirrored.
    shortcut: chain order verified vs R for nc <= 2 only; check R before nc >= 3."""
    nc = L.shape[0]
    C = np.empty((nc, nc))
    for j in range(nc):
        for i in range(j + 1):
            acc = L[i, 0] * L[j, 0]
            for l in range(1, nc):
                acc = _fma(L[j, l], L[i, l], acc)
            C[i, j] = C[j, i] = acc
    return C


def _as_character(levels) -> list[str]:
    # shortcut: str() equals R's as.character for strings and integers; floats differ
    # ("1.0" vs "1"), upgrade when a float grouping factor is supported.
    return [str(v) for v in levels]


_RESERVED = {"if", "else", "repeat", "while", "function", "for", "next", "break", "TRUE",
             "FALSE", "NULL", "Inf", "NaN", "NA", "NA_integer_", "NA_real_", "NA_character_",
             "NA_complex_", "in"}


def make_unique(names: list[str], sep: str = ".") -> list[str]:
    """R ``make.unique``: later duplicates get ``.1``, ``.2``, ... skipping any
    name already present (R: ``c("a","a","a.1")`` -> ``a a.2 a.1``)."""
    taken, cnt, seen, out = set(names), {}, set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
            continue
        k = cnt.get(n, 1)
        while f"{n}{sep}{k}" in taken:
            k += 1
        out.append(f"{n}{sep}{k}")
        taken.add(out[-1])
        cnt[n] = k + 1
    return out


def make_names(names: list[str], unique: bool = False) -> list[str]:
    """R ``make.names``. shortcut: letters are Python's ``isalnum`` (R: the
    locale's; same for ASCII and UTF-8 letters), check R for exotic scripts."""
    out = []
    for n in names:
        v = "".join(c if (c.isalnum() or c in "._") else "." for c in n)
        if not v or not (v[0].isalpha() or v[0] == ".") or re.match(r"\.[0-9]", v):
            v = "X" + v
        if v in _RESERVED:
            v += "."
        out.append(v)
    return make_unique(out) if unique else out


def _terms(m: LmerMod):
    """(group, column names, slice of b, Covariance) per random-effects term,
    in R's term order (m@cnms; b split by m@Gp; attr(m, "reCovs"))."""
    ib = 0
    for (g, cn), rc in zip(m.cnms, m.reCovs):
        nc, nl = len(cn), len(m.flist[g].levels)
        yield g, cn, slice(ib, ib + nc * nl), rc
        ib += nc * nl


def _list_name(cn: list[str]) -> str:
    """R ``as.character(list(cn))[1]``: the name itself, or ``c("a", "b")``.
    shortcut: only ``"`` and ``\\`` escaped and no line breaks (R deparses);
    check R for names with control characters or very long term lists."""
    if len(cn) == 1:
        return cn[0]
    return "c(" + ", ".join('"' + c.replace("\\", "\\\\").replace('"', '\\"') + '"' for c in cn) + ")"


def _postVar(m: LmerMod) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
    """The ``condVar`` branch of R's ranef.merMod: factor -> conditional variances.
    rp = rePos$new(m) (AllClass.R) from m@cnms/m@flist. One term per factor:
    ``.Call(merPredDcondVar, pp$ptr(), rp)`` times sigma^2 (the C++ port, v5).
    Otherwise R's ``arrange.condVar(m, condVar(m))``: sigma^2 * crossprod(Lamt,
    solve(L, Lamt, "A")) (Matrix: cholmod_spsolve, cholmod_ssmult) cut into the
    diagonal blocks of each term (``_condVar_blocks``)."""
    gnames = list(m.flist)
    asgn = [gnames.index(g) + 1 for g, _ in m.cnms]          # attr(flist, "assign")
    ncols = [len(cn) for _, cn in m.cnms]
    nlevs = [len(f.levels) for f in m.flist.values()]
    offsets = np.cumsum([0] + [ncols[t] * nlevs[asgn[t] - 1] for t in range(len(asgn))])
    terms = [[t + 1 for t, a in enumerate(asgn) if a == i + 1] for i in range(len(gnames))]
    nctot = [sum(ncols[t - 1] for t in tt) for tt in terms]
    sigsqr = m.sigma * m.sigma                               # sigma(object)^2: R's x^2 is x*x
    if not any(len(tt) > 1 for tt in terms):
        vv = m.pp.condVar(terms, nlevs, nctot, offsets)
        return {g: v * sigsqr for g, v in zip(gnames, vv)}   # lapply(vv, "*", sigsqr)
    cv3 = [sigsqr * v for v in _condVar_blocks(m, ncols, offsets)]
    out = {}
    for g, tt in zip(gnames, terms):
        if len(tt) == 1:
            out[g] = cv3[tt[0] - 1]
            continue
        nm = [_list_name(m.cnms[t - 1][1]) for t in tt]
        if len(set(nm)) < len(nm):
            # R's named list keeps both; a dict cannot
            raise NotImplementedError(f"ranef(condVar=True): repeated term names for factor {g!r}")
        out[g] = {k: cv3[t - 1] for k, t in zip(nm, tt)}
    return out


def _condVar_blocks(m: LmerMod, ncols: list[int], offsets) -> list[np.ndarray]:
    """Per term, the nc x nc x nlevels diagonal blocks of R's (unscaled)
    ``crossprod(Lamt, solve(L, Lamt, system = "A"))`` (utilities.R condVar; then
    bdiag_to_mlist / bdiag_to_array). cholmod_ssmult(t(Lamt), LL) sums entry (i, j)
    as 0 + Lamt[k1, i] * LL[k1, j] + ... over the stored k of Lamt's column i,
    ascending (zero LL entries R drops add only +-0). R solves all columns of
    Lamt in blocks of 4 (the kernel depends on the block); per term we solve the
    4-aligned column range around it, which uses the same blocks."""
    from .diagnostics import chm_solve
    Lt = m.pp.pp.Lambdat                                  # getME(m, "Lambdat"), CSC
    L = m.pp.L()
    out = []
    for t, nc in enumerate(ncols):
        c0, c1 = int(offsets[t]), int(offsets[t + 1])
        a0, a1 = c0 - c0 % 4, min(Lt.shape[0], c1 + (-c1) % 4)
        B = np.zeros((Lt.shape[0], a1 - a0))
        for c in range(a0, a1):
            B[Lt.i[Lt.p[c]:Lt.p[c + 1]], c - a0] = Lt.x[Lt.p[c]:Lt.p[c + 1]]
        LL = chm_solve(L, B, "A")[:, c0 - a0:c1 - a0]
        nl = (c1 - c0) // nc
        arr = np.empty((nc, nc, nl), order="F")
        for lev in range(nl):
            for a in range(nc):
                ci = c0 + lev * nc + a
                rows, vals = Lt.i[Lt.p[ci]:Lt.p[ci + 1]], Lt.x[Lt.p[ci]:Lt.p[ci + 1]]
                for b in range(nc):
                    acc = 0.0
                    for k, v in zip(rows.tolist(), vals.tolist()):
                        acc = acc + v * float(LL[k, lev * nc + b])
                    arr[a, b, lev] = acc
        out.append(arr)
    return out


def fixef(m: LmerMod) -> dict[str, float]:
    """R ``fixef(m)``: the fixed-effects estimates, by name (``m.fixef``)."""
    return m.fixef


def sigma(m: LmerMod) -> float:
    """R ``sigma(m)``: the residual standard deviation (``m.sigma``; 1 for a GLMM)."""
    return m.sigma


def ranef(m: LmerMod, condVar: bool = True, drop: bool = False,
          whichel: list[str] | None = None) -> dict[str, RanefFrame | RanefVector]:
    """R ``ranef(m, condVar = TRUE, drop, whichel)``: grouping factor -> frame
    (levels x terms); terms on the same factor are columns of one frame, in term
    order (R: cbind of the terms with ``attr(flist, "assign") == i``).
    ``condVar``: conditional variances in ``frame.postVar`` (R's default TRUE).
    ``whichel``: factor names to keep (R order kept). ``drop=True``: a one-column
    frame becomes R's named vector, here a ``RanefVector`` (dict level -> value
    with ``.postVar``)."""
    from .lmlist import LmList4                     # Track Z2: ranef.lmList (nlme)
    if isinstance(m, LmList4):
        from .lmlist import ranef as ranef_lmList
        return ranef_lmList(m)
    if whichel is not None and (isinstance(whichel, str) or not all(isinstance(w, str) for w in whichel)):
        # R: stopifnot(is(whichel, "character")); a bare string is a length-1 vector there
        if not isinstance(whichel, str):
            raise TypeError("whichel must be a list of factor names (str)")
        whichel = [whichel]
    out = {g: RanefFrame({}, _as_character(f.levels)) for g, f in m.flist.items()}
    # R: object@pp$b(1); m.b of an nlmer fit is b(0) (= getME "b"), its delu is not 0
    b = m.pp.b(1.0) if m.devcomp.dims.get("NLMM") else m.b
    for g, cn, sb, _ in _terms(m):
        mat = b[sb].reshape(-1, len(cn))            # matrix(.., ncol = nc, byrow = TRUE)
        cols = out[g].columns
        for k, c in enumerate(cn):
            if c in cols:
                # R's data.frame(check.names = FALSE) keeps both; a dict cannot
                raise NotImplementedError(f"ranef: column {c!r} repeated for factor {g!r}")
            cols[c] = mat[:, k].copy()
    if whichel is not None:
        out = {g: f for g, f in out.items() if g in whichel}
    if condVar:
        vv = _postVar(m)
        for g, f in out.items():
            f.postVar = vv[g]
    if drop:
        for g, f in out.items():
            if len(f.columns) == 1:
                v = RanefVector(zip(f.row_names, next(iter(f.columns.values())).tolist()))
                if f.postVar is not None:
                    v.postVar = f.postVar.reshape(-1)   # drop(): 1 x 1 x n -> length n
                out[g] = v
    return out


def VarCorr(m: LmerMod) -> VarCorrMerMod:
    """R ``VarCorr(m)`` (mkVarCorr). For a GLMM ``relReCovs = useSc = FALSE``,
    so the group matrices are *unscaled* and there is no Residual row; ``sc``
    (the attribute) is still ``sigma(m)``. Names: one per term, the term's
    factor; if any repeat, R's ``make.names(nms, unique = TRUE)``."""
    sc = m.sigma
    rel = not getattr(m, "GLMM", False)              # relReCovs = !isGLMM
    terms = list(_terms(m))
    nms = [g for g, *_ in terms]
    if len(set(nms)) < len(nms):
        nms = make_names(nms, unique=True)
    groups = {}
    for nm, (g, cn, _, rc) in zip(nms, terms):
        Li = rc.getLambda()                           # getLambda(reCovs[[i]])
        Si = (sc * sc) * _tcrossprod(Li) if rel else _tcrossprod(Li)
        sd = np.sqrt(np.diag(Si))
        with np.errstate(invalid="ignore", divide="ignore"):   # sd 0: NaN, silently as R
            cor = Si / sd[:, None] / sd[None, :]      # Si/Si.sd/rep(Si.sd, each = nc)
        np.fill_diagonal(cor, 1.0)
        groups[nm] = VcMat(Si, dict(zip(cn, sd.tolist())), cor, list(cn), rc.vcmat_type)
    return VarCorrMerMod(groups, sc, rel)


def fitted(m: LmerMod) -> np.ndarray:
    """R ``fitted(m)`` = ``napredict(na.action, resp$mu)``: with na.exclude, NA (nan)
    at the omitted rows (Track K). R's names are the model frame's row names,
    ``m.row_names`` (with na.exclude: ``"1".."N"`` of the rows after subset; DESIGN K2)."""
    return napredict(m.na_action, m.mu.copy())


def _match_arg(arg: str, choices: tuple[str, ...]) -> str:
    """R ``match.arg(arg)``: an exact or unique partial match of ``choices``."""
    hits = [c for c in choices if c == arg] or [c for c in choices if c.startswith(arg)]
    if not isinstance(arg, str) or len(hits) != 1:
        raise ValueError("'arg' should be one of " + ", ".join(f'\u201c{c}\u201d' for c in choices))
    return hits[0]


def residuals(m: LmerMod, type: str | None = None, scaled: bool = False) -> np.ndarray:
    """R ``residuals(m, type, scaled)`` (residuals.merMod -> residuals.lmResp /
    residuals.glmResp). lmer's default is "response", glmer's "deviance";
    glmer's deviance is ``sign(y-mu) * sqrt(pmax(0, devResid))`` and working is
    ``resp$wrkResids()``. Names as ``fitted``; na.exclude pads NA (naresid)."""
    glmm = getattr(m, "GLMM", False)
    if type is None:
        type = "deviance" if glmm else "response"
    choices = (("deviance", "pearson", "working", "response", "partial") if glmm
               else ("working", "response", "deviance", "pearson", "partial"))
    type = _match_arg(type, choices)
    if type == "partial":
        raise NotImplementedError("partial residuals are not implemented yet")   # R's stop()
    if glmm:
        if type == "response":
            r = m.y - m.mu
        elif type == "working":
            r = m.resp.wrkResids()
        elif type == "pearson":
            r = m.resp.resp.wtres.copy()
        else:                                              # deviance
            d = np.sqrt(np.maximum(0.0, m.resp.devResid()))
            r = np.where(m.y > m.mu, d, -d)
    else:
        r = m.y - m.mu if type in ("working", "response") else m.resp.resp.wtres.copy()
    if scaled:
        r = r / m.sigma
    return napredict(m.na_action, r)                    # naresid: na.exclude pads NA
