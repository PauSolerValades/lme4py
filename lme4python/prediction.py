"""predict / simulate for lmer fits, ported from lme4 2.0-6 R/predict.R (Track L, WP-PRED).

Bit for bit as R computes them here: ``X %*% beta`` goes to BLAS ``dgemv`` (R's
``matprod`` for a matrix times a vector without NaN), ``b %*% Zt`` and
``t(Lambdat %*% Zt) %*% u`` go to CHOLMOD ``sdmult`` / ``ssmult`` through Matrix
1.7-5 (``R_sparse_matmult``): plain sequential sums from 0, in CSC order.
Random numbers: :mod:`lme4python.rrng` (R's Mersenne-Twister + Inversion).

DESIGN choices (docs/tracks/TRACK_L_NOTES.md): L1 ``re_form`` (None = R NULL,
``math.nan`` or ``"~0"`` = R NA / ~0, a formula string), L2 plain ndarray results,
L4 :class:`SimFrame`, L5 a ``str`` column is a factor (R ``character`` differs).
"""
from __future__ import annotations

import ctypes as C
import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from . import rrng
from .accessors import fitted, ranef
from .modular import (CSC, Factor, _all_vars, _csc_matmul, _is_factor, _label,
                      makeFac, mkReTrms, parse_formula)
from .rformula import (Call, Num, RFactor, RMatrix, Sym, _all_names, _call_heads, _drop_unused, _Eval,
                       data_column, model_matrix, nobars_, no_specials_, parse, r_factor,
                       terms_formula)
from .rformula import _nrow as _col_nrow

# ---- R's X %*% beta: BLAS dgemv (R 4.5.3 src/main/array.c matprod, ncy == 1) ----------

_PD = C.POINTER(C.c_double)


def _dgemv(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """``drop(X %*% beta)`` as R computes it: ``dgemv("N", ...)`` of the BLAS R
    links (OpenBLAS; the core library's dependency, as linpack.py)."""
    from .linpack import _b
    X = np.asfortranarray(X, dtype=np.float64)
    beta = np.ascontiguousarray(beta, dtype=np.float64)
    nr, nc = X.shape
    y = np.zeros(nr)
    if np.isnan(X).any() or np.isinf(X).any() or np.isnan(beta).any() or np.isinf(beta).any():
        # R's simple_matprod (array.c): per row, a plain double sum from 0 (a long
        # double sum differs from R: control in tests/test_followups.py)
        with np.errstate(invalid="ignore"):
            for r in range(nr):
                acc = 0.0
                for j in range(nc):
                    acc += float(X[r, j]) * float(beta[j])
                y[r] = acc
        return y
    if nr == 0 or nc == 0:
        return y
    lib = _b()
    lib.dgemv_.restype = None
    i = lambda v: C.byref(C.c_int(v))                      # noqa: E731
    d = lambda v: C.byref(C.c_double(v))                   # noqa: E731
    lib.dgemv_(C.c_char_p(b"N"), i(nr), i(nc), d(1.0), X.ctypes.data_as(_PD), i(nr),
               beta.ctypes.data_as(_PD), i(1), d(0.0), y.ctypes.data_as(_PD), i(1),
               C.c_size_t(1))                              # FCONE
    return y


def _b_Zt(b: np.ndarray, Zt: CSC) -> np.ndarray:
    """``drop(as(b %*% Zt, "matrix"))``: Matrix -> cholmod_sdmult(Zt, transpose=1):
    per column, ``yj = 0; yj += Zt[i, j] * b[i]`` in row order; ``y[j] = 0 + 1 * yj``."""
    out = np.empty(Zt.shape[1])
    for j in range(Zt.shape[1]):
        acc = 0.0
        for p in range(Zt.p[j], Zt.p[j + 1]):
            acc += float(Zt.x[p]) * float(b[Zt.i[p]])
        out[j] = 0.0 + 1.0 * acc
    return out


# ---- re.form ------------------------------------------------------------------------------

def isRE(re_form) -> bool:
    """lme4 ``isRE``: False for NA (``math.nan``) and ``~0``; True for None (NULL)
    and any other formula."""
    if re_form is None:
        return True
    if isinstance(re_form, float) and math.isnan(re_form):
        return False
    if not isinstance(re_form, str):
        raise TypeError("re_form must be None, math.nan (R's NA) or a formula string")
    f = parse(re_form)
    if not (isinstance(f, Call) and f.fn == "~"):
        raise ValueError(f"re_form must be a formula, got {re_form!r}")
    rhs = f.args[-1][1]
    return not (len(f.args) == 1 and isinstance(rhs, Num) and rhs.value == 0 and not rhs.integer)


def _re_bars(re_form: str) -> list:
    """findbars_x(re.form) (lme4 specials, ``||`` split): the expanded bars."""
    lhs, tilde, rhs = re_form.partition("~")
    if not tilde:
        raise ValueError(f"re_form must be a formula, got {re_form!r}")
    return parse_formula("y ~ " + rhs).bars


def _bar_key(b) -> tuple:
    return (b.special, b.hom, b.intercept, tuple(b.vars), tuple(b.group))


# ---- fixed part for newdata (predict.merMod: model.frame(..., xlev) + model.matrix) --------

_NO_PREDVARS = {"poly", "scale"}


def _fixed_terms(m):
    form = no_specials_(parse(m.call["formula"]))
    if "." in _all_names(form):
        raise NotImplementedError("predict(newdata=) for a formula with '.' not implemented")
    rhs = nobars_(form.arg(1))
    return form, terms_formula(Call("~", ((None, Num(1.0) if rhs is None else rhs),)))


def _orig_levels(v) -> list[str] | None:
    """Levels of a fit model-frame variable if it is a factor (get.orig.levs);
    a str column is a factor here (DESIGN L5)."""
    if isinstance(v, RFactor):
        return list(_drop_unused(v).levels)
    if isinstance(v, np.ndarray) and v.dtype.kind in "UO":
        return list(r_factor(v).levels)
    return None


def _relevel(x, xl: list[str], nm: str, is_name: bool) -> tuple[RFactor, list[str]]:
    """model.frame.default's xlev step: ``factor(xi, levels = xl)``. New levels:
    get.orig.levs appended them for a plain column (R then fails at X %*% beta),
    otherwise model.frame stops."""
    if isinstance(x, np.ndarray) and x.dtype.kind in "UO":
        x = r_factor(x)
    if not isinstance(x, RFactor):
        raise NotImplementedError(f"variable '{nm}' is not a factor in newdata (R warns) "
                                  "not implemented")
    labels = list(_drop_unused(x).levels)
    new = [lv for lv in labels if lv not in xl]
    if new and not is_name:
        raise ValueError(f"factor {nm} has new levels {', '.join(new)}")
    xl = xl + new
    pos = {lv: k for k, lv in enumerate(xl)}
    codes = np.array([pos[x.levels[c]] if c >= 0 else -1 for c in x.codes], dtype=np.int64)
    if is_name and (codes < 0).any():
        # get.orig.levs appends unique(as.character(newdata[[n]])), NA included, and
        # model.frame's factor(, exclude = NULL) makes NA a level (X gets a column)
        codes[codes < 0] = len(xl)
        xl, new = xl + ["NA"], new + [None]
    return RFactor(xl, codes, x.ordered), new


def _fixed_X(m, newdata: Mapping[str, Any] | None):
    """X (and the offset) of the fixed part for ``newdata``; ``None`` rebuilds the
    fit's X from its model frame (used to check the port applies to this fit)."""
    form, t = _fixed_terms(m)
    ev = _Eval(newdata) if newdata is not None else None
    vals = []
    for var, nm in zip(t.variables, t.varnames):
        if _call_heads(var) & _NO_PREDVARS:
            raise NotImplementedError(f"predict(newdata=) with `{nm}`: R re-evaluates it with "
                                      "the fit's coefficients (predvars), not implemented")
        orig = m.frame[nm]
        xl = _orig_levels(orig)
        x = orig if ev is None else ev(var)
        if xl is not None:
            x, _ = _relevel(x, xl, nm, isinstance(var, Sym))
        vals.append(x)
    if vals:
        with np.errstate(invalid="ignore"):  # NA (nan) rows of newdata: NA in X, as R
            X, names = model_matrix(t, vals)
    else:                                    # y ~ 1: model_matrix needs a variable for n
        if not t.intercept:
            raise NotImplementedError("a fixed part without columns (p = 0) not implemented")
        X = np.ones((len(m.y) if newdata is None else _nrow(newdata), 1), order="F")
        names = ["(Intercept)"]
    offset = 0.0
    if ev is not None:                       # terms(object, data = newdata): fixed terms
        rhs = nobars_(form.arg(1))
        tt = terms_formula(Call("~", ((None, form.arg(0)), (None, Num(1.0) if rhs is None else rhs))))
        for i in tt.offset:
            offset = offset + np.asarray(ev(tt.variables[i]), np.float64)
    return X, names, offset


def _newdata_X(m, newdata: Mapping[str, Any]):
    X0, names0, _ = _fixed_X(m, None)
    if names0 != list(m.fixef) or not np.array_equal(X0, m.pp.pp.X):
        # e.g. lmer(contrasts=): the fit's factor coding is not recoverable from
        # m.frame (explicitly levelled factors are: m.frame keeps them, Track Q)
        raise NotImplementedError("predict(newdata=) for this fit (contrasts=, ordered or "
                                  "explicitly levelled factors) not implemented")
    X, _, offset = _fixed_X(m, newdata)
    if X.shape[1] != len(m.fixef):
        raise ValueError("non-conformable arguments")       # R: X %*% fixef(object)
    return X, offset


# ---- mkNewReTrms ----------------------------------------------------------------------------

def _labels(a) -> list[str | None]:
    """as.character() of a data column (rformula.data_column value); NA -> None."""
    if isinstance(a, RFactor):
        return [a.levels[c] if c >= 0 else None for c in a.codes]
    return [None if v is None or (isinstance(v, float) and v != v) else _label(v)
            for v in a.tolist()]


def _r_term_levels(m, data, group: list[str]) -> list[str]:
    """Levels of a new grouping factor in R's order: each variable's levels as
    model.frame(xlev = get.orig.levs(...)) gives them (the fit's levels, then new
    ones in order of appearance), unused dropped; interactions by reformulas %i%
    (fix.order: ordered by the first factor's level, then the second's)."""
    pos = []
    for g in group:
        orig = list(makeFac(m.frame[g]).levels)
        lab = _labels(data_column(data, g))
        xl = orig + [lv for lv in dict.fromkeys(lab) if lv is not None and lv not in set(orig)]
        present = set(lab)
        lv = [v for v in xl if v in present]
        idx = {v: k for k, v in enumerate(lv)}
        pos.append(([idx.get(v, -1) for v in lab], lv))
    # NA in any variable: no level (R's flist NA)
    combos = sorted({c for c in zip(*[p for p, _ in pos]) if min(c) >= 0})
    return [":".join(pos[k][1][c[k]] for k in range(len(group))) for c in combos]


def _new_levels_msg(new: list[str]) -> str:
    s = ", ".join(new)
    if len(s) > 60:                          # levelfun: max.err.len
        s = s[:60]
        cut = s.rfind(",")
        if cut >= 0:
            s = s[:cut] + ", ..."
    return "new levels detected in newdata: " + s


def _drop_na_entries(rt, na_rows: dict[str, np.ndarray]) -> CSC:
    """Zt without the entries of term t in the columns (rows of newdata) where t's
    grouping factor is NA (they lie in t's own row block)."""
    blocks, off = [], 0
    for (g, cn), nl in zip(rt.cnms, rt.nl):
        blocks.append((g, off, off + nl * len(cn)))
        off += nl * len(cn)
    Zt = rt.Zt
    keep, colp = np.ones(len(Zt.x), dtype=bool), [0]
    for j in range(Zt.shape[1]):
        for p in range(Zt.p[j], Zt.p[j + 1]):
            keep[p] = not any(g in na_rows and na_rows[g][j] and lo <= Zt.i[p] < hi
                              for g, lo, hi in blocks)
        colp.append(int(keep[:Zt.p[j + 1]].sum()))
    return CSC(Zt.x[keep], Zt.i[keep], np.array(colp, dtype=np.int32), Zt.shape)


@dataclass
class NewReTrms:
    """mkNewReTrms result: Zt (rows in R's level order), b, Lambdat, flist."""
    Zt: CSC
    b: np.ndarray
    Lambdat: CSC
    flist: dict[str, Factor]


def mkNewReTrms(m, data: Mapping[str, Any], bars: list, allow_new_levels: bool = False) -> NewReTrms:
    """lme4 ``mkNewReTrms(object, newdata, re.form, na.action = na.pass,
    allow.new.levels)``. NA in a grouping variable: R's NA error unless
    allow_new_levels, else that row gets no random effect of the term (an empty
    Zt column, as Matrix's fac2sparse); NA in a covariate gives NA."""
    names = list(dict.fromkeys(v for b in bars for t in b.vars + b.group for v in _all_vars(t)))
    cols = {k: data_column(data, k) for k in names}       # Track K's column view (D16 follow-up)
    n = _col_nrow(next(iter(cols.values())))
    # NA in grouping variables: rows to empty per grouping factor; mkReTrms sees a
    # level the variable already has instead, so its levels (nl, term order) stay R's
    na_rows: dict[str, np.ndarray] = {}
    for b in bars:
        isna = [np.array([v is None for v in _labels(cols[g])]) for g in b.group]
        if not any(x.any() for x in isna):
            continue
        g0 = b.group[0]
        if len(b.group) > 1 or any(g0 in _all_vars(t) for bb in bars for t in bb.vars):
            # shortcut: an NA in an interaction / nested grouping factor, or in a
            # grouping variable also used as a covariate; port when needed
            raise NotImplementedError("NA in this grouping factor in newdata not implemented")
        na_rows[b.gname] = isna[0]
        c = cols[g0]
        if isna[0].all():
            raise ValueError(f"Invalid grouping factor specification, {g0}")
        fill = int(np.argmin(isna[0]))
        if isinstance(c, RFactor):
            cols[g0] = RFactor(c.levels, np.where(isna[0], c.codes[fill], c.codes), c.ordered)
        else:
            c = c.copy()
            c[isna[0]] = c[fill]
            cols[g0] = c
    for b in bars:
        for v in b.vars:
            if v in cols and _is_factor(cols[v]) and v in m.frame and \
                    list(makeFac(cols[v]).levels) != list(makeFac(np.asarray(m.frame[v])).levels):
                # R keeps the fit's levels/contrasts (xlev); mkBlist here takes newdata's
                raise NotImplementedError(f"factor '{v}' in a random-effects term with other "
                                          "levels in newdata than in the fit not implemented")
    rt = mkReTrms(bars, cols, n)
    if na_rows:
        if not allow_new_levels:
            raise ValueError("NAs are not allowed in prediction data for grouping variables "
                             "unless allow.new.levels is TRUE")
        rt.Zt = _drop_na_entries(rt, na_rows)
    re = ranef(m, condVar=False)           # R predict.R:310 (condVar = FALSE)
    if not all(g in re for g, _ in rt.cnms):
        raise ValueError("grouping factors specified in re.form that were not present in original model")
    # R's level order per term; Zt rows permuted to it (b in the same order)
    gbar = {b.gname: b.group for b in bars}
    rlev = {g: _r_term_levels(m, data, gbar[g]) for g in rt.flist}
    for g in rt.flist:                                     # levelfun, flist order
        new = [lv for lv in rlev[g] if lv not in set(re[g].row_names)]
        if new and not allow_new_levels:
            raise ValueError(_new_levels_msg(new))
    remap = np.empty(rt.Zt.shape[0], dtype=np.int32)
    bs, off = [], 0
    for (g, cn), nl in zip(rt.cnms, rt.nl):
        nc = len(cn)
        if miss := [c for c in cn if c not in re[g].columns]:
            raise ValueError("random effects specified in re.form that were not present in "
                             "original model " + ", ".join(miss))
        rpos = {lv: k for k, lv in enumerate(rlev[g])}
        ours = list(rt.flist[g].levels)
        assert len(ours) == nl == len(rlev[g])
        for k, lv in enumerate(ours):
            remap[off + k * nc: off + (k + 1) * nc] = off + rpos[lv] * nc + np.arange(nc)
        rows = {lv: r for r, lv in enumerate(re[g].row_names)}
        for lv in rlev[g]:
            bs += [float(re[g].columns[c][rows[lv]]) if lv in rows else 0.0 for c in cn]
        off += nl * nc
    Zt = CSC(rt.Zt.x, remap[rt.Zt.i], rt.Zt.p, rt.Zt.shape)
    flist = {}
    for g, f in rt.flist.items():
        codes = np.array([rlev[g].index(lv) for lv in f.levels])[f.codes]
        flist[g] = Factor(np.array(rlev[g], dtype=object),
                          np.where(na_rows[g], -1, codes) if g in na_rows else codes)
    Lambdat = CSC(np.asarray(m.theta, np.float64)[rt.Lind - 1], rt.Lambdat.i, rt.Lambdat.p,
                  rt.Lambdat.shape)
    return NewReTrms(Zt, np.array(bs), Lambdat, flist)


# ---- predict.merMod -----------------------------------------------------------------------

def _all_bars(m) -> list:
    return parse_formula(m.call["formula"]).bars          # lme4_reOnly(formula(object))


def _predict(m, newdata, bars, random_only: bool, allow_new_levels: bool, keep: dict | None = None,
             ) -> np.ndarray:
    """predict.merMod's computing branch; ``bars`` None = no random effects.
    ``keep``: receives R's locals se.fit reads (``X``, ``newRE``)."""
    nobs = len(m.y) if newdata is None else _nrow(newdata)
    pred = np.zeros(nobs)                                  # rep(0, nobs)
    if not random_only:
        if newdata is None:
            X = m.pp.pp.X
            offset = 0.0 if m.lf.offset is None else m.lf.offset   # model.offset(model.frame)
        else:
            X, offset = _newdata_X(m, newdata)
        pred = _dgemv(X, np.array(list(m.fixef.values())))
        pred = pred + offset
        if keep is not None:
            keep["X"] = X
    if bars is not None:
        rfd = m.frame if newdata is None else newdata    # getData(object) / newdata
        newRE = mkNewReTrms(m, rfd, bars, allow_new_levels)
        pred = pred + _b_Zt(newRE.b, newRE.Zt)
        if keep is not None:
            keep["newRE"] = newRE
    return pred


def _nrow(data: Mapping[str, Any]) -> int:
    lens = {_col_nrow(data_column(data, k)) for k in data}
    if len(lens) != 1:
        raise ValueError("newdata columns must have one common length")
    return lens.pop()


def _predict_nlmer_newdata(m, newdata: Mapping[str, Any], re_form) -> np.ndarray:
    """predict.merMod(<nlmer fit>, newdata) in R 2.1-0 (Track N2). Without random effects
    the fixed part's model matrix of newdata is its intercept column alone, so
    ``X %*% fixef`` is an n x p matrix whose rows are beta; with them, evaluating the
    random-effects terms on newdata fails (the nonlinear parameters are no columns)."""
    if isRE(re_form):
        # shortcut: R's message names the first missing variable of the random terms; taken
        # as the first term's first parameter (true for `p | g` / `(p1 + p2 | g)` terms)
        raise NotImplementedError(f"object '{m.cnms[0][1][0]}' not found")
    beta = np.array(list(m.fixef.values()))
    return np.tile(1.0 * beta, (_nrow(newdata), 1))


def predict(m, newdata: Mapping[str, Any] | None = None, newparams=None, re_form=None,
            random_only: bool = False, terms=None, type: str = "link",
            allow_new_levels: bool = False, se_fit: bool = False) -> np.ndarray:
    """R ``predict(m, newdata, newparams, re.form, random.only, terms, type,
    allow.new.levels, se.fit)`` for an lmer fit. ``re_form``: None (R NULL: all
    random effects), ``math.nan`` or ``"~0"`` (R NA / ~0: none), or a formula
    string such as ``"~(1|Subject)"``. Returns an ndarray (R's names "1".."n"
    are dropped, as ``fitted``). ``newdata``: mapping column -> 1-D array or
    duck-typed Categorical (rformula.data_column); NA (nan, None, code -1) as R's
    default ``na.action = na.pass``: NA predictions, or R's error for NA grouping
    values unless ``allow_new_levels`` (then no random effect for that row)."""
    if type not in ("link", "response"):
        raise ValueError("'arg' should be one of \"link\", \"response\"")
    if newdata is not None and m.devcomp.dims.get("NLMM"):
        return _predict_nlmer_newdata(m, newdata, re_form)
    if terms is not None:
        raise NotImplementedError("terms functionality for predict not yet implemented")
    if newparams is not None:
        raise NotImplementedError("predict(newparams=) (setParams) not implemented")
    keep: dict = {}
    glmm = getattr(m, "GLMM", False)
    if newdata is None and re_form is None and not random_only:
        if glmm:
            pred = m.resp.eta() if type == "link" else m.mu.copy()
        else:
            pred = fitted(m)                               # na.omit(fitted(object)), napredict
    else:
        re = isRE(re_form)
        bars = (_all_bars(m) if re_form is None else _re_bars(re_form)) if re else None
        pred = _predict(m, newdata, bars, random_only, allow_new_levels, keep)
        if glmm and type == "response":
            from .glmer import linkinv
            pred = linkinv(m.family, pred)
        if newdata is None:                                # napredict(fit's na.action, pred)
            from .rformula import napredict
            pred = napredict(m.na_action, pred)
    if not se_fit:
        return pred
    return PredictSE(pred, _se_fit(m, newdata, re_form, random_only, allow_new_levels, keep))


@dataclass
class PredictSE:
    """R ``predict(se.fit = TRUE)``'s list: ``fit`` and ``se_fit`` (R ``se.fit``),
    names dropped (DESIGN L2). Under na.exclude ``fit`` is padded, ``se_fit`` is
    not (as R)."""
    fit: np.ndarray
    se_fit: np.ndarray


def _se_fit(m, newdata, re_form, random_only: bool, allow_new_levels: bool, keep: dict) -> np.ndarray:
    """predict.merMod's se.fit part (lme4 2.0-6 predict.R:588-670):
    ``sqrt(quad.tdiag(Cmat, cbind(Z, X)))`` with ``Cmat = vcov_full(object)``,
    subset (and zero-padded for new levels) to the random effects present in Z.
    Values in R's operation order: quad.tdiag = ``rowSums(tcrossprod(ZX, Cmat) *
    ZX)`` (cholmod_ssmult, or cholmod_sdmult once Cmat is a padded base matrix,
    then Matrix's ``*`` and rowSums), each a plain double sum in ascending index
    order. Patterns (which entries R stores) only decide where a NaN of newdata
    reaches. shortcut: dense n x (q + p) arrays; fine for lmer's usual sizes."""
    from .inference import _csc_dense, _vcov_full
    Cmat, Cm, names = _vcov_full(m, m.sigma)
    q, p = len(m.b), len(m.fixef)
    newRE, Zm = keep.get("newRE"), None
    if newdata is None:
        X = m.pp.pp.X
        if re_form is None:
            Z = _csc_dense(m.pp.pp.Zt).T
        elif isRE(re_form):
            Z = None
        else:
            Z = np.zeros((X.shape[0], q))
    else:
        X = keep.get("X", m.pp.pp.X)                       # random.only keeps getME(object, "X")
        Z = None if isRE(re_form) else np.zeros((X.shape[0], q))
    if Z is None:                                          # t(newRE$Zt): its stored entries
        Z = _csc_dense(newRE.Zt).T
        Zm = _csc_dense(CSC(np.ones(len(newRE.Zt.x)), newRE.Zt.i, newRE.Zt.p, newRE.Zt.shape)).T > 0
    elif Zm is None:
        Zm = Z != 0                                        # drop0'd Zt; Matrix(0, ...) is empty
    if random_only:
        X = np.zeros((Z.shape[0], p))
    ZX = np.hstack([Z, X])
    ZXm = np.hstack([Zm, X != 0])                          # cbind: the dense X loses its zeros
    dense = False
    if ZX.shape[1] != Cmat.shape[0]:
        Z_factors = newRE.flist if newRE is not None else {}
        C_levels = {g: list(_label(v) for v in f.levels) for g, f in m.flist.items()}
        cnms = {}
        for g, cn in m.cnms:
            cnms.setdefault(g, list(cn))                   # cnms[[grp]]: the first term
        fix_nms = list(m.fixef)
        if allow_new_levels:                               # pad_Cmat / zero_padding
            n_padded = 0
            for grp in [g for g in C_levels if g in Z_factors]:
                n_lvl = len(C_levels[grp])
                added = [lv for lv in dict.fromkeys(_label(v) for v in Z_factors[grp].levels)
                         if lv not in C_levels[grp]]
                if not added:
                    continue
                C_levels[grp] = C_levels[grp] + added
                added_nms = [f"{grp}.{lv}.{c}" for lv in added for c in cnms[grp]]
                n_padded += n_lvl * len(cnms[grp])
                n_new = len(added_nms)
                names = names[:n_padded] + added_nms + names[n_padded:]
                Cmat = np.insert(np.insert(Cmat, [n_padded] * n_new, 0.0, axis=0),
                                 [n_padded] * n_new, 0.0, axis=1)
                dense = True                               # as.matrix(): a base matrix
                n_padded += n_new
        is_group = np.array([nm not in fix_nms for nm in names])
        keep_idx = ~is_group
        mask = np.array([b for g in C_levels if g in Z_factors
                         for lv in C_levels[g]
                         for b in [lv in set(_label(v) for v in Z_factors[g].levels)] * len(cnms[g])],
                        dtype=bool)
        keep_idx[:len(mask)] = is_group[:len(mask)] & mask
        Cmat = Cmat[np.ix_(keep_idx, keep_idx)]
        Cm = np.ones_like(Cmat, dtype=bool) if dense else Cm[np.ix_(keep_idx, keep_idx)]
    if ZX.shape[1] != Cmat.shape[0]:
        raise ValueError("error in evaluating the argument 'x' in selecting a method for "
                         "function 'rowSums': non-conformable arguments")
    # tcrossprod(ZX, Cmat): column j sums ZX[, k] * Cmat[k, j] over k ascending where
    # both are stored (ssmult; sdmult uses every k of a dense Cmat)
    tc = np.zeros((ZX.shape[0], Cmat.shape[1]))
    with np.errstate(invalid="ignore"):
        for k in range(ZX.shape[1]):
            both = ZXm[:, k][:, None] & Cm[k][None, :]
            tc += np.where(both, ZX[:, k][:, None] * Cmat[k][None, :], 0.0)
        prod_m = np.ones_like(ZXm) if dense else ((ZXm.astype(np.int64) @ Cm.astype(np.int64)) > 0) & ZXm
        prod = np.where(prod_m, tc * ZX, 0.0)
        acc = np.zeros(ZX.shape[0])
        for j in range(ZX.shape[1]):                      # Matrix rowSums: by column, double
            acc += prod[:, j]
        return np.sqrt(acc)


# ---- simulate.merMod (.simulateFun, LMM) ----------------------------------------------------

@dataclass
class SimFrame:
    """R's simulate() data.frame: columns ``sim_1..sim_nsim``, ``row_names``, and
    ``seed`` = attr(, "seed") (R's ``.Random.seed`` after set.seed, int32), and
    ``na_action`` = attr(, "na.action") (the fit's rformula.NaAction; None = NULL)."""
    columns: dict[str, np.ndarray]
    row_names: list[str]
    seed: np.ndarray
    na_action: Any = None


def sim_list(sf: SimFrame) -> list[tuple[str, Any]]:
    """R's ``ss[[i]]`` (Track Z1): the data.frame's columns, a binomial two-column
    simulation (``sim_k.<a>``, ``sim_k.<b>``) joined back into one n x 2 matrix."""
    out: dict[str, list] = {}
    for k, v in sf.columns.items():
        out.setdefault(k.split(".", 1)[0], []).append(v)
    return [(k, v[0] if len(v) == 1 else np.column_stack(v)) for k, v in out.items()]


_MISSING = object()


def _nsim(nsim) -> int:
    if isinstance(nsim, (bool, np.bool_)) or int(nsim) != nsim or int(nsim) <= 0:
        raise ValueError("(nsim <- as.integer(nsim[1])) > 0 is not TRUE")
    return int(nsim)


def _seed(seed) -> np.ndarray:
    """.simulateFun: set.seed(seed) if given; initialize the RNG if necessary;
    the state is returned (R's attr(, "seed"))."""
    if seed is not None:
        rrng.set_seed(seed)
    if rrng.get_random_seed() is None:
        rrng.runif(1)
    return rrng.get_random_seed()


def _simulate_values(etapred: np.ndarray, Lambdat: CSC | None, Zt: CSC | None, sigma: float,
                     nsim: int, RNGstate: np.ndarray) -> SimFrame:
    """.simulateFun from ``sim.reff`` on, LMM: ``etapred + sigma * (sim.reff + rnorm)``
    with ``sim.reff = t(Lambdat %*% Zt) %*% matrix(rnorm(q * nsim), ncol = nsim)``
    (no random part to simulate: ``Lambdat`` None, sim.reff = 0)."""
    n = len(etapred)
    if Lambdat is not None:
        LZ = _csc_matmul(Lambdat, Zt)                      # Lambdat %*% Zt (cholmod_ssmult)
        q = LZ.shape[0]
        u = rrng.rnorm(q * nsim)                           # cluster.rand(ncol(U) * nsim)
        sim_reff = np.empty((n, nsim))
        for k in range(nsim):                              # t(LZ) %*% u: cholmod_sdmult
            uk = u[q * k: q * (k + 1)]
            for i in range(n):
                acc = 0.0
                for p in range(LZ.p[i], LZ.p[i + 1]):
                    acc += float(LZ.x[p]) * (1.0 * float(uk[LZ.i[p]]))
                sim_reff[i, k] = acc
    else:
        sim_reff = 0.0
    z = rrng.rnorm(n * nsim).reshape((n, nsim), order="F")
    val = etapred[:, None] + sigma * (sim_reff + z)
    rn = [str(k) for k in range(1, n + 1)]                 # names(fitted) / rownames(newdata)
    return SimFrame({f"sim_{k + 1}": val[:, k].copy() for k in range(nsim)}, rn, RNGstate)


def _sim_columns(val: np.ndarray, n: int, nsim: int) -> dict[str, np.ndarray]:
    """R's ``dim(val) <- c(n, nsim)`` + ``as.data.frame``: column k is portion k."""
    mat = val.reshape((n, nsim), order="F")
    return {f"sim_{k + 1}": mat[:, k].copy() for k in range(nsim)}


def _simulate_glmm(m, nsim: int, etapred: np.ndarray, comp, newdata, allow_new_levels,
                   RNGstate: np.ndarray) -> SimFrame:
    """.simulateFun's GLMM branch (R/predict.R): ``etasim = etapred + sim.reff`` then
    ``musim = linkinv(etasim)``; the family's sim function draws from musim. The random
    effects are added *unscaled* (GLMM has no sigma on the link scale)."""
    from .glmer import isNBfamily, linkinv
    n = len(etapred)
    if comp:
        newRE = mkNewReTrms(m, m.frame if newdata is None else newdata, comp, allow_new_levels)
        LZ = _csc_matmul(newRE.Lambdat, newRE.Zt)
        q = LZ.shape[0]
        u = rrng.rnorm(q * nsim)
        sim_reff = np.empty((n, nsim))
        for k in range(nsim):
            uk = u[q * k: q * (k + 1)]
            for i in range(n):
                acc = 0.0
                for p in range(LZ.p[i], LZ.p[i + 1]):
                    acc += float(LZ.x[p]) * float(uk[LZ.i[p]])
                sim_reff[i, k] = acc
    else:
        sim_reff = 0.0
    eta_flat = np.asarray(etapred[:, None] + sim_reff).ravel(order="F")
    ftd = np.asarray(linkinv(m.family, eta_flat), float)   # rep_len(musim, n*nsim), as.vector
    N = n * nsim
    fam = m.family.family
    resp = m.frame[next(iter(m.frame))]                    # model.response(object@frame)
    if newdata is not None:
        wts = np.ones(_col_nrow(newdata))                  # nullWts -> rep(1, nrow(newdata))
    else:
        wts = np.asarray(m.resp.weights, float)
    if fam == "gaussian":
        if np.any(wts != 1):
            import warnings
            warnings.warn("ignoring prior weights")
        cols = _sim_columns(rrng.rnorm(N, mean=ftd, sd=m.sigma), n, nsim)
    elif isNBfamily(fam):                                  # negative.binomial_simfun (Y4)
        if np.any(wts != 1):
            import warnings
            warnings.warn("ignoring prior weights")
        cols = _sim_columns(rrng.rnbinom(N, size=m.family.theta, mu=ftd), n, nsim)
    elif fam == "poisson":
        if np.any(wts != 1):
            import warnings
            warnings.warn("ignoring prior weights")
        cols = _sim_columns(rrng.rpois(N, ftd), n, nsim)
    elif fam == "Gamma":
        if np.any(wts != 1):
            print("using weights to scale shape parameter")   # R message()
        shape = np.resize((1.0 / m.sigma ** 2) * wts, N)
        scale = 1.0 / (shape / ftd)                        # rgamma(rate=) -> scale
        cols = _sim_columns(rrng.rgamma(N, shape=shape, scale=scale), n, nsim)
    elif fam == "binomial" and isinstance(resp, RMatrix):
        w = np.resize(wts, N)
        Y = rrng.rbinom(N, size=w, prob=ftd)
        cnames = list(resp.colnames or ["V1", "V2"])
        cnames = [c if c else f"V{k + 1}" for k, c in enumerate(cnames)]
        cols = {}
        for k in range(nsim):
            yk, wk = Y[k * n:(k + 1) * n], w[k * n:(k + 1) * n]
            cols[f"sim_{k + 1}.{cnames[0]}"] = yk.copy()
            cols[f"sim_{k + 1}.{cnames[1]}"] = wk - yk
    elif fam == "binomial" and isinstance(resp, RFactor):
        b = rrng.rbinom(N, size=1.0, prob=ftd).astype(int)
        lev = np.asarray(resp.levels)
        cols = {f"sim_{k + 1}": lev[b[k * n:(k + 1) * n]] for k in range(nsim)}
    else:                                                  # 1-column / proportion binomial
        w = np.resize(wts, N)
        cols = _sim_columns(rrng.rbinom(N, size=w, prob=ftd) / w, n, nsim)
    rn = [str(k) for k in range(1, n + 1)]
    return SimFrame(cols, rn, RNGstate)


def simulate(m, nsim: int = 1, seed=None, use_u: bool | None = None, re_form=_MISSING,
             newdata: Mapping[str, Any] | None = None, newparams=None,
             allow_new_levels: bool = False, family=None, na_action: str | None = None) -> SimFrame:
    """R ``simulate(m, nsim, seed, use.u, re.form, newdata, newparams,
    allow.new.levels, na.action)`` for an lmer fit, with R's RNG (:mod:`rrng`): the same seed
    gives R's numbers. ``use_u`` None and ``re_form`` unset = R's missing (re.form NA).
    ``na_action`` None = R's missing (the fit's na.action applies), else "na.exclude" /
    "na.omit" / "na.pass" / "na.fail" replaces its class (rows dropped for NA are then
    padded with NA, or not).
    ``m`` a formula string: R's ``simulate.formula`` (de novo simulation from
    ``newdata`` and ``newparams``; see :func:`simulate_formula`)."""
    from .nlmm import check_nlmm
    check_nlmm(m, "simulate")
    if isinstance(m, str):
        if use_u is not None or re_form is not _MISSING or allow_new_levels:
            raise NotImplementedError("simulate(<formula>) with use.u / re.form / "
                                      "allow.new.levels not implemented")
        return simulate_formula(m, nsim, seed, newdata=newdata, newparams=newparams,
                                family=family)
    if family is not None:
        raise NotImplementedError("simulate(<merMod>, family=) not implemented")
    if newparams is not None:
        raise NotImplementedError("simulate(newparams=) (setParams) not implemented")
    nsim = _nsim(nsim)
    if use_u is not None:
        if re_form is not _MISSING:
            raise ValueError("should specify only one of 'use.u' and 're.form'")
        re_form = None if use_u else "~0"
    elif re_form is _MISSING:
        re_form = math.nan
    full = _all_bars(m)
    bars = (full if re_form is None else _re_bars(re_form)) if isRE(re_form) else None
    RNGstate = _seed(seed)
    etapred = _predict(m, newdata, bars, False, allow_new_levels)
    # compReForm: the model's RE terms minus those conditioned on (update(.~.-XX))
    cond = {_bar_key(b) for b in bars} if bars is not None else set()
    comp = [b for b in full if _bar_key(b) not in cond]
    if getattr(m, "GLMM", False):
        sf = _simulate_glmm(m, nsim, etapred, comp, newdata, allow_new_levels, RNGstate)
    elif not comp:
        sf = _simulate_values(etapred, None, None, m.sigma, nsim, RNGstate)
    else:
        newRE = mkNewReTrms(m, m.frame if newdata is None else newdata, comp, allow_new_levels)
        sf = _simulate_values(etapred, newRE.Lambdat, newRE.Zt, m.sigma, nsim, RNGstate)
    return _simulate_na(m, sf, newdata, na_action)


def _simulate_na(m, sf: SimFrame, newdata, na_action: str | None) -> SimFrame:
    """.simulateFun's tail (Track T): row names = names(fitted(m)) of the non-NA rows
    (the frame's row names), or newdata's; then each column napredict()ed with the
    fit's na.action, its class replaced by ``na_action``'s when given; row names
    refilled from the padded names; attr(, "na.action") kept."""
    import dataclasses
    from .rformula import napredict
    if newdata is None and m.row_names is not None:
        sf.row_names = list(m.row_names)
    na = m.na_action
    if na is not None and na_action is not None:
        kinds = {"na.exclude": "exclude", "na.omit": "omit", "na.pass": "NULL"}
        if na_action == "na.fail":
            raise ValueError("missing values in object")             # na.fail(NA)
        if na_action not in kinds:
            raise ValueError(f"unknown na_action {na_action!r}")
        na = dataclasses.replace(na, kind=kinds[na_action])           # class(fit.na.action) <-
    sf.na_action = na
    if na is None or na.kind != "exclude":
        return sf
    if newdata is not None:
        raise NotImplementedError("simulate(newdata=) of a fit with na.exclude not implemented")
    sf.columns = {k: napredict(na, v) for k, v in sf.columns.items()}
    names = [None] * (len(sf.row_names) + len(na.omit))          # naresid.exclude: names(omit)
    for i, nm in zip(na.omit - 1, na.names):
        names[i] = nm
    rest = iter(sf.row_names)
    sf.row_names = [nm if nm is not None else next(rest) for nm in names]
    return sf


# ---- de novo: simulate.formula, mkParsTemplate, mkDataTemplate (utilities.R) ---------------

def _formula_parts(formula: str, data: Mapping[str, Any]):
    """What ``lFormula(formula, data, control = lmerControl(check.formula.LHS = "ignore"))``
    gives the simulation: X (+ column names, offset) of the right-hand side and the
    random-effects terms (modular.mkReTrms, us only). The response is ignored."""
    lhs, tilde, rhs = formula.partition("~")
    if not tilde:
        raise ValueError(f"not a formula: {formula!r}")
    form = no_specials_(parse("~" + rhs))
    rhs_e = nobars_(form.args[-1][1])
    t = terms_formula(Call("~", ((None, Num(1.0) if rhs_e is None else rhs_e),)), list(data))
    ev = _Eval(data)
    n = _nrow(data)
    vals = [_drop_unused(v) if isinstance(v, RFactor) else v for v in (ev(x) for x in t.variables)]
    if vals:
        X, names = model_matrix(t, vals)
    elif t.intercept:
        X, names = np.ones((n, 1), order="F"), ["(Intercept)"]
    else:
        raise NotImplementedError("a fixed part without columns (p = 0) not implemented")
    offset = 0.0
    for i in t.offset:
        offset = offset + np.asarray(vals[i], np.float64)
    bars = parse_formula("y ~" + rhs).bars
    if any(b.special != "us" for b in bars):
        raise NotImplementedError("covariance specials in simulate(<formula>) / templates "
                                  "not implemented")
    cols = {k: data_column(data, k) for k in dict.fromkeys(
        v for b in bars for t_ in b.vars + b.group for v in _all_vars(t_))}
    return X, names, offset, mkReTrms(bars, cols, n)


def _theta_names(cnms) -> list[str]:
    """mapply(mkPfun(), names(cnms), cnms): "g.c" on the diagonal, "g.ci.cj" below,
    column-major lower triangle."""
    out = []
    for g, cn in cnms:
        nc = len(cn)
        out += [f"{g}.{cn[i]}" if i == j else f"{g}.{cn[i]}.{cn[j]}"
                for j in range(nc) for i in range(j, nc)]
    return out


def mkParsTemplate(formula: str, data: Mapping[str, Any] | None = None) -> dict:
    """lme4 ``mkParsTemplate(formula, data)``: ``{"beta": {name: 0.0}, "theta":
    {name: value}, "sigma": 1.0}`` (R's named list of named vectors). Without
    ``data``, R's ``mkMinimalData``: every variable 0, two rows."""
    if data is None:
        data = {v: np.zeros(2) for v in _formula_vars(formula)}
    _, xnames, _, rt = _formula_parts(formula, data)
    return {"beta": {nm: 0.0 for nm in xnames},
            "theta": dict(zip(_theta_names(rt.cnms), rt.theta.tolist())), "sigma": 1.0}


def mkDataTemplate(formula: str, nGrps: int = 2, nPerGrp: int = 1, rfunc=None,
                   **kwargs) -> dict[str, np.ndarray]:
    """lme4 ``mkDataTemplate(formula, nGrps, nPerGrp, rfunc, ...)``: every
    combination of the grouping factors (``expand.grid`` of ``gl(nGrps, nPerGrp)``,
    first factor fastest), covariates from ``rfunc(nObs, **kwargs)`` (default 0)
    in ``all.vars`` order. Grouping columns are int labels 1..nGrps (DESIGN L6:
    their sorted order is gl's level order). R's unused ``data`` argument is dropped."""
    bars = parse_formula("y ~" + formula.partition("~")[2]).bars
    grp = list(dict.fromkeys(b.gname for b in bars))          # unique(barnames(findbars))
    cov = [v for v in _formula_vars(formula) if v not in grp]
    gl = np.repeat(np.arange(1, nGrps + 1), nPerGrp)
    out: dict[str, np.ndarray] = {}
    nObs = len(gl) ** len(grp)
    for k, g in enumerate(grp):                                # expand.grid
        out[g] = np.tile(np.repeat(gl, len(gl) ** k), len(gl) ** (len(grp) - 1 - k))
    if rfunc is None:
        rfunc = lambda n, **kw: np.zeros(n)                    # noqa: E731
    for v in cov:
        out[v] = np.asarray(rfunc(nObs, **kwargs), dtype=np.float64)
    return out


def _formula_vars(formula: str) -> list[str]:
    """all.vars(formula), in order of appearance."""
    out: list[str] = []

    def walk(e):
        if isinstance(e, Sym):
            out.append(e.name)
        elif isinstance(e, Call):
            for _, a in e.args:
                walk(a)
    walk(parse(formula))
    return list(dict.fromkeys(out))


def _named(x, names: list[str], what: str) -> np.ndarray:
    """setParams' length check and matchNames (a dict = R's named vector)."""
    if isinstance(x, Mapping):
        if len(x) != len(names):
            raise ValueError(f"length mismatch in {what} ({len(x)} != {len(names)})")
        if set(x) != set(names):
            raise ValueError(f"mismatch between '{what}' parameter vector names and internal "
                             f"names ({','.join(names)})")
        return np.array([float(x[k]) for k in names])
    a = np.asarray(x, dtype=np.float64).ravel()
    if a.size != len(names):
        raise ValueError(f"length mismatch in {what} ({a.size} != {len(names)})")
    return a


def simulate_formula(formula: str, nsim: int = 1, seed=None, newdata: Mapping[str, Any] | None = None,
                     newparams: Mapping[str, Any] | None = None, family=None) -> SimFrame:
    """R ``simulate(formula, nsim, seed, newdata, newparams, family)`` for a gaussian
    LMM (``.simulateFun`` with ``object`` missing): builds the model from ``newdata``,
    sets ``newparams`` (``beta``, ``theta``, ``sigma``: R's setParams with
    requireSigma) and simulates with re.form = NA."""
    if newdata is None or newparams is None:
        raise ValueError("if 'object' is missing, must specify all of 'formula', 'newdata', "
                         "and 'newparams'")
    if family not in (None, "gaussian"):
        raise NotImplementedError("simulate(<formula>, family=) other than gaussian (glmer) "
                                  "not implemented")
    lhs = parse(formula)
    if isinstance(lhs, Call) and lhs.fn == "~" and len(lhs.args) == 2:
        try:                                               # simulate.formula evaluates the LHS
            _Eval(newdata)(lhs.arg(0))
        except (KeyError, ValueError, NotImplementedError) as e:
            raise ValueError(f"Error evaluating the left-hand side of the formula: {e}") from e
    X, xnames, offset, rt = _formula_parts(formula, newdata)
    nsim = _nsim(nsim)
    pnames = ("beta", "theta", "par", "sigma")
    if not isinstance(newparams, Mapping):
        raise ValueError("params should be specifed as a list with elements from "
                         "{'beta', 'theta', 'par', 'sigma'}")
    if newparams.get("sigma") is None:
        raise ValueError("must specify sigma when using a family with an estimated "
                         "scale/dispersion parameter")
    if set(newparams) - set(pnames):
        raise ValueError("params should be specifed as a list with elements from "
                         "{'beta', 'theta', 'par', 'sigma'}")
    if newparams.get("beta") is None or newparams.get("theta") is None or "par" in newparams:
        # R warns and keeps the unfitted object's values (or maps par via mkTheta)
        raise NotImplementedError("newparams without both beta and theta, or with par, "
                                  "not implemented")
    beta = _named(newparams["beta"], xnames, "beta")
    theta = _named(newparams["theta"], _theta_names(rt.cnms), "theta")
    sigma = float(newparams["sigma"])
    RNGstate = _seed(seed)
    etapred = _dgemv(X, beta) + offset                     # predict(re.form = NA)
    Lambdat = CSC(theta[rt.Lind - 1], rt.Lambdat.i, rt.Lambdat.p, rt.Lambdat.shape)
    return _simulate_values(etapred, Lambdat, rt.Zt, sigma, nsim, RNGstate)
