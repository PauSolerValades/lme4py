"""lme4 2.0-6 ``lmList`` (R/lmList.R) and the nlme 3.1-170 methods lme4 reuses for
it (fixef.lmList, ranef.lmList, summary.lmList, print.summary.lmList), Track Z2.

``lmList(formula, data, family, subset, weights, offset, pool, warn)`` fits one
``lm`` (``glm`` with a family) per level of the grouping factor of
``y ~ x | g`` (stats ports in ``lmfit``). Result ``LmList4`` (R S4 class
``lmList4``); see DESIGN Z2-5 for the Python shapes.
"""
from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .driver import _LD
from .lmfit import NA_REAL, LmFit, is_na
from .rformula import (Call, RFactor, _drop_unused, _Eval, _nrow, _take, as_character,
                       data_column, deparse, parse, r_factor)

# deparse(conditionCall(e)) of the errors R's per-group fits raise (warnErrList's text)
_ERROR_CALLS = {
    "contrasts can be applied only to factors with 2 or more levels":
        "`contrasts<-`(`*tmp*`, value = contr.funs[1 + isOF[nn]])",
}


@dataclass
class LmList4:
    """R ``lmList4``: ``fits`` = the named list of per-group fits (None where the fit
    failed, R's NULL), in the levels order of ``groups``; slots ``call``, ``pool``,
    ``groups`` (ordered factor), ``origOrder`` (1-based); attributes ``groupsForm``
    and ``warningMsg``."""
    fits: dict[str, LmFit | None]
    call: dict
    pool: bool
    groups: RFactor
    origOrder: list
    groupsForm: str
    warningMsg: str | None = None
    family: Any = None

    @property
    def fixef(self) -> dict[str, float]:
        """nlme ``fixef.lmList``: ``colMeans(coef(object), na.rm = TRUE)``."""
        cf = coef(self)
        out = {}
        for k, v in cf.columns.items():
            ok = v[~np.isnan(v)]
            s = _LD(0)
            for x in ok:
                s += x
            with np.errstate(invalid="ignore"):
                out[k] = float(s / _LD(len(ok)))        # cnt 0: 0/0, x87's NaN (sign set)
        return out

    @property
    def sigma(self) -> float:
        """lme4 ``sigma.lmList4``: the pooled SD, or 1 without a scale (GLM)."""
        return float(pooledSD(self)) if hasScale(self) else 1.0

    def __str__(self) -> str:
        return show(self)


def _modelFormula(form):
    if not (isinstance(form, Call) and form.fn == "~" and len(form.args) == 2):
        raise ValueError("formula must be a two-sided formula object")
    rhs = form.arg(1)
    if not (isinstance(rhs, Call) and rhs.fn == "|"):
        raise ValueError("rhs of formula must be a conditioning expression")
    return _dropOffset(Call("~", (form.args[0], (None, rhs.arg(0))))), rhs.arg(1)


def _dropOffset(form):
    """lme4 dropOffset: remove offset() terms."""
    if not isinstance(form, Call):
        return form
    if form.fn == "offset":
        return None
    if len(form.args) == 1:
        return Call(form.fn, ((form.args[0][0], _dropOffset(form.arg(0))),))
    nb2, nb3 = _dropOffset(form.arg(0)), _dropOffset(form.arg(1))
    if nb2 is None:
        return nb3
    if nb3 is None:
        return nb2
    return Call(form.fn, ((form.args[0][0], nb2), (form.args[1][0], nb3)) + form.args[2:])


def get_grpvars(form) -> list[str]:
    """lme4 get_grpvars: the grouping expression of each findbars_x term."""
    from .formula_tools import findbars_x
    return [deparse(t.arg(0).arg(1)) for t in findbars_x(form)]


def _hasScale_family(name: str) -> bool:
    return name in ("gaussian", "Gamma", "inverse.gaussian")


def lmList(formula: str, data: Mapping[str, Any], family=None, subset=None, weights=None,
           offset=None, pool: bool | None = None, warn: bool = True) -> LmList4:
    """R ``lmList(formula, data, family, subset, weights, offset, pool, warn)``:
    ``formula`` is ``"y ~ x | g"``; ``family`` None = ``lm`` fits, else ``glm`` with
    that family (name or ``as_family`` spec); ``weights``/``offset``: array or R
    expression string (as ``lmer``); ``subset``: R expression string or bool array."""
    from .formula_tools import _subbars
    from .rformula import _extra, _subset_rows, terms_formula
    form = parse(formula)
    isGLM = family is not None
    fam = None
    if isGLM:
        from .glmer import as_family
        fam = as_family(family)
    if pool is None:
        pool = not isGLM or _hasScale_family(fam.family)
    ff = get_grpvars(form)
    if len(ff) > 1:
        raise ValueError("lme4::lmList only works with simple grouping formulas (not involving "
                         "* or /); \n            use interaction(...) to construct an "
                         "appropriate grouping variable first.")
    # frm <- model.frame(subbars(formula), data, subset, weights, offset, na.action = na.pass,
    # drop.unused.levels = TRUE): only its groups, weights and offset are used
    model, groups_e = _modelFormula(form)
    N = None
    ev = _Eval(data)
    gval = ev(groups_e)
    N = _nrow(gval)
    rows = np.arange(N) if subset is None else _subset_rows(subset, data, N)
    if (rows < 0).any():
        raise NotImplementedError("NA in lmList(subset = ) not implemented")
    gval = _take(gval, rows)
    groups = _drop_unused(gval) if isinstance(gval, RFactor) else r_factor(gval)
    extra = {}
    if weights is not None:
        extra["(weights)"] = _take(_extra(weights, data, "weights"), rows)
    off = None if offset is None else _take(_extra(offset, data, "offset"), rows)
    fr_terms = terms_formula(_subbars(form), list(data.keys()))
    for i in fr_terms.offset:                              # model.offset(frm)
        o = np.asarray(_take(ev(fr_terms.variables[i]), rows), np.float64)
        off = o if off is None else off + o
    if off is not None:
        extra["(offset)"] = off
    cols = {k: data_column(data, k) for k in data}
    if subset is not None:                                 # data[subset, ]
        cols = {k: _take(v, rows) for k, v in cols.items()}
    for k, v in extra.items():
        if len(v) != _nrow(next(iter(cols.values()))):
            raise ValueError(f"replacement has {len(v)} rows, data has "
                             f"{_nrow(next(iter(cols.values())))}")
    cols.update(extra)
    mform = deparse(model)
    fits: dict[str, LmFit | None] = {}
    errors: list[str] = []
    for k, lev in enumerate(groups.levels):               # split(data, groups)
        idx = np.flatnonzero(groups.codes == k)
        sub = {c: _take(v, idx) for c, v in cols.items()}
        try:
            if isGLM:
                from .lmfit import glm
                fits[lev] = glm(mform, sub, fam, weights=sub.get("(weights)"),
                                offset=sub.get("(offset)"))
            else:
                from .lmfit import lm
                fits[lev] = lm(mform, sub, weights=sub.get("(weights)"),
                               offset=sub.get("(offset)"))
        except (ValueError, ArithmeticError) as e:
            fits[lev] = None
            errors.append(str(e))
    wmsg = _warnErrList(errors)
    if warn and wmsg:
        if re.search(r"contrasts.* factors? .* 2 ", wmsg):
            nfail = sum(f is None for f in fits.values())
            warnings.warn(f"Fitting failed for {nfail} group(s), probably because a factor "
                          "only had one level" + re.sub(r"^.*:", ":\n ", wmsg))
        else:
            warnings.warn(wmsg)
    labels = [as_character(groups.levels[c]) if c >= 0 else None for c in groups.codes]
    names = list(fits)
    orig = [names.index(s) + 1 for s in dict.fromkeys(labels) if s is not None]
    call = {"formula": formula}
    for k, v in (("family", family), ("subset", subset), ("weights", weights),
                 ("offset", offset)):
        if v is not None:
            call[k] = v
    return LmList4(fits, call, bool(pool), RFactor(groups.levels, groups.codes, True), orig,
                   "~" + ff[0], wmsg, fam)


def _warnErrList(errors: list[str]) -> str | None:
    """utils warnErrList's message for the caught errors (None: no errors)."""
    if not errors:
        return None
    tt = {}
    for e in sorted(errors):                               # table(): sorted names
        tt[e] = tt.get(e, 0) + 1
    if len(tt) == 1:
        (msg, n), = tt.items()
        call = _ERROR_CALLS.get(msg, "FUN(X[[i]], ...)")   # shortcut: known R calls only
        if n == 1:
            return f"{n} error caught in {call}: {msg}"
        return f"{n} times caught the same error in {call}: {msg}"
    # shortcut: R appends capture.output(sort(tt)) (a printed table); upgrade if needed
    call = _ERROR_CALLS.get(errors[0], "FUN(X[[i]], ...)")
    return (f"{sum(tt.values())} errors caught in {call}.  The error messages and their "
            "frequencies are\n" + "\n".join(f"{n} {m}" for m, n in sorted(tt.items(),
                                                                         key=lambda t: t[1])))


def coef(x: LmList4):
    """lme4 ``coef.lmList4``: groups x coefficients (union of the names, in fit
    order; NA (nan) where a group lacks one), as ``RanefFrame(columns, row_names)``."""
    from .accessors import RanefFrame
    nonnull = [f for f in x.fits.values() if f is not None]
    if not nonnull:
        return {k: None for k in x.fits}
    allnames: list[str] = []
    for f in nonnull:
        allnames += [k for k in f.coefficients if k not in allnames]
    cols = {k: np.full(len(x.fits), NA_REAL) for k in allnames}
    for i, f in enumerate(x.fits.values()):
        if f is not None:
            for k, v in f.coefficients.items():
                cols[k][i] = v
    return RanefFrame(cols, list(x.fits))


def ranef(x: LmList4):
    """nlme ``ranef.lmList``: each coefficient minus its mean over groups (na.rm)."""
    from .accessors import RanefFrame
    from .driver import _r_mean
    cf = coef(x)
    cols = {}
    for k, v in cf.columns.items():
        with np.errstate(invalid="ignore"):          # mean(numeric(0)): NaN, silently in R
            cols[k] = v - _r_mean(v[~np.isnan(v)])
    return RanefFrame(cols, list(cf.row_names))


def isGLMlist(x: LmList4) -> bool:
    return x.family is not None and next(iter(x.fits.values()), None) is not None


def hasScale(x: LmList4) -> bool:
    """lme4 hasScale: not a GLM list, or a GLM family with a scale."""
    if x.family is None:
        return True
    first = next(iter(x.fits.values()), None)
    if first is None:
        raise ValueError("no applicable method for 'family' applied to an object of class "
                         "\"NULL\"")
    return _hasScale_family(x.family.family)


def _rowsum2(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    a, b = _LD(0), _LD(0)
    for u, v in pairs:
        a += u
        b += v
    return float(a), float(b)


def pooledSD(x: LmList4, allow_0_df: bool = True):
    """lme4 ``pooledSD(x)``: sqrt(sum RSS / sum residual df), with attribute ``df``;
    returns ``PooledSD`` (float with ``.df``)."""
    if not hasScale(x):
        if allow_0_df:
            return PooledSD(1.0, math.nan)
        raise ValueError("no scale, hence no pooled SD for this object")
    from .driver import _r_sum
    pairs = []
    for f in x.fits.values():
        if f is None:
            pairs.append((0.0, 0.0))
        else:
            res = _resid(f)
            pairs.append((_r_sum(res * res), float(f.df_residual)))
    ss, df = _rowsum2(pairs)
    if df == 0:
        raise ValueError("No degrees of freedom for estimating std. dev.")
    return PooledSD(math.sqrt(ss / df), df)


def _resid(f: LmFit) -> np.ndarray:
    """``resid(fit)``: lm residuals (weighted fits: unweighted, as residuals.lm
    type "working"? no: residuals.lm default "working" = z$residuals); glm: deviance."""
    if f.family is not None:
        return f.extra["deviance_resid"]
    return f.residuals


class PooledSD(float):
    """A float with R's attribute ``df``."""
    df: float

    def __new__(cls, value: float, df: float):
        obj = super().__new__(cls, value)
        obj.df = df
        return obj


# ---- printing ---------------------------------------------------------------------------

def _format_col(v: np.ndarray, digits: int = 7) -> list[str]:
    """format.default / printMatrix column of doubles: formatReal of the finite
    values; R's NA (``lmfit.NA_REAL``) printed "NA" (width >= 2), other NaN "NaN"."""
    from .rformat import encodeReal, formatReal
    v = np.asarray(v, dtype=np.float64)
    fin = np.isfinite(v)
    na = is_na(v)
    w, d, e = formatReal(v[fin], digits) if fin.any() else (0, 0, 0)
    if na.any():
        w = max(w, 2)
    if (np.isnan(v) & ~na).any() or np.isposinf(v).any():
        w = max(w, 3)
    if np.isneginf(v).any():
        w = max(w, 4)
    return ["NA".rjust(w) if n else encodeReal(float(a), w, d, e) for a, n in zip(v, na)]


def print_numeric_matrix(M: np.ndarray, rownames, colnames, digits: int = 7) -> str:
    """``print(<double matrix>)`` (printRealMatrix: formatReal per column, NA = nan)."""
    from .rformat import print_matrix
    cols = [_format_col(M[:, j], digits) for j in range(M.shape[1])]
    rows = [[cols[j][i] for j in range(M.shape[1])] for i in range(M.shape[0])]
    return print_matrix(rows, rownames, colnames, right=True)


def _deparse_call(x: LmList4) -> list[str]:
    from .inference import deparse_lines
    args = [f"formula = {x.call['formula']}"]
    fam = x.call.get("family")
    if fam is not None:
        args.append(f"family = {fam if isinstance(fam, str) else x.family.family}")
    for k in ("subset", "weights", "offset"):
        v = x.call.get(k)
        if isinstance(v, str):
            args.append(f"{k} = {v}")
    return deparse_lines("lmList(" + ", ".join(args) + ")")


def show(x: LmList4) -> str:
    """lme4's ``show`` method for lmList4 (R's ``print(x)``); the call has no
    ``data =`` argument (Python cannot know the data's name, DESIGN H6)."""
    from .rformat import format_num
    out = "Call: " + " ".join(_deparse_call(x)) + " \n"
    out += "Coefficients:\n"
    cf = coef(x)
    M = np.column_stack(list(cf.columns.values()))
    out += print_numeric_matrix(M, cf.row_names, list(cf.columns))
    if x.pool:
        sd = pooledSD(x)
        ntot = sum(len(f.fitted_values) for f in x.fits.values() if f is not None)
        out += "\n"
        out += f"Degrees of freedom: {ntot} total; {_fmt_num(sd.df)} residual\n"
        out += "Residual standard error: " + format_num([float(sd)])[0] + "\n"
    return out


def _fmt_num(v: float) -> str:
    """How ``cat()`` writes a double (up to 7 significant digits)."""
    from .rformat import cat_num
    return cat_num(v)


# ---- summary (nlme summary.lmList / print.summary.lmList) -----------------------------

@dataclass
class SummaryLmList:
    """nlme ``summary.lmList`` of an lmList4: R's list elements as fields.
    ``coefficients`` is R's 3-d array groups x 4 x coefficients (``coef_dimnames``);
    ``cov_unscaled`` groups x coef x coef; vectors over groups for ``sigma``,
    ``r_squared``; ``df``/``fstatistic`` groups x 3; NA (missing group) is R's NA."""
    names: list[str]                    # names(summary) in R's order
    call: dict
    coefficients: np.ndarray
    coef_dimnames: tuple
    cov_unscaled: np.ndarray | None
    sigma: np.ndarray | None
    r_squared: np.ndarray | None
    adj_r_squared: list | None
    df: np.ndarray | None
    fstatistic: np.ndarray | None
    residuals: dict
    pool: bool
    df_residual: float | None = None
    RSE: float | None = None
    groupsForm: str = ""
    model: str = ""                     # formula(x): the per-group model formula
    extra: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return print_summary(self)


def _to_3d(lst: list, rows_of, cfNms: list[str], ncol: int, symmetric: bool) -> np.ndarray:
    """to.3d.array + aperm(3:1): groups x ncol x coef (symmetric: groups x coef x coef)."""
    ng, nc = len(lst), len(cfNms)
    val = np.full((ng, nc if symmetric else ncol, nc), NA_REAL)
    for g, el in enumerate(lst):
        if el is None:
            continue
        M, use = rows_of(el)
        idx = [cfNms.index(u) for u in use]
        if symmetric:
            val[np.ix_([g], idx, idx)] = M.T[None, :, :]
        else:
            val[g][:, idx] = M.T
    return val


def summary(x: LmList4, pool: bool | None = None) -> SummaryLmList | None:
    """nlme ``summary.lmList(object, pool = attr(object, "pool"))`` for lm lists
    (glm lists: summary.glm per group)."""
    from .lmfit import summary_lm
    from .pt import pt
    if pool is None:
        pool = x.pool
    isglm = x.family is not None
    if isglm:
        from .lmfit import summary_glm
    sums = [None if f is None else (summary_glm(f) if isglm else summary_lm(f))
            for f in x.fits.values()]
    nonnull = [s for s in sums if s is not None]
    if not nonnull:
        return None
    template = nonnull[0]
    cfNms: list[str] = []
    for s in nonnull:
        cfNms += [k for k in s["coefficients"][1] if k not in cfNms]
    colnames = template["coefficients"][2]
    coefs = _to_3d(sums, lambda s: (s["coefficients"][0], s["coefficients"][1]), cfNms,
                   len(colnames), False)
    cov = _to_3d(sums, lambda s: s["cov.unscaled"], cfNms, 0, True)

    def to2d(key):
        if key not in template:
            return None
        k = len(np.atleast_1d(template[key]))
        out = np.full((len(sums), k), NA_REAL)
        for g, s in enumerate(sums):
            if s is not None:
                out[g] = np.asarray(s[key], dtype=np.float64)
        return out

    sigma = to2d("sigma")
    rsq = to2d("r.squared")
    out = SummaryLmList(
        names=[], call=x.call, coefficients=coefs,
        coef_dimnames=(list(x.fits), list(colnames), cfNms), cov_unscaled=cov,
        sigma=None if sigma is None else sigma[:, 0],
        r_squared=None if rsq is None else rsq[:, 0],
        adj_r_squared=[None if s is None else s.get("adj.r.squared") for s in sums],
        df=to2d("df"), fstatistic=to2d("fstatistic"),
        residuals={k: (None if s is None else s.get("residuals", s.get("deviance.resid")))
                   for k, s in zip(x.fits, sums)},
        pool=bool(pool), groupsForm=x.groupsForm, model=_model_formula(x))
    names = ["call", "terms"] + [k for k in template if k not in ("call",)]
    out.names = names + ["pool"] + (["df.residual", "RSE"] if pool else [])
    out.extra = {k: [None if s is None else s.get(k) for s in sums] for k in template
                 if k not in ("coefficients", "cov.unscaled", "sigma", "r.squared",
                              "adj.r.squared", "df", "fstatistic", "residuals")}
    if pool:
        sd = pooledSD(x)
        dfRes = sd.df
        RSE = float(sd)
        with np.errstate(invalid="ignore", divide="ignore"):
            corRSE = RSE / out.sigma
            out.coefficients[:, 1, :] = out.coefficients[:, 1, :] * corRSE[:, None]
            out.coefficients[:, 2, :] = out.coefficients[:, 2, :] / corRSE[:, None]
        tv = out.coefficients[:, 2, :]
        out.coefficients[:, 3, :] = np.vectorize(
            lambda t: 2 * pt(abs(t), dfRes, False), otypes=[float])(tv)
        out.df_residual, out.RSE = dfRes, RSE
    return out


def _model_formula(x: LmList4) -> str:
    form = parse(x.call["formula"])
    model, _ = _modelFormula(form)
    return deparse(model)


def print_summary(s: SummaryLmList) -> str:
    """nlme ``print.summary.lmList`` (without the ``   Data:`` line, DESIGN H6)."""
    from .rformat import format_num
    m = parse(s.model)
    resp = deparse(m.arg(0))
    cov = deparse(m.arg(1))
    out = "Call:\n"
    out += f"  Model: {resp} ~ {cov} | {s.groupsForm[1:]} \n"
    out += "\n"
    out += "Coefficients:\n"
    groups, cols, cf = s.coef_dimnames
    for k, nm in enumerate(cf):
        out += f"   {nm} \n"
        out += print_numeric_matrix(s.coefficients[:, :, k], groups, cols)
    if s.pool:
        out += "\n"
        out += (f"Residual standard error: {format_num([s.RSE])[0]} on "
                f"{_fmt_num(s.df_residual)} degrees of freedom\n")
    out += "\n"
    return out


# ---- confint (lme4 confint.lmList4) -----------------------------------------------------

@dataclass
class LmListConfint:
    """lme4 ``lmList4.confint``: R's array groups x 2 x coefficients + dimnames."""
    values: np.ndarray
    dimnames: tuple

    def __str__(self) -> str:
        out = 'An object of class "lmList4.confint"\n'
        groups, cols, cf = self.dimnames
        for k, nm in enumerate(cf):
            out += f", , {nm}\n\n"
            out += print_numeric_matrix(self.values[:, :, k], groups, cols)
            out += "\n"
        return out


def confint(x: LmList4, level: float = 0.95, pool: bool | None = None) -> LmListConfint:
    """lme4 ``confint.lmList4(object, parm, level, ...)``. ``pool`` is R's ``...$pool``
    (default NULL: R's ``object$pool`` on the list is NULL, so per-group confint.lm)."""
    from .lmfit import _outer, confint_lm, summary_lm
    from .pt import qt
    if x.family is not None:
        raise NotImplementedError("confint of a glm lmList (profile likelihood) not implemented")
    fits = list(x.fits.values())
    if not fits:
        return LmListConfint(np.zeros((0, 0, 0)), ([], [], []))
    if fits[0] is None:
        raise ValueError("no applicable method for 'confint' applied to an object of class "
                         "\"NULL\"")
    tmpl, rn, cn = confint_lm(fits[0], level)
    val = np.full((len(rn), 2, len(fits)), NA_REAL)
    if pool:
        sd = pooledSD(x)
        a = (1 - level) / 2
        q = np.array([qt(p, sd.df) for p in (a, 1 - a)])
        if np.any(np.isnan(q)):
            warnings.warn("NaNs produced")
        fac = float(sd) * q
        for i, f in enumerate(fits):
            if f is None:
                continue
            S = summary_lm(f)
            R, piv = S["cov.unscaled"]
            d = dict(zip(piv, np.diag(R)))
            cf = np.array([f.coefficients.get(k, NA_REAL) for k in rn])
            dd = np.array([d.get(k, NA_REAL) for k in rn])
            with np.errstate(invalid="ignore"):
                val[:, :, i] = cf[:, None] + _outer(np.sqrt(dd), fac)
    else:
        for i, f in enumerate(fits):
            if f is None:
                continue
            ci, cr, _ = confint_lm(f, level)
            if ci.shape == (len(rn), 2):
                val[:, :, i] = ci                         # by position, as R
            else:
                if any(k not in rn for k in cr):
                    raise ValueError("subscript out of bounds")
                val[[rn.index(k) for k in cr], :, i] = ci
    return LmListConfint(np.transpose(val, (2, 1, 0)), (list(x.fits), cn, rn))
