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
from .lmfit import LmFit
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
    cols = {k: np.full(len(x.fits), np.nan) for k in allnames}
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
    """format.default of a double vector with NA (nan here = R's NA): formatReal of
    the non-NA values, NA as "NA" (width at least 2)."""
    from .rformat import encodeReal, formatReal
    ok = ~np.isnan(v)
    w, d, e = formatReal(v[ok], digits) if ok.any() else (0, 0, 0)
    if not ok.all():
        w = max(w, 2)
    return [encodeReal(float(a), w, d, e) if o else "NA".rjust(w) for a, o in zip(v, ok)]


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
