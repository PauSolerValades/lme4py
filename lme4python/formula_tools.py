"""Formula tools lme4 2.0-6 exports (Track Z2): ``findbars``, ``nobars``,
``subbars``, ``expandDoubleVerts`` (reformulas 0.4.4 R/utils.R, R/nobars.R, which
lme4 re-exports), ``reOnly`` (lme4's ``lme4_reOnly`` = ``my_reOnly`` in
R/predict.R), ``factorize`` (lme4 R/utilities.R) and ``isNested`` (reformulas).

Formulas are strings (D2) and results are R's ``deparse1()`` of the R result
(one line; DESIGN Z2-2). ``findbars`` returns a list of deparsed terms, or None
for R's NULL. A string without a top-level ``~`` is a formula *term* (R:
``quote(...)``). lme4's one-time "has moved to the reformulas package" warning
is not issued (no such package in Python; DESIGN Z2-2).
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .rformula import Call, Num, Sym, _call, deparse, parse, terms_formula

LME4_SPECIALS = ("us", "diag", "cs", "ar1")          # lme4 2.0-6 R/utilities.R:1


def _ast(f):
    return parse(f) if isinstance(f, str) else f


def _dep(e) -> str:
    return "NULL" if e is None else deparse(e)


def _is_formula(e) -> bool:
    return isinstance(e, Call) and e.fn == "~"


def _head(e):
    return e.fn if isinstance(e, Call) else None


def _any_head(e, fn: str) -> bool:
    """reformulas anySpecial(e, fn): ``fn`` is the head of some call in ``e``."""
    if not isinstance(e, Call) or not e.args:
        return False
    if e.fn == fn:
        return True
    return any(_any_head(a, fn) for _, a in e.args)


def _in_form(e, fn: str) -> bool:
    """inForm(f, quote(fn)) for an operator name."""
    return _any_head(e, fn) or (isinstance(e, Call) and not e.args and e.fn == fn)


def _plus(x, y):
    return _call("+", x, y)


def _sum_terms(terms: list):
    """reformulas sumTerms: Reduce(`+`, terms); NULL for an empty list."""
    out = None
    for t in terms:
        out = t if out is None else _plus(out, t)
    return out


def _expand_double_vert(term) -> list:
    """reformulas expandDoubleVert: ``(x || g)`` -> ``(1 | g)``, ``(0 + x | g)``."""
    tt = terms_formula(_call("~", term.arg(0)))
    new = [_plus(Num(0.), parse(lab)) for lab in tt.term_labels]
    if tt.intercept:
        new = [Num(1.)] + new
    return [_call("(", _call("|", t, term.arg(1))) for t in new]


def _expand_grp_var(f) -> list:
    """reformulas expandGrpVar: ``a/b`` -> ``b:a``, ``a``; ``a*b`` -> a, b, a:b."""
    tl = terms_formula(_call("~", f)).term_labels
    if _in_form(f, "/"):
        tl = [":".join(reversed(t.split(":"))) for t in tl][::-1]
    return [parse(t) for t in tl]


def _esfun(x) -> list:
    if not isinstance(x, Call) or not _any_head(x, "|"):
        return [x]
    if len(x.args) == 1:                              # e.g. diag(x | a/b)
        return [Call(x.fn, ((x.args[0][0], e),)) for e in _esfun(x.arg(0))]
    if len(x.args) == 2 and x.fn == "|":
        return [_call("|", x.arg(0), g) for g in _expand_grp_var(x.arg(1))]
    return [x]


def findbars_x(term, specials=(), default_special: str | None = "us", target: str = "|",
               expand_doublevert_method: str = "diag_special") -> list:
    """reformulas findbars_x on the AST; returns a list of term ASTs ([] = NULL)."""
    if expand_doublevert_method not in ("diag_special", "split"):
        raise ValueError("'arg' should be one of \"diag_special\", \"split\"")
    if _is_formula(term) and len(term.args) == 2:
        term = _call("~", term.arg(1))                # RHSForm(term, as.form = TRUE)

    def has_bars(t) -> bool:
        return _head(t.arg(0)) in ("|", "||")

    def fbx(t) -> list:
        if not isinstance(t, Call):
            return []
        if t.fn in specials and (t.fn == "s" or target != "|" or has_bars(t)):
            return [t]
        if t.fn == target:
            return [t if default_special is None else _call(default_special, t)]
        if t.fn == "||":
            if expand_doublevert_method == "diag_special":
                return [_call("diag", _call("|", t.arg(0), t.arg(1)))]
            return [b for e in _expand_double_vert(t) for b in fbx(e)]
        if t.fn == "(":
            return fbx(t.arg(0))
        if len(t.args) == 1:
            return fbx(t.arg(0))
        if len(t.args) == 0:
            raise ValueError("subscript out of bounds")         # term[[2]] of f()
        return fbx(t.arg(0)) + fbx(t.arg(1))

    return [e for x in fbx(term) for e in _esfun(x)]


def findbars(term) -> list[str] | None:
    """``findbars(term)``: the random-effects terms (``x | g``), ``||`` split and
    ``a/b`` expanded; None when there are none (R's NULL)."""
    bars = findbars_x(_ast(term), default_special=None, expand_doublevert_method="split")
    return [deparse(b) for b in bars] if bars else None


def _nobars_(term):
    from .rformula import nobars_
    return nobars_(term)


def nobars(term) -> str:
    """``nobars(term)``: the formula without its random-effects terms
    (``y ~ (1 | g)`` -> ``y ~ 1``; a term with only bars -> ``1``)."""
    t = _ast(term)
    nb = _nobars_(t)
    if _is_formula(t) and len(t.args) == 2 and isinstance(nb, Sym):
        nb = _call("~", nb, Num(1.))                  # reformulate("1", response = )
    if nb is None:
        nb = _call("~", Num(1.)) if _is_formula(t) else Num(1.)
    return deparse(nb)


def _subbars(term):
    if not isinstance(term, Call):
        return term
    if term.fn in ("|", "||"):
        term = Call("+", term.args[:2])
    return Call(term.fn, tuple((n, _subbars(a)) for n, a in term.args))


def subbars(term) -> str:
    """``subbars(term)``: ``|`` and ``||`` replaced by ``+``."""
    return deparse(_subbars(_ast(term)))


def _expand_double_verts(term):
    """reformulas expandDoubleVerts (the paste/parse version)."""
    if not isinstance(term, Call):
        return term
    args = list(term.args)

    def at(k, v):
        args[k] = (args[k][0], v)

    if term.fn == "(":
        at(0, _expand_double_verts(args[0][1]))
    if term.fn == "||":
        tt = terms_formula(_call("~", term.arg(0)))
        new = ["0+" + lab for lab in tt.term_labels]
        if tt.intercept:
            new = ["1"] + new
        g = deparse(term.arg(1))
        return parse("~(" + ")+(".join(f"{t}|{g}" for t in new) + ")").arg(0)
    if not args:
        raise ValueError("subscript out of bounds")
    at(0, _expand_double_verts(args[0][1]))
    if len(args) == 2:
        at(1, _expand_double_verts(args[1][1]))
    return Call(term.fn, tuple(args))


def expandDoubleVerts(term) -> str:
    """``expandDoubleVerts(term)``: ``(x || g)`` -> ``((1 | g) + (0 + x | g))``."""
    return deparse(_expand_double_verts(_ast(term)))


def reOnly(f, response: bool = False, bracket: bool = True) -> str:
    """lme4 ``reOnly(f, response, bracket)`` (= ``lme4_reOnly``): the formula of
    the random-effects terms, each in parentheses, lme4's covariance specials kept
    (``~(1 | g) + (diag(x | h))``); ``response=True`` keeps the left-hand side.
    lme4's ``doublevert_split`` cannot be passed (R: "formal argument matched by
    multiple actual arguments"); ``||`` is split (lme4.doublevert.default)."""
    t = _ast(f)
    if not bracket:
        raise NotImplementedError("reOnly(bracket = FALSE) not implemented (R sums the "
                                  "formula's own components)")
    fb = findbars_x(t, expand_doublevert_method="split", specials=LME4_SPECIALS,
                    default_special=None)
    s = _sum_terms([_call("(", b) for b in fb])
    rhs = Sym("NULL") if s is None else s
    if response and _is_formula(t) and len(t.args) == 2:
        return deparse(_call("~", t.arg(0), rhs))
    return deparse(_call("~", rhs))


def _all_vars(e, out: list) -> list:
    if isinstance(e, Sym):
        if e.name not in out:
            out.append(e.name)
    elif isinstance(e, Call):
        for _, a in e.args:
            _all_vars(a, out)
    return out


def factorize(x, frloc: Mapping[str, Any], char_only: bool = False) -> dict:
    """lme4 ``factorize(x, frloc, char.only)``: each variable of the formula's
    right-hand side that is a column of ``frloc`` becomes a factor (``RFactor``;
    with ``char_only`` only character columns). Other columns are kept as given."""
    from .rformula import RFactor, data_column, r_factor
    t = _ast(x)
    rhs = t.args[-1][1] if isinstance(t, Call) and t.args else t     # RHSForm(x)
    out = dict(frloc)
    for v in _all_vars(rhs, []):
        if v in out and out[v] is not None:
            cur = data_column(out, v)
            if isinstance(cur, RFactor):
                out[v] = cur
            elif not char_only or np.asarray(cur).dtype.kind in "UO":
                out[v] = r_factor(cur)
    return out


def isNested(f1, f2) -> bool:
    """``isNested(f1, f2)``: is every level of ``f1`` seen with exactly one level of ``f2``?"""
    from .rformula import RFactor, data_column, r_factor

    def codes(f):
        v = data_column({"f": f}, "f")
        return (v if isinstance(v, RFactor) else r_factor(v)).codes

    c1, c2 = codes(f1), codes(f2)
    if len(c1) != len(c2):
        raise ValueError("length(f1) == length(f2) is not TRUE")
    if (c1 < 0).any() or (c2 < 0).any():
        raise NotImplementedError("isNested with NA values not implemented")
    pairs = np.unique(np.stack([c1, c2]), axis=1)    # distinct (f1, f2) level pairs
    return bool(np.all(np.bincount(pairs[0]) <= 1))
