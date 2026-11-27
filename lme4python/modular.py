"""Model construction for lmer, ported from R (lme4 2.0-6, reformulas 0.4.4).

Builds what R's ``lFormula()`` returns and the arrays R's ``mkLmerDevfun()``
hands to the C++ core (``merPredD$new`` / ``lmerResp$new``). Formula subset
(DESIGN D2; docs/tracks/TRACK_F_NOTES.md): ``y ~ [1 +] a + f + ... + (lhs | g) + ...``
with numeric or factor (character) fixed terms; random terms ``(lhs | g)`` and
``(lhs || g)`` where lhs is ``1``, ``0`` and numeric or factor names or numeric
transforms (``log(x + 1)``, ``I(x^2)``, Track J) joined by ``+``, and
g is a name, ``g1:g2...`` or ``g1/g2...``. Everything else raises
``NotImplementedError`` naming the feature.

Sources (line numbers: lme4 2.0-6 tarball, reformulas 0.4.4 tarball):
  lme4/R/modular.R      mkFormula, lFormula, mkLmerDevfun, chkRank.drop.cols,
                        checkScaleX, checkNlevels, checkZdims
  lme4/R/covariance.R   upReTrms, Covariance.us methods
  lme4/R/AllClass.R     merPredD / lmResp / lmerResp ``initialize``
  lme4/R/utilities.R    mkRespMod
  reformulas/R/mkReTrms.R  mkReTrms, mkBlist, makeFac, %i%
  reformulas/R/utils.R     expandDoubleVerts, findbars_x, expandGrpVar
  R 4.5.3 src/appl/dqrdc2.f  (rank of X)
Notes, findings and DESIGN choices: docs/tracks/TRACK_B_NOTES.md, TRACK_F_NOTES.md.
"""
from __future__ import annotations

import math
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
class Factor:
    """R ``factor``: ``levels`` (labels, R's order) and 0-based ``codes``."""
    levels: np.ndarray
    codes: np.ndarray


@dataclass
class ReTrms:
    """Subset of R's ``reTrms`` (mkReTrms + upReTrms) used downstream."""
    Zt: CSC
    Lambdat: CSC        # x holds placeholders (= Lind); the core sets theta via Lind
    Lind: np.ndarray    # int32, 1-based as in R
    theta: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    # R named list, one entry per term in R's term order; names may repeat
    # (``(x||g)``), so a list of (grouping name, column names) (Track F, DESIGN F2)
    cnms: list[tuple[str, list[str]]]
    flist: dict[str, Factor]    # grouping factors, repeated ones once (R's flist)
    nl: list[int]               # levels per term
    term_names: list[str]       # names(Ztlist), e.g. "Days | Subject" (checkZdims)


@dataclass
class LFormula:
    """R ``lFormula()`` result. ``y`` is ``model.response(fr)`` (no model frame);
    it keeps R's type: an integer column stays integer (it decides R's mean())."""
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



# ---- formula (DESIGN D2: R formula string, parsed by us; Track F notes F1) -----

_NAME = r"[A-Za-z.][A-Za-z0-9._]*"
_SUPPORTED = ("supported: `y ~ [1 +] a + f + ... + (lhs | g) + (lhs || g) + ...` with plain "
              "column names, lhs of 1/0/names/numeric transforms joined by +, g a name, g1:g2 or g1/g2")


@dataclass
class Bar:
    """One random-effects term ``(lhs | g)`` after ``||`` and ``/`` expansion."""
    intercept: bool
    vars: list[str]
    group: list[str]        # > 1 name: interaction g1:g2:... (reformulas %i%)

    @property
    def gname(self) -> str:               # reformulas barnames(): deparse(x[[3]])
        return ":".join(self.group)

    @property
    def name(self) -> str:                # mkReTrms term.names: deparse1(bar)
        lhs = (["1"] if self.intercept and not self.vars else []) + \
              (["0"] if not self.intercept else []) + self.vars
        return f"{' + '.join(lhs)} | {self.gname}"


@dataclass
class Formula:
    response: str
    fixed: list[str]        # fixed-effects terms (intercept always present)
    bars: list[Bar]


def _split_top(s: str, sep: str = "+") -> list[str]:
    """Split ``s`` on ``sep`` outside parentheses."""
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += (ch == "(") - (ch == ")")
        if depth < 0:
            raise ValueError(f"unbalanced parentheses in {s!r}")
        if ch == sep and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if depth != 0:
        raise ValueError(f"unbalanced parentheses in {s!r}")
    return out + [cur.strip()]


def _feature(term: str) -> str:
    """Name of the missing feature an unsupported term uses."""
    if re.search(r"\b(us|diag|cs|ar1|hom)\s*\(", term):
        return "covariance-structure specials (us/diag/cs/ar1)"
    if re.search(rf"{_NAME}\s*\(", term):
        return "function calls / transformations in formulas"
    if re.fullmatch(r"0|-\s*1|.*-.*", term):
        return "removing the intercept (0, -1) / term subtraction"
    if re.search(r"[*:/^%]", term):
        return "interaction / nesting operators"
    return "this formula term"


# ---- numeric transforms in random-effects terms (Track J) ----------------------
# A random-term variable may be a call such as log(Days + 1) or I(Days^2): R's
# model.frame evaluates it and names the column deparse(call). Supported: names,
# numbers, + - * / ^, unary -/+, parentheses, and the calls below (elementwise,
# libm through Python's math, as R calls libm). Stateful transforms (poly, scale,
# ns: R's predvars) are not.
_FUNS = {"I": None, "log": math.log, "exp": math.exp, "sqrt": math.sqrt, "abs": abs,
         "log10": math.log10, "log2": math.log2, "log1p": math.log1p, "expm1": math.expm1}
_TOKEN = re.compile(r"\s*(?:(?P<num>(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?L?)"
                    rf"|(?P<name>{_NAME})|(?P<op>[-+*/^(),]))")


def _parse_expr(text: str, formula: str = ""):
    """R expression -> AST: ("num", v, is_int) | ("name", s) | ("call", f, [args])
    | ("op", o, l, r) | ("neg", o, x) | ("paren", x). R precedence: ^ (right,
    exponent may be unary) > unary -/+ > * / > + -."""
    toks, pos = [], 0
    while pos < len(text.rstrip()):
        m = _TOKEN.match(text, pos)
        if not m:
            raise NotImplementedError(f"expression `{text}` in a random-effects term not "
                                      f"implemented (at {text[pos:]!r}); got {formula!r}")
        toks.append((m.lastgroup, m.group(m.lastgroup)))
        pos = m.end()
    k = [0]

    def peek():
        return toks[k[0]] if k[0] < len(toks) else (None, None)

    def take(v=None):
        t = peek()
        if t[0] is None or (v is not None and t[1] != v):
            raise ValueError(f"cannot parse `{text}` in {formula!r}")
        k[0] += 1
        return t

    def expr():
        x = term()
        while peek()[1] in ("+", "-"):
            x = ("op", take()[1], x, term())
        return x

    def term():
        x = unary()
        while peek()[1] in ("*", "/"):
            x = ("op", take()[1], x, unary())
        return x

    def unary():
        if peek()[1] in ("-", "+"):
            return ("neg", take()[1], unary())
        return power()

    def power():
        x = atom()
        if peek()[1] == "^":
            take()
            x = ("op", "^", x, unary())
        return x

    def atom():
        kind, v = take()
        if kind == "num":
            return ("num", float(v.rstrip("L")), v.endswith("L"))
        if kind == "name":
            if peek()[1] != "(":
                return ("name", v)
            if v not in _FUNS:
                raise NotImplementedError(f"function `{v}()` in a random-effects term not "
                                          f"implemented (supported: {', '.join(_FUNS)}); got {formula!r}")
            take("(")
            args = [expr()]
            while peek()[1] == ",":
                take()
                args.append(expr())
            take(")")
            if len(args) != 1:
                raise NotImplementedError(f"`{v}()` with {len(args)} arguments not implemented; "
                                          f"got {formula!r}")
            return ("call", v, args)
        if v == "(":
            x = expr()
            take(")")
            return ("paren", x)
        raise ValueError(f"cannot parse `{text}` in {formula!r}")

    out = expr()
    if k[0] != len(toks):
        raise ValueError(f"cannot parse `{text}` in {formula!r}")
    return out


def _r_num(v: float, is_int: bool = False) -> str:
    """deparse() of a numeric constant: 15 significant digits, fixed notation
    unless scientific is narrower (R formatReal, scipen = 0)."""
    if is_int:
        return f"{int(v)}L"
    if v == 0:
        return "0"
    mant, e = f"{abs(v):.14e}".split("e")
    nsig, kp = len(mant.replace(".", "").rstrip("0")), int(e)
    neg = v < 0
    rgt = max(0, nsig - kp - 1)
    fixed = neg + (kp + 1 if kp >= 0 else 1) + (rgt + 1 if rgt else 0)
    sci = neg + (nsig + 1 if nsig > 1 else 1) + (5 if abs(kp) >= 100 else 4)
    if fixed <= sci:
        return f"{v:.{rgt}f}"
    return f"{v:.{nsig - 1}e}".replace("e+0", "e+").replace("e-0", "e-") if abs(kp) >= 100 \
        else f"{v:.{nsig - 1}e}"


def _deparse(a) -> str:
    """R deparse(): spaces around + - *, none around / ^ (R 4.5.3, checked)."""
    t = a[0]
    if t == "num":
        return _r_num(a[1], a[2])
    if t == "name":
        return a[1]
    if t == "call":
        return f"{a[1]}({', '.join(_deparse(x) for x in a[2])})"
    if t == "paren":
        return f"({_deparse(a[1])})"
    if t == "neg":
        return a[1] + _deparse(a[2])
    sep = a[1] if a[1] in "/^" else f" {a[1]} "
    return _deparse(a[2]) + sep + _deparse(a[3])


def _all_vars(text: str) -> list[str]:
    """R all.vars() of a random-term variable (a name or a parsed call)."""
    if re.fullmatch(_NAME, text):
        return [text]
    out: list[str] = []

    def walk(a):
        if a[0] == "name" and a[1] not in out:
            out.append(a[1])
        for x in a[2:] if a[0] in ("op", "neg") else a[1:] if a[0] == "paren" else \
                a[2] if a[0] == "call" else ():
            if isinstance(x, tuple):
                walk(x)
    walk(_parse_expr(text))
    return out


def _r_pow(x: float, y: float) -> float:
    """R_POW (arithmetic.c): x^2 is x*x; 1^y and x^0 are 1; else libm pow."""
    if x == 1.0 or y == 0.0:
        return 1.0
    if math.isnan(x) or math.isnan(y):
        return x + y
    if y == 2.0:
        return x * x
    try:
        return math.pow(x, y)
    except (ValueError, OverflowError):
        with np.errstate(all="ignore"):
            return float(np.power(x, y))      # NaN / Inf as R


def _eval_expr(a, cols: Mapping[str, np.ndarray]) -> np.ndarray:
    t = a[0]
    if t == "num":
        return np.float64(a[1])
    if t == "name":
        v = cols[a[1]]
        if _is_factor(v):
            raise NotImplementedError(f"non-numeric '{a[1]}' inside a transformed random-effects variable")
        return v.astype(np.float64)
    if t == "paren":
        return _eval_expr(a[1], cols)
    if t == "neg":
        x = _eval_expr(a[2], cols)
        return -x if a[1] == "-" else x
    if t == "call":
        x = _eval_expr(a[2][0], cols)
        f = _FUNS[a[1]]
        if f is None:
            return x
        def one(v):
            try:
                return float(f(v))
            except (ValueError, OverflowError):     # R: -Inf / NaN / Inf, not an error
                with np.errstate(all="ignore"):
                    return float(getattr(np, a[1])(v))
        return np.array([one(v) for v in np.broadcast_to(x, np.shape(x)).ravel()]).reshape(np.shape(x))
    l, r = _eval_expr(a[2], cols), _eval_expr(a[3], cols)
    with np.errstate(all="ignore"):           # IEEE as R: x/0 = Inf
        if a[1] == "+":
            return l + r
        if a[1] == "-":
            return l - r
        if a[1] == "*":
            return l * r
        if a[1] == "/":
            return l / r
    lb, rb = np.broadcast_arrays(l, r)
    return np.array([_r_pow(float(u), float(v)) for u, v in zip(lb.ravel(), rb.ravel())]).reshape(lb.shape)


def _re_column(text: str, cols: Mapping[str, np.ndarray], n: int) -> np.ndarray:
    """Model-frame column of a random-term variable: the data column, or the
    evaluated transform (float64, length n)."""
    if re.fullmatch(_NAME, text):
        return cols[text]
    v = np.broadcast_to(_eval_expr(_parse_expr(text), cols), (n,)).astype(np.float64)
    if np.isnan(v).any():
        raise NotImplementedError(f"missing values from `{text}` (R's na.action) not implemented")
    return v


def _bars(inner: str, formula: str) -> list[Bar]:
    """``x | g`` / ``x || g`` (text inside the parentheses) -> expanded bars
    (reformulas expandDoubleVerts, then findbars_x + expandGrpVar)."""
    inner = inner.strip()
    while inner.startswith("(") and inner.endswith(")") and _balanced(inner[1:-1]):
        inner = inner[1:-1].strip()                     # ((x | g)): findbars_x unwraps
    double = "||" in inner
    lhs, _, g = inner.partition("||" if double else "|")
    if "|" in g:
        raise NotImplementedError(f"nested bars not implemented; {_SUPPORTED}; got {formula!r}")
    pieces = _split_top(lhs)
    intercept = "0" not in pieces
    vars_: list[str] = []
    for t in pieces:
        if t in ("0", "1"):
            continue
        if re.fullmatch(rf"{_NAME}\s*\(.*\)", t, re.S):     # numeric transform, e.g. log(x + 1)
            t = _deparse(_parse_expr(t, formula))
        elif not re.fullmatch(_NAME, t):
            raise NotImplementedError(f"{_feature(t)} in random-effects term `{inner.strip()}` "
                                      f"not implemented; {_SUPPORTED}; got {formula!r}")
        if t not in vars_:
            vars_.append(t)
    g = g.strip()
    if re.fullmatch(rf"{_NAME}(\s*/\s*{_NAME})+", g):
        # expandGrpVar: a/b/c -> terms a, a:b, a:b:c; each reversed, list reversed
        parts = [s.strip() for s in g.split("/")]
        groups = [parts[:k][::-1] for k in range(len(parts), 0, -1)]
    elif re.fullmatch(rf"{_NAME}(\s*:\s*{_NAME})*", g):
        groups = [[s.strip() for s in g.split(":")]]
    else:
        raise NotImplementedError(f"grouping-factor expression `{g}` not implemented "
                                  f"(only g, g1:g2, g1/g2); got {formula!r}")
    if double:   # expandDoubleVerts: (1 | g) + (0 + x1 | g) + ...
        lhss = ([(True, [])] if intercept else []) + [(False, [v]) for v in vars_]
    else:
        lhss = [(intercept, vars_)]
    return [Bar(i, v, grp) for i, v in lhss for grp in groups]


def parse_formula(formula: str) -> Formula:
    """``"y ~ x + (z | g)"`` -> :class:`Formula`."""
    lhs, tilde, rhs = formula.partition("~")
    if not tilde or not lhs.strip():
        raise NotImplementedError(f"one-sided formulas (no response) not implemented; got {formula!r}")
    response = lhs.strip()
    if not re.fullmatch(_NAME, response):
        raise NotImplementedError(f"response `{response}`: {_feature(response)} not implemented; "
                                  f"got {formula!r}")
    fixed: list[str] = []
    bars: list[Bar] = []
    for t in _split_top(rhs):
        if not t:
            raise ValueError(f"invalid formula {formula!r}")
        if t.startswith("(") and t.endswith(")") and _balanced(t[1:-1]) and "|" in t:
            bars += _bars(t[1:-1], formula)
        elif t == "1":
            pass
        elif re.fullmatch(_NAME, t):
            if t not in fixed:            # terms(): repeated terms once
                fixed.append(t)
        else:
            raise NotImplementedError(f"{_feature(t)} (term `{t}`) not implemented; "
                                      f"{_SUPPORTED}; got {formula!r}")
    if not bars:
        # R: reformulas::mkReTrms stop() (an error in R too, not a missing feature)
        raise ValueError("No random effects terms specified in formula")
    return Formula(response, fixed, bars)


def _balanced(s: str) -> bool:
    """True if ``s`` has no ')' closing a '(' opened before it (``(a)+(b)`` -> False)."""
    depth = 0
    for ch in s:
        depth += (ch == "(") - (ch == ")")
        if depth < 0:
            return False
    return depth == 0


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


def _is_factor(a: np.ndarray) -> bool:
    """R: character -> factor in model.frame/model.matrix; numeric stays numeric."""
    if a.dtype.kind == "b":
        # R codes a logical covariate like a factor ("xTRUE"); not ported
        raise NotImplementedError("logical (bool) columns not implemented")
    return a.dtype.kind not in "iuf"


def _label(v) -> str:
    """as.character() of a level: numbers with 15 significant digits, as R."""
    return v if isinstance(v, str) else format(float(v), ".15g")


def makeFac(a: np.ndarray) -> Factor:
    """reformulas makeFac / R factor(): levels sorted. DESIGN D9 B2: code-point
    order (R's under LC_COLLATE=C); numbers sort numerically, as in R."""
    levels, codes = np.unique(a, return_inverse=True)
    return Factor(np.array([_label(v) for v in levels], dtype=object), codes.ravel())


def _interaction(f1: Factor, f2: Factor) -> Factor:
    """reformulas ``f1 %i% f2`` (fix.order=TRUE): observed combinations, levels
    ordered by (level of f1, level of f2); then factor(, exclude=NA) keeps them."""
    n2 = len(f2.levels)
    u, codes = np.unique(f1.codes * n2 + f2.codes, return_inverse=True)
    labels = [f"{f1.levels[k // n2]}:{f2.levels[k % n2]}" for k in u]
    return Factor(np.array(labels, dtype=object), codes.ravel())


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


def mkBlist(bar: Bar, cols: Mapping[str, np.ndarray], n: int) -> dict:
    """reformulas mkBlist for one bar: grouping factor, term's Zt block (rows
    level*nc + column, Matrix KhatriRao(fac2sparse(ff), t(mm))), nl, cnms."""
    ff = makeFac(cols[bar.group[0]])
    for g in bar.group[1:]:
        ff = _interaction(ff, makeFac(cols[g]))
    mmcols, cnms = [], []
    if bar.intercept:
        mmcols.append(np.ones(n)); cnms.append("(Intercept)")
    full = not bar.intercept       # model.matrix(~ 0 + ...): the first factor gets every level
    for v in bar.vars:                                  # model.matrix(~ lhs, fr)
        a = _re_column(v, cols, n)
        if _is_factor(a):                               # contr.treatment, names f<level>
            f = makeFac(a)
            if len(f.levels) < 2:
                raise ValueError("contrasts can be applied only to factors with 2 or more levels")
            for k in range(0 if full else 1, len(f.levels)):
                mmcols.append((f.codes == k).astype(np.float64)); cnms.append(f"{v}{f.levels[k]}")
            full = False
        else:
            mmcols.append(a.astype(np.float64)); cnms.append(v)
    if not mmcols:
        raise ValueError(f"random-effects term ({bar.name}) has no columns")
    return {"ff": ff, "mm": np.column_stack(mmcols), "nl": len(ff.levels), "cnms": cnms}


def mkReTrms(bars: list[Bar], cols: Mapping[str, np.ndarray], n: int) -> ReTrms:
    """reformulas::mkReTrms(calc.lambdat=FALSE) + lme4 upReTrms, all terms
    Covariance.us (the default special)."""
    blist = [mkBlist(b, cols, n) for b in bars]
    nl = [b["nl"] for b in blist]
    ord_ = list(range(len(blist)))
    if np.any(np.diff(nl) > 0):        # rev(order(nl)): stable ascending, reversed
        ord_ = list(np.argsort(nl, kind="stable")[::-1])
    blist = [blist[k] for k in ord_]
    bars = [bars[k] for k in ord_]
    nl = [nl[k] for k in ord_]
    # Zt <- do.call(rbind, Ztlist); drop0(Zt): exact zeros not stored
    xs, rs, off = [], [], 0
    for b in blist:
        mm = b["mm"]
        nc = mm.shape[1]
        xs.append(mm)
        rs.append(off + b["ff"].codes[:, None] * nc + np.arange(nc))
        off += b["nl"] * nc
    x = np.column_stack(xs) if len(xs) > 1 else xs[0]
    r = np.column_stack(rs) if len(rs) > 1 else rs[0]
    keep = x != 0
    Zt = CSC(x[keep].astype(np.float64), r[keep].astype(np.int32),
             np.r_[0, np.cumsum(keep.sum(1))].astype(np.int32), (off, n))
    # upReTrms: Covariance.us(nc) per term
    R_dp, R_i, R_x, theta, lower = [], [], [], [], []
    roff = thoff = 0
    for b, nli in zip(blist, nl):
        nc = len(b["cnms"])
        thIdx = _us_theta_index(nc)
        th = np.zeros(nc * (nc + 1) // 2)
        th[_us_diag(nc)] = 1.0
        lo = np.full(th.size, -np.inf)
        lo[_us_diag(nc)] = 0.0
        Li = np.concatenate([np.arange(m) for m in range(1, nc + 1)])   # getLambdat.i
        for lev in range(nli):
            R_dp.append(np.arange(1, nc + 1))                            # getLambdat.dp
            R_i.append(roff + lev * nc + Li)
            R_x.append(thoff + thIdx)
        roff += nli * nc
        thoff += th.size
        theta.append(th); lower.append(lo)
    Lind = np.concatenate(R_x).astype(np.int32)
    Lambdat = CSC(Lind.astype(np.float64), np.concatenate(R_i).astype(np.int32),
                  np.r_[0, np.cumsum(np.concatenate(R_dp))].astype(np.int32), (roff, roff))
    flist: dict[str, Factor] = {}
    for bar, b in zip(bars, blist):
        flist.setdefault(bar.gname, b["ff"])            # repeated factors once
    theta, lower = np.concatenate(theta), np.concatenate(lower)
    return ReTrms(Zt, Lambdat, Lind, theta, lower, np.full(theta.size, np.inf),
                  [(bar.gname, b["cnms"]) for bar, b in zip(bars, blist)], flist, nl,
                  [bar.name for bar in bars])


# ---- rank of X: R's LINPACK dqrdc2 (chkRank.drop.cols: qr(X, tol=1e-7, LAPACK=FALSE))

def dqrdc2_rank(X: np.ndarray, tol: float = 1e-7) -> int:
    """Rank as R's dqrdc2.f (Householder QR with limited column pivoting).
    shortcut: numpy norm/dot instead of reference BLAS dnrm2/ddot (different
    rounding); a column whose norm ratio is within rounding of tol may decide
    differently from R. Port the BLAS kernels if such a case appears."""
    x = np.array(X, dtype=np.float64, order="F")
    n, p = x.shape
    qraux = np.array([np.linalg.norm(x[:, j]) for j in range(p)]) if n > 0 else np.zeros(p)
    work1 = qraux.copy()
    work2 = np.where(qraux == 0.0, 1.0, qraux)
    k = p + 1                                  # 1-based, as in Fortran
    for l in range(1, min(n, p) + 1):
        c = l - 1
        while not (l >= k or qraux[c] >= work2[c] * tol):
            for a in (qraux, work1, work2):    # move column l to the end
                a[c:] = np.r_[a[c + 1:], a[c]]
            x[:, c:] = np.column_stack([x[:, c + 1:], x[:, c]])
            k -= 1
        if l != n:
            nrmxl = np.linalg.norm(x[c:, c])
            if nrmxl != 0.0:
                if x[c, c] != 0.0:
                    nrmxl = math.copysign(nrmxl, x[c, c])
                x[c:, c] *= 1.0 / nrmxl
                x[c, c] = 1.0 + x[c, c]
                for j in range(c + 1, p):
                    t = -np.dot(x[c:, c], x[c:, j]) / x[c, c]
                    x[c:, j] += t * x[c:, c]
                    if qraux[j] != 0.0:
                        tt = max(1.0 - (abs(x[c, j]) / qraux[j]) ** 2, 0.0)
                        if abs(tt) >= 1e-6:
                            qraux[j] = qraux[j] * math.sqrt(tt)
                        else:
                            qraux[j] = np.linalg.norm(x[c + 1:, j])
                            work1[j] = qraux[j]
                qraux[c] = x[c, c]
                x[c, c] = -nrmxl
    return min(k - 1, n)


# ---- lFormula -----------------------------------------------------------------

def _model_matrix(fixed: list[str], cols: Mapping[str, np.ndarray], n: int):
    """model.matrix(fixedform, fr) with an intercept, default contrasts
    (contr.treatment): factor f -> columns f<level> for levels 2..k."""
    mats, names = [np.ones(n)], ["(Intercept)"]
    for v in fixed:
        a = cols[v]
        if _is_factor(a):
            f = makeFac(a)
            if len(f.levels) < 2:
                raise ValueError("contrasts can be applied only to factors with 2 or more levels")
            for k in range(1, len(f.levels)):
                mats.append((f.codes == k).astype(np.float64)); names.append(f"{v}{f.levels[k]}")
        else:
            mats.append(a.astype(np.float64)); names.append(v)
    return np.asfortranarray(np.column_stack(mats)), names


def lFormula(formula: str, data: Mapping[str, Any], REML: bool = True) -> LFormula:
    """R ``lFormula(formula, data, REML)`` with default control and no
    subset/weights/offset/na.action/contrasts."""
    f = parse_formula(formula)
    names = list(dict.fromkeys([f.response] + f.fixed
                               + [v for b in f.bars for t in b.vars + b.group for v in _all_vars(t)]))
    cols = {k: _column(data, k) for k in names}
    lengths = {k: len(v) for k, v in cols.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"variable lengths differ: {lengths}")
    if any(_isna(v).any() for v in cols.values()):
        # R's default na.action = na.omit would drop those rows
        raise NotImplementedError("missing values (R's na.action) not implemented")
    n = lengths[f.response]
    if n == 0:
        raise ValueError("0 (non-NA) cases")
    y = cols[f.response]
    if y.dtype.kind not in "biuf":
        raise ValueError("response must be numeric")     # mkRespMod
    if y.dtype.kind == "b":
        y = y.astype(np.int64)                           # mkRespMod: as.integer(y)

    reTrms = mkReTrms(f.bars, cols, n)
    # checkNlevels (defaults: check.nlev.gtr.1 = check.nobs.vs.nlev = "stop")
    nlev = {k: len(v.levels) for k, v in reTrms.flist.items()}
    if any(v < 2 for v in nlev.values()):
        raise ValueError("grouping factors must have > 1 sampled level")
    if bad := [k for k, v in nlev.items() if v >= n]:
        raise ValueError("number of levels of each grouping factor must be < number of "
                         f"observations (problems: {', '.join(bad)})")
    # checkZdims (check.nobs.vs.nRE = "stop", allow.n = FALSE), per term
    for name, (_, cn), nli in zip(reTrms.term_names, reTrms.cnms, reTrms.nl):
        q = nli * len(cn)
        if n <= q:
            raise ValueError(f"number of observations (={n}) <= number of random effects (={q}) "
                             f"for term ({name}); the random-effects parameters and the residual "
                             "variance (or scale parameter) are probably unidentifiable")

    X, X_colnames = _model_matrix(f.fixed, cols, n)
    # chkRank.drop.cols: qr(X, tol = 1e-7, LAPACK = FALSE) rank < p => R drops columns
    if dqrdc2_rank(X, 1e-7) < X.shape[1]:
        raise NotImplementedError("rank-deficient fixed-effects model matrix (R drops columns) not implemented")
    # checkScaleX (check.scaleX = "warning"): non-0/1 columns, sd ratios and sd vs 1
    cont = [j for j in range(X.shape[1]) if not np.all(np.isin(X[:, j], (0.0, 1.0)))]
    sd = X[:, cont].std(axis=0, ddof=1)
    logcomp = np.abs(np.log(sd[:, None] / sd[None, :]))[np.tril_indices(len(sd), -1)]
    if np.any(np.r_[logcomp, np.abs(np.log(sd))] > np.log(1e3)):
        warnings.warn("Some predictor variables are on very different scales: consider rescaling. "
                      "\nYou may also use (g)lmerControl(autoscale = TRUE) to improve numerical stability.")
    return LFormula(X, X_colnames, y, reTrms, REML)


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
    rt = lf.reTrms
    pp = merPredD(lf.X, rt.Zt, rt.Lambdat, rt.Lind, rt.theta, n=lf.X.shape[0])
    # REMLpass <- if (REML) p else 0L: REML doubles as the rank of X (nmp = n - p),
    # Track D. mkLmerDevfun's start-value branch for all-(Intercept) terms needs
    # the C core (setTheta): driver.mkLmerDevfun (Track F).
    p = lf.X.shape[1]
    return pp, mkRespMod(lf.y, REML=p if lf.REML else 0)
