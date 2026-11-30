"""Model construction for lmer, ported from R (lme4 2.0-6, reformulas 0.4.4).

Builds what R's ``lFormula()`` returns and the arrays R's ``mkLmerDevfun()``
hands to the C++ core (``merPredD$new`` / ``lmerResp$new``). Formula subset
(DESIGN D2; docs/tracks/TRACK_F_NOTES.md): ``<lhs> ~ <fixed terms> + (lhs | g) + ...``;
the response and fixed part follow R's terms/model.matrix (rformula.py, Track I);
random terms ``(lhs | g)`` and covariance specials ``diag()``/``cs()``/``ar1()``/``us()``,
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

from .rformula import NaAction, RFactor, _take, data_column, fixed_part, r_factor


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
    # lme4 2.x (Track J): par (optimised; = theta when all terms are us) and the
    # per-term Covariance objects (R reTrms$par, reTrms$reCovs)
    par: np.ndarray = None
    reCovs: list = None


@dataclass
class LFormula:
    """R ``lFormula()`` result. ``y`` is ``model.response(fr)`` (no model frame);
    it keeps R's type: an integer column stays integer (it decides R's mean())."""
    X: np.ndarray       # Fortran order (pitfall 2)
    X_colnames: list[str]
    y: np.ndarray
    reTrms: ReTrms
    REML: bool
    offset: np.ndarray | None = None    # model.offset(fr) from offset() terms (Track I)
    # ---- Track K (WP-DATA): model.weights(fr), the frame's rows (rformula.FixedPart)
    weights: np.ndarray | None = None
    rows: np.ndarray | None = None      # 0-based data row of each observation
    row_names: list[str] | None = None  # row.names(fr)
    na_action: NaAction | None = None   # attr(fr, "na.action")
    X_scale: dict | None = None         # attr(X, "scaled:scale") (check.scaleX *rescale)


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
    special: str = "us"     # covariance structure: us (default), diag, cs, ar1 (Track J)
    hom: bool | None = None  # the special's hom= argument; None = the class default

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
    response: str           # text of the left-hand side
    fixed: list[str]        # text of the top-level non-bar `+` chunks (rformula parses the formula)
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


_STR = r"""(?:"[^"\\]*"|'[^'\\]*')"""


def _dummy_parse(text: str, formula: str = ""):
    """``dummy(f)``, ``dummy(f, "B")``, ``dummy(f, c("B", "C"))`` -> (R's deparse,
    factor name, levelsToKeep or None). Strings without escapes only."""
    m = re.fullmatch(rf"""dummy\s*\(\s*({_NAME})\s*(?:,\s*({_STR}|c\s*\(\s*{_STR}(?:\s*,\s*{_STR})*\s*\))\s*)?\)""",
                     text.strip())
    if not m:
        raise NotImplementedError(f"`{text}`: only dummy(f), dummy(f, \"level\") and dummy(f, "
                                  f"c(\"l1\", ...)) implemented; got {formula!r}")
    if m[2] is None:
        return f"dummy({m[1]})", m[1], None
    keep = [x[1:-1] for x in re.findall(_STR, m[2])]
    q = ", ".join(f'"{x}"' for x in keep)
    return f"dummy({m[1]}, {q if not m[2].startswith('c') else f'c({q})'})", m[1], keep


def _dummy_columns(text: str, cols: Mapping[str, np.ndarray]):
    """lme4 ``dummy(f, levelsToKeep)`` (lmer.R): indicator columns of as.factor(f)
    for levelsToKeep (default: all but the first level), in that order. Column
    names as model.matrix gives a matrix variable: the call alone for one column,
    else the call + level."""
    _, name, keep = _dummy_parse(text)
    f = makeFac(cols[name])
    levels = list(f.levels)
    if keep is None:
        keep = levels[1:]
    if not any(lv in keep for lv in levels):
        raise ValueError("at least some of the levels in f must also be present in levelsToKeep")
    if not all(k in levels for k in keep):
        raise ValueError("all of the levelsToKeep must be levels of f")
    mats = [(f.codes == levels.index(k)).astype(np.float64) for k in keep]
    return mats, [text] if len(keep) == 1 else [text + k for k in keep]


def _all_vars(text: str) -> list[str]:
    """R all.vars() of a random-term variable (a name or a parsed call)."""
    if re.fullmatch(_NAME, text):
        return [text]
    if text.startswith("dummy("):
        return [_dummy_parse(text)[1]]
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
        if re.match(r"dummy\s*\(", t):                  # lme4 dummy(f, levelsToKeep)
            t = _dummy_parse(t, formula)[0]
        elif re.fullmatch(rf"{_NAME}\s*\(.*\)", t, re.S):   # numeric transform, e.g. log(x + 1)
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


def _special_bars(special: str, inner: str, formula: str) -> list[Bar]:
    """lme4 2.x ``special(lhs | g[, hom = TRUE/FALSE])`` (findbars_x with
    lme4_specials, upReTrms getHom): the bar(s), each tagged with the special."""
    args = _split_top(inner, ",")
    hom = None
    for a in args[1:]:
        k, eq, v = (x.strip() for x in a.partition("="))
        if eq and k == "hom":
            if v not in ("TRUE", "FALSE"):
                raise ValueError("'hom' is not TRUE or FALSE in special call")
            hom = v == "TRUE"
        else:
            # R: upReTrms reads only spCall$hom; other arguments are silently ignored
            warnings.warn(f"argument `{a.strip()}` of {special}() ignored (as R does)")
    if "||" in args[0]:
        # R (split mode) expands the || first and loses the special: diag(x||g) is
        # fitted as us terms. Refuse rather than copy that surprise (Track J notes).
        raise NotImplementedError(f"`||` inside {special}() not implemented (R silently "
                                  f"drops the {special}() there); got {formula!r}")
    out = _bars(args[0], formula)
    for b in out:
        b.special, b.hom = special, hom
    return out


def parse_formula(formula: str) -> Formula:
    """``"y ~ x + (z | g)"`` -> :class:`Formula`. The response and the fixed-effects
    chunks are kept as text; ``rformula.fixed_part`` parses them (Track I)."""
    lhs, tilde, rhs = formula.partition("~")
    if not tilde or not lhs.strip():
        raise NotImplementedError(f"one-sided formulas (no response) not implemented; got {formula!r}")
    response = lhs.strip()
    fixed: list[str] = []
    bars: list[Bar] = []
    for t in _split_top(rhs):
        if not t:
            raise ValueError(f"invalid formula {formula!r}")
        u = t                             # (diag(x | g)), as update() writes it: findbars_x
        while u.startswith("(") and u.endswith(")") and _balanced(u[1:-1]):   # unwraps `(`
            u = u[1:-1].strip()
        if re.fullmatch(r"(us|diag|cs|ar1)\s*\((.*)\)", u, re.S):
            t = u                         # Track T
        if t.startswith("(") and t.endswith(")") and _balanced(t[1:-1]) and "|" in t:
            bars += _bars(t[1:-1], formula)
        elif (sp := re.fullmatch(r"(us|diag|cs|ar1)\s*\((.*)\)", t, re.S)) and \
                _balanced(sp[2]) and "|" in sp[2]:
            bars += _special_bars(sp[1], sp[2], formula)      # Track J
        elif re.search(r"\b(us|diag|cs|ar1|hom)\s*\(.*\|", t):
            raise NotImplementedError(f"{_feature(t)} (term `{t}`) not implemented; "
                                      f"{_SUPPORTED}; got {formula!r}")
        else:
            fixed.append(t)               # fixed-effects text, parsed by rformula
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

def _is_factor(a: np.ndarray) -> bool:
    """R: character -> factor in model.frame/model.matrix; numeric stays numeric."""
    if isinstance(a, RFactor):          # explicit levels (duck-typed Categorical, D14 I2)
        return True
    if a.dtype.kind == "b":
        # R codes a logical covariate like a factor ("xTRUE"); not ported
        raise NotImplementedError("logical (bool) columns not implemented")
    return a.dtype.kind not in "iuf"


def _label(v) -> str:
    """as.character() of a level: numbers with 15 significant digits, as R."""
    return v if isinstance(v, str) else format(float(v), ".15g")


def makeFac(a: np.ndarray) -> Factor:
    """reformulas makeFac / R factor(): levels sorted. DESIGN D9 B2: code-point
    order (R's under LC_COLLATE=C); numbers sort numerically, as in R. A factor
    with explicit levels (rformula.RFactor, a Categorical) keeps their order and
    drops unused ones, as R's factor(f) (Track K)."""
    if isinstance(a, RFactor):
        f = r_factor(a)
        return Factor(np.array(f.levels, dtype=object), f.codes)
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

_LD = np.longdouble     # R's rowSums()/sum() accumulate in long double (pitfall 28)


def _seq(from_, nvec) -> np.ndarray:
    """R ``sequence.default(from = from_, nvec = nvec)`` (by = 1), 1-based values."""
    from_ = np.broadcast_to(from_, np.shape(nvec))
    return np.concatenate([np.arange(f, f + k) for f, k in zip(from_, nvec)] + [np.zeros(0, int)])


def _sign(x: float) -> float:
    return math.nan if math.isnan(x) else float(int(x > 0) - int(x < 0))


@dataclass
class Covariance:
    """lme4 2.0-6 ``Covariance.us`` / ``.diag`` / ``.cs`` / ``.ar1`` (R/covariance.R):
    an nc x nc relative covariance parameterised by ``par``; ``theta`` holds the
    distinct nonzero entries of its Cholesky factor (``getTheta``), and
    ``getThetaIndex`` maps them onto Lambdat's stored entries (column-major).
    ``hom``: homogeneous variances (R defaults: diag/cs FALSE, ar1 TRUE)."""
    kind: str
    nc: int
    hom: bool | None = None          # None: the class default
    par: np.ndarray = None

    def __post_init__(self) -> None:
        if self.kind not in ("us", "diag", "cs", "ar1"):
            raise NotImplementedError(f"covariance structure {self.kind}() not implemented")
        if self.hom is None:
            self.hom = self.kind == "ar1"
        nc = self.nc
        if self.par is None:                       # initialize methods
            if self.kind == "us":
                self.par = np.zeros(nc * (nc + 1) // 2)
                self.par[_us_diag(nc)] = 1.0
            else:
                p = np.ones(int(nc > 0) if self.hom else nc)
                self.par = np.r_[p, 0.0] if self.kind != "diag" and nc > 1 else p

    def _theta_length(self) -> int:
        nc = self.nc
        if self.kind in ("us", "diag"):
            return len(self.par)
        return 2 * nc - (nc > 0) if self.hom else nc * (nc - 1) // 2 + nc

    def getTheta(self) -> np.ndarray:
        nc, par = self.nc, self.par
        if self.kind in ("us", "diag") or nc <= 1:
            return par.copy()
        rho = par[-1]
        rho2 = rho * rho                                         # rho^2 (R_pow: x*x)
        if self.kind == "cs":
            a = np.empty(nc)
            a_ = 0.0
            with np.errstate(invalid="ignore", divide="ignore"):   # R: suppressWarnings
                for j in range(nc):         # (rho = 1: the unused last a_ is 0/0, Track T)
                    a[j] = a_
                    a_ = a_ + ((1 - rho * a_) * (1 - rho * a_)) / (1 - rho2 * a_)
                v_ = np.sqrt(1 - rho2 * a)
                w = (rho - rho2 * a) / v_
            v = np.column_stack([v_, w]).ravel()                # rbind(v., w), column-major
            if self.hom:
                return par[0] * v[:2 * nc - 1]
            reps = np.column_stack([np.ones(nc, int), np.arange(nc - 1, -1, -1)]).ravel()
            return par[_seq(np.arange(1, nc + 1), np.arange(nc, 0, -1)) - 1] * np.repeat(v, reps)
        # ar1: rho^(0:(nc-1)), integer exponents through R_pow
        v1 = np.array([_r_pow(rho, float(k)) for k in range(nc)])
        with np.errstate(invalid="ignore"):
            v2 = np.array([_r_pow(rho, float(k)) for k in range(nc - 1)]) * np.sqrt(1 - rho2)
        if 1 - rho2 < 0:          # R's sqrt() warns here (no suppressWarnings for ar1; Track T)
            warnings.warn("NaNs produced")
        if self.hom:
            return par[0] * np.r_[v1, v2]
        return par[_seq(np.arange(1, nc + 1), np.arange(nc, 0, -1)) - 1] * \
            np.r_[v1, v2[_seq(1, np.arange(nc - 1, 0, -1)) - 1]]

    def getThetaIndex(self) -> np.ndarray:
        nc, snc = self.nc, np.arange(1, self.nc + 1)
        if self.kind == "diag":
            return np.ones(nc, int) if self.hom else snc
        if self.kind == "us" or not self.hom:                   # getThetaIndex.us
            a = np.repeat(np.arange(1 - nc, 1), snc)
            cs = np.cumsum(np.arange(nc, 0, -1))
            return a + cs[_seq(1, snc) - 1]
        if self.kind == "cs":
            out = 2 * _seq(1, snc)                               # from = 2, by = 2
            out[np.cumsum(snc) - 1] = np.arange(1, 2 * nc, 2)
            return out
        out = np.concatenate([np.arange(nc + k, nc, -1) for k in snc])   # ar1, by = -1
        out[np.cumsum(np.arange(nc))] = snc                     # 1 + cumsum(0:(nc-1))
        return out

    def getLambdat_dp(self) -> np.ndarray:
        return np.ones(self.nc, int) if self.kind == "diag" else np.arange(1, self.nc + 1)

    def getLambdat_i(self) -> np.ndarray:
        if self.kind == "diag":
            return np.arange(self.nc)
        return _seq(0, np.arange(1, self.nc + 1))

    def getLower(self) -> np.ndarray:
        nc = self.nc
        if self.kind == "us":
            lo = np.full(len(self.par), -np.inf)
            lo[_us_diag(nc)] = 0.0
            return lo
        if self.kind == "diag":
            return np.zeros(len(self.par))
        z = np.zeros(int(nc > 0) if self.hom else nc)
        return np.r_[z, -1 / (nc - 1) if self.kind == "cs" else -1.0] if nc > 1 else z

    def getUpper(self) -> np.ndarray:
        nc = self.nc
        if self.kind in ("us", "diag"):
            return np.full(len(self.par), np.inf)
        u = np.full(int(nc > 0) if self.hom else nc, np.inf)
        return np.r_[u, 1.0] if nc > 1 else u

    def setPar(self, value: np.ndarray) -> "Covariance":
        return Covariance(self.kind, self.nc, self.hom, np.array(value, np.float64))

    def setTheta(self, value: np.ndarray) -> "Covariance":
        """theta -> par (R setTheta methods; us/diag: par = theta)."""
        value = np.array(value, np.float64)
        nc, hom = self.nc, self.hom
        if self.kind in ("us", "diag"):
            return self.setPar(value)
        if nc <= 1:
            return self.setPar(value[:1])
        l21 = value[1]
        l22 = value[2 if (hom and self.kind == "cs") else nc]   # R: value[pos + 1 + (2 | nc)]
        d = None
        if l21 != 0 or l22 != 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                q = np.float64(l22) / np.float64(l21)
                rho = float(_sign(l21) * 1.0 / np.sqrt(1 + q * q))
        else:                     # fall back to the Cholesky factor
            i = _seq(np.arange(1, nc * nc + 1, nc + 1), np.arange(nc, 0, -1)) - 1
            if not hom:
                j = np.arange(len(value))
            elif self.kind == "cs":
                j = np.repeat(np.arange(2 * nc - 1),
                              np.column_stack([np.ones(nc, int), np.arange(nc - 1, -1, -1)]).ravel()[:2 * nc - 1])
            else:
                j = _seq(np.repeat(1 + np.array([0, nc]), [1, nc - 1]), np.arange(nc, 0, -1)) - 1
            L = np.zeros(nc * nc)
            L[i] = value[j]
            L = L.reshape(nc, nc, order="F")
            d, rho = _rhoFallback(L, ar1=self.kind == "ar1")
        if hom:
            sigma = value[:1]
        elif math.isnan(rho):     # lme4 2.1-0: row norms of L equal sigma, regardless of rho
            if d is None:         # NaN theta, no fallback: R evaluates an undefined `d`
                raise ValueError("object 'd' not found")
            sigma = d
        elif rho == 0:
            sigma = value[np.cumsum(np.r_[0, np.arange(nc, 1, -1)])]
        elif self.kind == "cs":
            sigma = value[:nc] / np.r_[1.0, np.full(nc - 1, rho)]
        else:                     # avoid underflow of powers of abs(rho)
            with np.errstate(divide="ignore"):
                sigma = np.array([math.exp(x) for x in
                                  np.array([_r_log(abs(v)) for v in value[:nc]])
                                  - np.arange(nc) * _r_log(abs(rho))])
        return self.setPar(np.r_[sigma, rho])

    def getLambda(self) -> np.ndarray:
        """The nc x nc lower-triangular relative factor (VarCorr's Li)."""
        nc = self.nc
        if self.kind == "diag":
            return np.diag(np.broadcast_to(self.par, (nc,)).astype(np.float64))
        th = self.getTheta()
        if self.kind == "cs" and self.hom:
            reps = np.column_stack([np.ones(nc, int), np.arange(nc - 1, -1, -1)]).ravel()[:2 * nc - 1]
            th = np.repeat(th, reps)
        elif self.kind == "ar1" and self.hom:
            th = th[_seq(np.repeat([1, nc + 1], [1, nc - 1]), np.arange(nc, 0, -1)) - 1]
        L = np.zeros((nc, nc))
        r, c = np.triu_indices(nc)
        L[c, r] = th                                            # lower.tri, column-major
        return L

    @property
    def vcmat_type(self) -> str:                                # mkVarCorr typ1
        if self.kind == "cs" and self.hom:
            return "homcs"
        if self.kind == "ar1" and not self.hom:
            return "hetar1"
        return self.kind


def _rhoFallback(L: np.ndarray, ar1: bool = False) -> tuple[np.ndarray, float]:
    """lme4 2.1-0 covariance.R ``.rhoFallback``: rho from the Cholesky factor when sigma[2]
    is 0, using the closest pair of nonzero rows; NA (R's NA_real_) + a warning when no
    pair of nonzero sds exists. Returns (row norms d, rho)."""
    from .lmfit import NA_REAL
    d = np.array([math.sqrt(float(sum((_LD(x * x) for x in row), _LD(0)))) for row in L])   # L * L in double, rowSums in long double
    h = np.argsort(-d, kind="stable")[:2]                   # order(d, decreasing = TRUE)
    nz = np.flatnonzero(d != 0)
    if len(nz) >= 2:
        k = int(np.argmin(np.diff(nz)))                     # which.min: first minimum
        h = nz[[k, k + 1]]
    d12 = float(_LD(d[h[0]]) * _LD(d[h[1]]))                # prod(): long double
    if d12 == 0:
        warnings.warn("'rho' is not identifiable as there is no pair of nonzero standard "
                      "deviations", stacklevel=3)
        return d, NA_REAL
    ratio = float(sum((_LD(x) for x in L[h[0]] * L[h[1]]), _LD(0))) / d12
    if ar1:   # sign(ratio) * abs(ratio)^(1/k): a real k-th root of a negative ratio
        return d, _sign(ratio) * _r_pow(abs(ratio), 1 / abs(int(h[0]) - int(h[1])))
    return d, ratio


def _r_log(x: float) -> float:
    return math.log(x) if x > 0 else (-math.inf if x == 0 else math.nan)


def _all_us(reCovs) -> bool:
    return all(r.kind == "us" for r in reCovs)


def mkMkPar(reCovs: list[Covariance]):
    """covariance.R mkMkPar: theta -> par (identity when all terms are us)."""
    if _all_us(reCovs):
        return lambda theta: theta
    nt = [r._theta_length() for r in reCovs]
    jt = np.cumsum([0] + nt)

    def mkPar(theta):
        return np.concatenate([r.setTheta(theta[jt[i]:jt[i + 1]]).par for i, r in enumerate(reCovs)])
    return mkPar


def mkMkTheta(reCovs: list[Covariance]):
    """covariance.R mkMkTheta: par -> theta (identity when all terms are us)."""
    if _all_us(reCovs):
        return lambda par: par
    npar = [len(r.par) for r in reCovs]
    jp = np.cumsum([0] + npar)

    def mkTheta(par):
        return np.concatenate([r.setPar(par[jp[i]:jp[i + 1]]).getTheta() for i, r in enumerate(reCovs)])
    return mkTheta


def upReCovs(reCovs: list[Covariance], theta: np.ndarray) -> list[Covariance]:
    """covariance.R upReCovs: each term's par from its slice of theta."""
    out, pos = [], 0
    for r in reCovs:
        nt = r._theta_length()
        out.append(r.setTheta(theta[pos:pos + nt]))
        pos += nt
    return out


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
        if v.startswith("dummy("):                      # a matrix variable (lme4 dummy())
            m_, c_ = _dummy_columns(v, cols)
            mmcols += m_; cnms += c_
            continue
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
    """reformulas::mkReTrms(calc.lambdat=FALSE) + lme4 upReTrms (covariance
    structure per term: bar.special)."""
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
    # upReTrms: one Covariance per term (its special; hom = the class default
    # unless given), Lambdat pattern and Lind from getLambdat.dp/.i, getThetaIndex
    reCovs = [Covariance(bar.special, len(b["cnms"]), bar.hom) for bar, b in zip(bars, blist)]
    R_dp, R_i, R_x = [], [], []
    roff = thoff = 0
    for rc, nli in zip(reCovs, nl):
        nc, thIdx = rc.nc, rc.getThetaIndex()
        for lev in range(nli):
            R_dp.append(rc.getLambdat_dp())
            R_i.append(roff + lev * nc + rc.getLambdat_i())
            R_x.append(thoff + thIdx)
        roff += nli * nc
        thoff += len(rc.getTheta())
    Lind = np.concatenate(R_x).astype(np.int32)
    Lambdat = CSC(Lind.astype(np.float64), np.concatenate(R_i).astype(np.int32),
                  np.r_[0, np.cumsum(np.concatenate(R_dp))].astype(np.int32), (roff, roff))
    flist: dict[str, Factor] = {}
    for bar, b in zip(bars, blist):
        flist.setdefault(bar.gname, b["ff"])            # repeated factors once
    theta = np.concatenate([rc.getTheta() for rc in reCovs])
    return ReTrms(Zt, Lambdat, Lind, theta, np.concatenate([rc.getLower() for rc in reCovs]),
                  np.concatenate([rc.getUpper() for rc in reCovs]),
                  [(bar.gname, b["cnms"]) for bar, b in zip(bars, blist)], flist, nl,
                  [bar.name for bar in bars],
                  par=np.concatenate([rc.par for rc in reCovs]), reCovs=reCovs)


# ---- rank of X: R's LINPACK dqrdc2 (chkRank.drop.cols: qr(X, tol=1e-7, LAPACK=FALSE))

def dqrdc2_rank(X: np.ndarray, tol: float = 1e-7) -> int:
    """Rank as R's dqrdc2.f: the exact port with R's BLAS (linpack.py, Track I)
    replaces Track F's numpy shortcut (F6)."""
    from . import linpack
    return linpack.dqrdc2(X, tol)[1]


# ---- input checks (modular.R: checkNlevels, checkZdims, checkZrank,
# chkRank.drop.cols, checkScaleX; lmerControl checkControl; Track K) -------------

def _doCheck(x) -> bool:
    return isinstance(x, str) and x != "ignore"


def _switch(cc: str, msg: str, cstr: str, default: bool = True) -> None:
    """R ``switch(cc, warning = warning(msg), stop = stop(msg), <default>)``: no
    "message" arm; ``default`` False = R's switch without a default (no-op)."""
    if cc in ("warning", "warningSmall"):
        warnings.warn(msg)
    elif cc in ("stop", "stopSmall"):
        raise ValueError(msg)
    elif default:
        raise ValueError(f"unknown check level for '{cstr}'")


def _wmsg(n: int, cmp_val: int, msg2: str, msg3: str = "") -> tuple[bool, str]:
    """modular.R wmsg with allow.n = FALSE (lmer)."""
    return n <= cmp_val, (f"number of observations (={n}) <= {msg2} (={cmp_val}){msg3}; the "
                          "random-effects parameters and the residual variance (or scale "
                          "parameter) are probably unidentifiable")


def checkNlevels(flist: dict, n: int, ctrl) -> None:
    from .driver import _checkCtrlLevels
    nlev = {k: len(v.levels) for k, v in flist.items()}
    _checkCtrlLevels("check.nlev.gtr.1", cc := ctrl.check_nlev_gtr_1)
    if _doCheck(cc) and any(v < 2 for v in nlev.values()):
        _switch(cc, "grouping factors must have > 1 sampled level", "check.nlev.gtr.1")
    _checkCtrlLevels("check.nobs.vs.nlev", cc := ctrl.check_nobs_vs_nlev)
    if _doCheck(cc) and (bad := [k for k, v in nlev.items() if v >= n]):
        _switch(cc, "number of levels of each grouping factor must be < number of observations "
                f"(problems: {', '.join(bad)})", "check.nobs.vs.nlev", default=False)
    _checkCtrlLevels("check.nlev.gtreq.5", cc := ctrl.check_nlev_gtreq_5)
    if _doCheck(cc) and any(v < 5 for v in nlev.values()):
        _switch(cc, "grouping factors with < 5 sampled levels may give unreliable estimates",
                "check.nlev.gtreq.5")


def checkZdims(reTrms: ReTrms, n: int, cc: str) -> None:
    """Per term: n <= number of random effects (rows of its Zt block)."""
    from .driver import _checkCtrlLevels
    _checkCtrlLevels("check.nobs.vs.nRE", cc)
    if not _doCheck(cc):
        return
    for name, (_, cn), nli in zip(reTrms.term_names, reTrms.cnms, reTrms.nl):
        unident, msg = _wmsg(n, nli * len(cn), "number of random effects", f" for term ({name})")
        if unident:
            _switch(cc, msg, "check.nobs.vs.nRE")


def checkZrank(Zt: CSC, n: int, cc: str, nonSmall: float = 1e6) -> None:
    from .driver import _checkCtrlLevels
    if not _doCheck(cc):
        return
    _checkCtrlLevels("check.nobs.vs.rankZ", cc, smallOK=True)
    if "Small" in cc and Zt.shape[0] * Zt.shape[1] > nonSmall:
        return
    # shortcut: R's rankMatrix(<sparse>, method = "qr") counts |diag(R)| >= tol * max
    # of Matrix's sparse QR (CSparse, not vendored), tol = max(dim) * eps; numpy's SVD
    # rank with the same relative tolerance decides the same integer except at a
    # borderline singular value (R fixtures rankZ_*); port CSparse's qr if one differs.
    Z = np.zeros(Zt.shape)
    Z[Zt.i, np.repeat(np.arange(Zt.shape[1]), np.diff(Zt.p))] = Zt.x
    sv = np.linalg.svd(Z, compute_uv=False)
    rankZ = int(np.sum(sv >= max(Z.shape) * np.finfo(float).eps * sv[0])) if sv.size and sv[0] > 0 else 0
    unident, msg = _wmsg(n, rankZ, "rank(Z)")
    if unident:
        _switch(cc, msg, "check.nobs.vs.rankZ")


def _rankMatrix_qr(X: np.ndarray, tol: float) -> int:
    """Matrix::rankMatrix(<dense>, tol, method = "qr") = qr(., LAPACK = FALSE)$rank."""
    if X.shape[0] < X.shape[1]:
        warnings.warn("rankMatrix(x, method='qr'): computing t(x) as nrow(x) < ncol(x)")
        X = X.T
    return dqrdc2_rank(X, tol)


def chkRank_drop_cols(X: np.ndarray, colnames: list[str], kind: str, tol: float = 1e-7):
    """modular.R chkRank.drop.cols: X (and names) without the columns LINPACK's
    pivoting moves past the rank (R's message/warning per ``kind``)."""
    from . import linpack
    from .driver import CHECK_RANKX, log
    if kind not in CHECK_RANKX:
        raise ValueError(f"undefined option for 'kind': {kind}")
    if kind == "ignore":
        return X, colnames
    p = X.shape[1]
    if kind == "stop.deficient":
        if (rX := _rankMatrix_qr(X, tol)) < p:
            raise ValueError(f"the fixed-effects model matrix is column rank deficient (rank(X) = "
                             f"{rX} < {p} = p);\nthe fixed effects will be jointly unidentifiable")
        return X, colnames
    _, rnk, _, pivot = linpack.dqrdc2(X, tol)
    if rnk == p:
        return X, colnames
    k = p - rnk
    msg = (f"fixed-effect model matrix is rank deficient so dropping {k} "
           + ("column / coefficient" if k == 1 else "columns / coefficients"))
    if kind == "warn+drop.cols":
        warnings.warn(msg)
    elif kind != "silent.drop.cols":
        log.info(msg)                                   # R message() (D10 C4)
    keep = pivot[:rnk] - 1
    X = np.asfortranarray(X[:, keep])
    if _rankMatrix_qr(X, tol) < X.shape[1]:
        raise ValueError("Dropping columns failed to produce full column rank design matrix")
    return X, [colnames[j] for j in keep]


def checkScaleX(X: np.ndarray, colnames: list[str], kind: str = "warning", tol: float = 1e3):
    """modular.R checkScaleX: sd of the non-0/1 columns vs each other and vs 1;
    the *rescale kinds divide those columns by their sd (results NOT adjusted).
    Returns (X, attr(X, "scaled:scale") as {column: sd} or None)."""
    from .driver import CHECK_SCALEX, _r_var
    if kind not in CHECK_SCALEX:
        raise ValueError(f"unknown check-scale option: {kind}")
    if kind == "ignore":
        return X, None
    cont = [j for j in range(X.shape[1]) if not np.all(np.isin(X[:, j], (0.0, 1.0)))]
    sd = np.array([math.sqrt(_r_var(X[:, j])) for j in cont])   # sd(): sqrt(var), LDOUBLE
    logcomp = np.abs(np.log(sd[:, None] / sd[None, :]))[np.tril_indices(len(sd), -1)]
    if np.any(np.r_[logcomp, np.abs(np.log(sd))] > np.log(tol)):
        wmsg = "Some predictor variables are on very different scales:"
        if kind in ("warning", "stop"):
            wmsg += (" consider rescaling. \nYou may also use (g)lmerControl(autoscale = TRUE) "
                     "to improve numerical stability.")
            _switch(kind, wmsg, "check.scaleX")
        else:
            X = np.array(X, order="F")
            X[:, cont] = X[:, cont] / sd[None, :]       # sweep(X[, cont], 2, col.sd, "/")
            if kind == "warn+rescale":
                warnings.warn(wmsg + " auto-rescaled (results NOT adjusted)")
            return X, {colnames[j]: float(v) for j, v in zip(cont, sd)}
    return X, None


# ---- lFormula -----------------------------------------------------------------

def lFormula(formula: str, data: Mapping[str, Any], REML: bool = True,
             contrasts: Mapping[str, Any] | None = None, subset=None, weights=None,
             na_action: str = "na.omit", offset=None, control=None,
             allow_matrix: bool = False) -> LFormula:
    """R ``lFormula(formula, data, REML, subset, weights, na.action, offset,
    contrasts)`` with default control. ``contrasts``: R's named list, a dict
    variable -> contr.* name or numeric matrix (Track I). Track K (DESIGN K1):
    ``subset`` a bool array or an R expression string (``"Days > 0"``);
    ``weights``/``offset`` a numeric array or an R expression string evaluated in
    data (``"w"``); ``na_action`` "na.omit" (R's default), "na.exclude", "na.fail";
    ``control``: ``lmerControl()``, its check_* options (R's checkControl)."""
    from .driver import LmerControl, _checkCtrlLevels
    from .rformula import Call, parse
    control = control or LmerControl()
    # checkFormulaData(checkLHS = check.formula.LHS == "stop"): a two-sided formula
    _checkCtrlLevels("check.formula.LHS", control.check_formula_LHS)
    form = parse(formula)
    if (control.check_formula_LHS == "stop" and isinstance(form, Call) and form.fn == "~"
            and len(form.args) == 1):
        raise ValueError("!checkLHS || length(as.formula(formula, env = denv)) == 3 is not TRUE")
    # fixed part and the model frame's rows (subset, na.action): rformula (Tracks I, K);
    # first, as it also rejects bars that parse_formula's `+` split cannot see
    fx = fixed_part(formula, data, contrasts, subset, weights, offset, na_action,
                    allow_matrix=allow_matrix)
    f = parse_formula(formula)
    n = fx.n
    # random-term variables (all.vars of transforms such as log(x + 1), Track J): the
    # frame's rows of the data columns (fixed_part checked lengths and NAs, Track K)
    names = list(dict.fromkeys(v for b in f.bars for t in b.vars + b.group for v in _all_vars(t)))
    cols = {k: _take(data_column(data, k), fx.rows) for k in names}
    y = fx.y

    reTrms = mkReTrms(f.bars, cols, n)
    checkNlevels(reTrms.flist, n, control)
    # with a covariance structure R sets check.nobs.vs.nRE to "ignore" (.anyStructured)
    checkZdims(reTrms, n, control.check_nobs_vs_nRE if _all_us(reTrms.reCovs) else "ignore")
    checkZrank(reTrms.Zt, n, control.check_nobs_vs_rankZ)
    X, X_colnames = chkRank_drop_cols(fx.X, fx.X_colnames, control.check_rankX, 1e-7)
    X, X_scale = checkScaleX(X, X_colnames, control.check_scaleX)
    return LFormula(X, X_colnames, y, reTrms, REML, fx.offset, fx.weights, fx.rows,
                    fx.row_names, fx.na_action, X_scale)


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


def mkRespMod(y: np.ndarray, REML: int, offset: np.ndarray | None = None,
              weights: np.ndarray | None = None) -> LmerResp:
    """R ``mkRespMod(fr, REML)`` for lmer (utilities.R), then ``lmerResp$new`` /
    ``lmResp`` initialize (AllClass.R). ``offset``/``weights``: model.offset(fr),
    model.weights(fr) (None = R NULL)."""
    y = np.array(y, np.float64)
    if not np.all(np.isfinite(y)):
        raise ValueError("NA/NaN/Inf in 'y'")
    n = y.size
    if weights is None:
        weights = np.ones(n)                                  # rep.int(1, n)
    else:
        weights = np.array(weights, np.float64)               # lmResp: as.numeric
        if weights.shape != (n,):
            raise ValueError("length(weights) == n is not TRUE")
        if not np.all(weights >= 0):
            raise ValueError("all(weights >= 0) is not TRUE")   # R's stopifnot message
    mu = np.zeros(n)
    sqrtrwt = np.sqrt(weights)
    offset = np.zeros(n) if offset is None else np.array(offset, np.float64)   # rep.int(0, N)
    if offset.shape != (n,):
        raise ValueError("offset must have length n")
    return LmerResp(y=y, weights=weights, offset=offset, mu=mu,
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
    return pp, mkRespMod(lf.y, REML=p if lf.REML else 0, offset=lf.offset, weights=lf.weights)
