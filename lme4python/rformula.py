"""Fixed-effects part of lmer formulas, ported from R's stats (R 4.5.3). Track I.

What lme4 2.0-6 ``mkFormula`` does for X and y (R/modular.R:349-510):
``fr <- model.frame(subbars(formula), data)``, ``fixedform`` = ``nobars`` of the
formula, ``X <- model.matrix(fixedform, fr, contrasts)``, ``y <- model.response(fr)``
and ``offset <- model.offset(fr)`` (mkRespMod). Ported here:

  R grammar subset    tokenizer + precedence parser (R's gram.y precedence table)
  deparse             src/main/deparse.c (PP_BINARY with spaces, PP_BINARY2 without),
                      formatReal (15 significant digits) for numbers
  terms.formula       src/library/stats/src/model.c termsform (ExtractVars,
                      EncodeVars, TermCode, offsets, ordering by degree)
  model.frame         evaluation of the variables (R arithmetic: R_POW, R_log, libm)
  model.matrix        model.matrix.default (R/models.R) + model.c modelmatrix
  contrasts           R/contrast.R, R/contr.poly.R (contr.treatment/sum/helmert/SAS/poly)
  poly, scale         R/contr.poly.R poly(); base/R/scale.R scale.default
  nobars, subbars     reformulas 0.4.4 R/nobars.R, R/utils.R

Formula strings follow DESIGN D2; data is D9 B1 (name -> 1-D array). Factor
levels: character columns use code-point order (D9 B2); a column with
``categories``/``codes`` (pandas Categorical, duck-typed, no pandas import) or a
pandas Series with ``.cat`` keeps its categories and ``ordered`` flag (D9 B2 "later",
Track I notes I2). Anything else raises ``NotImplementedError`` naming the feature.
"""
from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

# ---- AST ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sym:
    name: str


@dataclass(frozen=True)
class Num:
    value: float
    integer: bool = field(default=False, compare=False)   # MatchVar: asReal(a) == asReal(b)


@dataclass(frozen=True)
class Lgl:
    value: bool


@dataclass(frozen=True)
class Str:
    value: str


@dataclass(frozen=True)
class Call:
    fn: str
    args: tuple          # ((name | None, node), ...)

    def arg(self, k: int):
        return self.args[k][1]


def _call(fn, *nodes):
    return Call(fn, tuple((None, a) for a in nodes))


# ---- tokenizer / parser (R gram.y precedence) ----------------------------------------

_TOK = re.compile(r"""\s*(?:
    (?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?L?)
  | (?P<name>(?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9._]*)
  | (?P<bq>`[^`]*`)
  | (?P<str>"[^"\\]*"|'[^'\\]*')
  | (?P<op>%[^%\s]*%|\|\||&&|==|!=|<=|>=|\*\*|[-+*/^:~()<>!&|,=\[\]$@{};?])
)""", re.X)

# binary operators: precedence (higher binds tighter), right-associative?
_BIN = {"~": (1, False), "|": (2, False), "||": (2, False), "&": (3, False), "&&": (3, False),
        "==": (5, False), "!=": (5, False), "<": (5, False), ">": (5, False), "<=": (5, False),
        ">=": (5, False), "+": (6, False), "-": (6, False), "*": (7, False), "/": (7, False),
        ":": (9, False), "^": (11, True)}
_PREFIX = {"-": 10, "+": 10, "!": 4, "~": 1}


def _lbp(tok) -> int:
    kind, v = tok
    if kind == "op":
        if v in _BIN:
            return _BIN[v][0]
        if v.startswith("%"):
            return 8
    return 0


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.toks, pos = [], 0
        text = text.rstrip()
        while pos < len(text):
            m = _TOK.match(text, pos)
            if not m or m.end() == pos:
                raise ValueError(f"cannot parse formula {self.text!r} at {text[pos:]!r}")
            kind = m.lastgroup
            v = m.group(kind)
            if kind == "bq":
                raise NotImplementedError(f"backquoted names (`...`) not implemented; got {self.text!r}")
            if kind == "op" and v in ("[", "]", "$", "@", "{", "}", ";", "?"):
                raise NotImplementedError(f"operator `{v}` in formulas not implemented; got {self.text!r}")
            if kind == "op" and v == "**":
                v = "^"                                  # R's parser: ** is ^
            self.toks.append((kind, v))
            pos = m.end()
        self.k = 0

    def peek(self):
        return self.toks[self.k] if self.k < len(self.toks) else ("end", None)

    def next(self):
        t = self.peek()
        self.k += 1
        return t

    def expect(self, v):
        t = self.next()
        if t != ("op", v):
            raise ValueError(f"invalid formula {self.text!r}: expected {v!r}")

    def parse(self):
        e = self.expr(0)
        if self.peek()[0] != "end":
            raise ValueError(f"invalid formula {self.text!r}: unexpected {self.peek()[1]!r}")
        return e

    def expr(self, rbp: int):
        left = self.nud(self.next())
        while _lbp(self.peek()) > rbp:
            _, op = self.next()
            prec, right = _BIN.get(op, (8, False))
            left = _call(op, left, self.expr(prec - 1 if right else prec))
        return left

    def nud(self, t):
        kind, v = t
        if kind == "num":
            integer = v.endswith("L")
            return Num(float(v.rstrip("L")), integer)
        if kind == "str":
            return Str(v[1:-1])
        if kind == "name":
            if v in ("TRUE", "FALSE"):
                return Lgl(v == "TRUE")
            if self.peek() == ("op", "("):
                self.next()
                return Call(v, self.args())
            return Sym(v)
        if kind == "op" and v == "(":
            e = self.expr(0)
            self.expect(")")
            return _call("(", e)
        if kind == "op" and v in _PREFIX:
            return _call(v, self.expr(_PREFIX[v]))
        raise ValueError(f"invalid formula {self.text!r}: unexpected {v!r}")

    def args(self):
        out = []
        if self.peek() == ("op", ")"):
            self.next()
            return ()
        while True:
            name = None
            if self.peek()[0] == "name" and self.k + 1 < len(self.toks) \
                    and self.toks[self.k + 1] == ("op", "="):
                name = self.next()[1]
                self.next()
            out.append((name, self.expr(0)))
            t = self.next()
            if t == ("op", ")"):
                return tuple(out)
            if t != ("op", ","):
                raise ValueError(f"invalid formula {self.text!r}: expected ',' or ')'")


def parse(text: str):
    """R's ``parse(text=)`` for the formula subset; returns the AST."""
    return _Parser(text).parse()


# ---- deparse (src/main/deparse.c) ----------------------------------------------------

_SPACED = {"+", "-", "*", "==", "!=", "<", ">", "<=", ">=", "&", "|", "&&", "||", "~"}
_TIGHT = {"/", "^", ":", "%%", "%/%"}


def format_real(x: float) -> str:
    """R's formatReal(x, digits = 15) for one finite double (deparse, as.character)."""
    if x != x:
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == 0:
        return "0"
    neg = x < 0
    mant, exp_ = f"{abs(x):.14e}".split("e")
    kp = int(exp_)
    digits = mant.replace(".", "").rstrip("0") or "0"
    nsig = len(digits)
    if kp >= 0:
        rgt = max(0, nsig - kp - 1)
        wF = kp + 1 + (rgt + 1 if rgt else 0)
    else:
        rgt = nsig - kp - 1
        wF = 1 + 1 + rgt
    wE = (nsig + 1 if nsig > 1 else 1) + (5 if abs(kp) >= 100 else 4)
    if wF <= wE:
        s = f"{abs(x):.{rgt}f}"
    else:
        m = digits[0] + ("." + digits[1:] if nsig > 1 else "")
        s = f"{m}e{'-' if kp < 0 else '+'}{abs(kp):02d}"
    return ("-" if neg else "") + s


def deparse(e, keep_integer: bool = True) -> str:
    """deparse(e); ``keep_integer=False`` is deparse1line's SIMPLEDEPARSE, which
    terms() uses for variable names and term labels (``2L`` -> ``2``)."""
    if isinstance(e, Sym):
        return e.name
    if isinstance(e, Num):
        if e.integer and keep_integer:
            return f"{int(e.value)}L"
        return format_real(e.value)
    if isinstance(e, Lgl):
        return "TRUE" if e.value else "FALSE"
    if isinstance(e, Str):
        return '"' + e.value + '"'
    fn, args = e.fn, e.args
    plain = all(n is None for n, _ in args)
    d = lambda a: deparse(a, keep_integer)
    if fn == "(" and len(args) == 1:
        return "(" + d(args[0][1]) + ")"
    if plain and len(args) == 2 and (fn in _SPACED or fn in _TIGHT or fn.startswith("%")):
        sep = "" if fn in _TIGHT else " "
        return d(args[0][1]) + sep + fn + sep + d(args[1][1])
    if plain and len(args) == 1 and fn in ("-", "+", "!", "~"):
        return fn + d(args[0][1])
    return fn + "(" + ", ".join((f"{n} = " if n else "") + d(a) for n, a in args) + ")"


# ---- reformulas nobars / subbars -----------------------------------------------------

def _all_names(e) -> set:
    if isinstance(e, Sym):
        return {e.name}
    if isinstance(e, Call):
        out = {e.fn}
        for _, a in e.args:
            out |= _all_names(a)
        return out
    return set()


def _is_bar(e) -> bool:
    return isinstance(e, Call) and e.fn in ("|", "||")


def nobars_(term):
    """reformulas nobars_ (R/nobars.R); None = R's NULL."""
    if not ({"|", "||"} & _all_names(term)):
        return term
    if _is_bar(term):
        return None
    if term.fn not in ("~", "(") and any(_is_bar(a) for _, a in term.args):
        return None                                            # isAnyArgBar
    if len(term.args) == 1:
        nb = nobars_(term.arg(0))
        return None if nb is None else Call(term.fn, ((term.args[0][0], nb),))
    nb2, nb3 = nobars_(term.arg(0)), nobars_(term.arg(1))
    if nb2 is None:
        return nb3
    if nb3 is None:
        return nb2
    return Call(term.fn, ((term.args[0][0], nb2), (term.args[1][0], nb3)) + term.args[2:])


LME4_SPECIALS = ("us", "diag", "cs", "ar1")          # lme4 2.0-6 R/utilities.R:1


def no_specials_(term):
    """reformulas noSpecials_(term, delete = FALSE, specials = lme4_specials):
    ``diag(x | g)`` -> ``(x | g)`` (mkFormula's fr.form.)."""
    if not (set(LME4_SPECIALS) & _call_heads(term)) or not isinstance(term, Call):
        return term
    if term.fn in LME4_SPECIALS:
        return _call("(", term.arg(0))
    nb2 = no_specials_(term.arg(0))
    nb3 = no_specials_(term.arg(1)) if len(term.args) == 2 else None
    if nb3 is None:
        return Call(term.fn, ((term.args[0][0], nb2),)) if term.fn == "~" and len(term.args) == 1 else nb2
    return Call(term.fn, ((term.args[0][0], nb2), (term.args[1][0], nb3)) + term.args[2:])


def _call_heads(e) -> set:
    if not isinstance(e, Call):
        return set()
    out = {e.fn}
    for _, a in e.args:
        out |= _call_heads(a)
    return out


def subbars(term):
    """reformulas subbars = sub_specials(term, c("|", "||"), keep_args = 2)."""
    if not isinstance(term, Call):
        return term
    if _is_bar(term):
        term = Call("+", term.args[:2])
    return Call(term.fn, tuple((n, subbars(a)) for n, a in term.args))


# ---- terms.formula (model.c termsform) -------------------------------------------------

@dataclass
class Terms:
    variables: list            # AST of each variable (R attr "variables"), response first
    varnames: list[str]        # deparsed
    terms: list[int]           # bitsets over variables (bit i = variable i, 0-based)
    factors: np.ndarray        # nvar x nterm, 0/1/2 (R attr "factors")
    term_labels: list[str]
    order: list[int]
    intercept: int
    response: int
    offset: list[int]          # 0-based indices of offset() variables


class _TermsForm:
    def __init__(self, framenames):
        self.varlist: list = []
        self.framenames = framenames
        self.intercept = 1
        self.parity = 1
        self.response = 0
        self.have_dot = False

    def install(self, var) -> int:
        if not isinstance(var, (Sym, Call)) and not _is_zero_one(var):
            raise ValueError("invalid term in model formula")
        for i, v in enumerate(self.varlist):
            if v == var:
                return i
        self.varlist.append(var)
        return len(self.varlist) - 1

    def extract(self, f):
        if f is None or _is_zero_one(f):
            return
        if isinstance(f, Sym):
            if f.name == ".":
                self.have_dot = True
            if self.have_dot and self.framenames is not None:
                for nm in self.framenames:
                    v = Sym(nm)
                    if not (self.varlist and self.varlist[0] == v):
                        self.install(v)
            else:
                self.install(f)
            return
        if not isinstance(f, Call):
            raise ValueError("invalid model formula in ExtractVars")
        a = [x for _, x in f.args]
        if f.fn == "~":
            if self.response:
                raise ValueError("invalid model formula")
            if len(a) == 1:
                self.response = 0
                self.extract(a[0])
            else:
                self.response = 1
                self.install(a[0])
                self.extract(a[1])
        elif f.fn in ("+", "-") or f.fn in (":", "*", "%in%", "/"):
            for x in a[:2]:
                self.extract(x)
        elif f.fn == "^":
            if not isinstance(a[1], Num):
                raise ValueError("invalid power in formula")
            self.extract(a[0])
        elif f.fn == "(":
            self.extract(a[0])
        else:
            self.install(f)

    @staticmethod
    def _trim(lst):
        out = []
        for t in lst:
            if t != 0 and t not in out:
                out.append(t)
        return out

    def encode(self, f):
        if f is None:
            return []
        if _is_one(f):
            self.intercept = 1 if self.parity else 0
            return []
        if _is_zero(f):
            self.intercept = 0 if self.parity else 1
            return []
        if isinstance(f, Sym):
            if f.name == "." and self.framenames is not None:
                return [1 << self.install(Sym(nm)) for nm in self.framenames]
            return [1 << self.install(f)]
        if not isinstance(f, Call):
            raise ValueError("invalid model formula in EncodeVars")
        a = [x for _, x in f.args]
        fn = f.fn
        if fn == "~":
            return self.encode(a[0] if len(a) == 1 else a[1])
        if fn == "+":
            if len(a) == 1:
                return self.encode(a[0])
            left = self.encode(a[0])
            return self._trim(left + self.encode(a[1]))
        if fn == ":":
            left, right = self.encode(a[0]), self.encode(a[1])
            return self._trim([l | r for l in left for r in right])
        if fn == "*":
            left, right = self.encode(a[0]), self.encode(a[1])
            return self._trim(left + right + [l | r for l in left for r in right])
        if fn == "%in%":
            left, right = self.encode(a[0]), self.encode(a[1])
            allr = 0
            for r in right:
                allr |= r
            return self._trim([l | allr for l in left])
        if fn == "/":
            left, right = self.encode(a[0]), self.encode(a[1])
            alll = 0
            for l in left:
                alll |= l
            return self._trim(left + [alll | r for r in right])
        if fn == "^":
            p = a[1]
            ip = int(p.value) if isinstance(p, Num) and p.value == p.value else None
            if ip is None or ip <= 1:
                raise ValueError("invalid power in formula")
            left = self.encode(a[0])
            right = left
            for _ in range(1, ip):
                right = self._trim([l | r for l in left for r in right])
            return right
        if fn == "-":
            if len(a) == 1:
                left_f, right_f = None, a[0]
            else:
                left_f, right_f = a[0], a[1]
            left = self.encode(left_f)
            self.parity = 1 - self.parity
            right = self.encode(right_f)
            self.parity = 1 - self.parity
            for t in right:
                if t == 0:
                    self.intercept = 0
                left = [x for x in left if x != t]
            return left
        if fn == "(":
            return self.encode(a[0])
        return [1 << self.install(f)]


def _is_zero_one(e) -> bool:
    return isinstance(e, Num) and e.value in (0.0, 1.0)


def _is_zero(e) -> bool:
    return isinstance(e, Num) and e.value == 0.0


def _is_one(e) -> bool:
    return isinstance(e, Num) and e.value == 1.0


def terms_formula(formula, framenames: list[str] | None = None) -> Terms:
    """``terms(formula, data = <frame with names framenames>)`` (keep.order = FALSE)."""
    if not (isinstance(formula, Call) and formula.fn == "~"):
        raise ValueError("argument is not a valid model")
    tf = _TermsForm(None)
    if framenames is not None:
        fn = list(framenames)
        if len(formula.args) == 2:                    # CheckRHS: drop LHS symbols
            for s in _symbols(formula.arg(0)):
                if s in fn:
                    fn.remove(s)
        tf.framenames = fn
    tf.extract(formula)
    terms = tf.encode(formula)
    nvar = len(tf.varlist)
    varnames = [deparse(v, keep_integer=False) for v in tf.varlist]   # deparse1line
    offset = [i for i in range(tf.response, nvar) if varnames[i].startswith("offset(")]
    if offset:
        terms = [t for t in terms if not any(t >> i & 1 for i in offset)]
    counts = [bin(t).count("1") for t in terms]
    order_ = sorted(range(len(terms)), key=lambda k: counts[k])   # stable
    terms = [terms[k] for k in order_]
    counts = [counts[k] for k in order_]
    factors = np.zeros((nvar, len(terms)), dtype=int)
    for j, t in enumerate(terms):
        for i in range(nvar):
            if t >> i & 1:
                factors[i, j] = _term_code(terms, j, i)
    labels = [":".join(varnames[i] for i in range(nvar) if t >> i & 1) for t in terms]
    if tf.have_dot and not framenames:
        raise ValueError("'.' in formula and no 'data' argument")
    return Terms(tf.varlist, varnames, terms, factors, labels, counts, tf.intercept,
                 tf.response, offset)


def _term_code(terms: list[int], j: int, i: int) -> int:
    """TermCode: 1 = code variable i of term j by contrasts, 2 = by indicators."""
    t = terms[j] & ~(1 << i)
    if t == 0:
        return 1
    for k in range(j):
        if t & ~terms[k] == 0:
            return 1
    return 2


def _symbols(e) -> list[str]:
    if isinstance(e, Sym):
        return [e.name]
    if isinstance(e, Call):
        return [s for _, a in e.args for s in _symbols(a)]
    return []


# ---- R values ---------------------------------------------------------------------------

@dataclass
class RFactor:
    """R factor: ``levels`` (labels), 0-based ``codes``, ``ordered``."""
    levels: list[str]
    codes: np.ndarray
    ordered: bool = False
    contrasts: Any = None          # attr(, "contrasts"): None, a contr.* name or a matrix


@dataclass
class RMatrix:
    """Numeric matrix column of a model frame (poly(), scale()): values n x k."""
    x: np.ndarray
    colnames: list[str] | None = None


def as_character(v) -> str:
    """as.character() of one atomic value."""
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return format_real(float(v))
    return str(v)


def r_factor(x, ordered: bool = False) -> RFactor:
    """factor(x) / ordered(x): levels = sort(unique(x)), as.character. Character
    levels sort in code-point order (DESIGN D9 B2); numbers and logicals by value."""
    if isinstance(x, RFactor):                      # factor(f): drops unused levels
        used = np.unique(x.codes[x.codes >= 0])
        remap = np.full(len(x.levels) + 1, -1)      # last slot: NA code -1 stays -1
        remap[used] = np.arange(len(used))
        return RFactor([x.levels[k] for k in used], remap[x.codes], ordered or x.ordered)
    if isinstance(x, RMatrix):
        raise NotImplementedError("factor() of a matrix not implemented")
    na = _na_rows(x)
    codes = np.full(len(x), -1)                     # NA -> code -1 (R: NA is not a level)
    u, codes[~na] = np.unique(x[~na], return_inverse=True)
    return RFactor([as_character(v) for v in u.tolist()], codes, ordered)


def _drop_unused(f: RFactor) -> RFactor:
    """model.frame(drop.unused.levels = TRUE): ``f[, drop = TRUE]``."""
    used = np.unique(f.codes[f.codes >= 0])
    if len(used) == len(f.levels):
        return f
    return RFactor([f.levels[k] for k in used],
                   np.where(f.codes >= 0, np.searchsorted(used, f.codes), -1),
                   f.ordered, f.contrasts)


def data_column(data: Mapping[str, Any], name: str):
    """A data column as an R value (D9 B1). Duck-typed categorical (I2): an
    object with ``categories`` + ``codes`` (pandas Categorical) or ``.cat``
    (pandas Series of category dtype) -> R factor with those levels, in order."""
    if name not in data:
        raise KeyError(f"object '{name}' not found")
    v = data[name]
    if isinstance(v, RFactor):
        return v
    cat = getattr(v, "cat", None)
    if cat is not None and hasattr(cat, "categories") and hasattr(cat, "codes"):
        cats, codes, ordered = cat.categories, np.asarray(cat.codes), bool(cat.ordered)
    elif hasattr(v, "categories") and hasattr(v, "codes"):
        cats, codes, ordered = v.categories, np.asarray(v.codes), bool(getattr(v, "ordered", False))
    else:
        a = np.asarray(v)
        if a.ndim != 1:
            raise ValueError(f"column '{name}' must be 1-D, got shape {a.shape}")
        if a.dtype.kind in "biuf":
            return a
        if a.dtype.kind in "UO":
            # character column; None / float NaN = R's NA_character_ (kept as None)
            na = [s is None or (isinstance(s, float) and s != s) for s in a] \
                if a.dtype.kind == "O" else [False] * len(a)
            if not all(m or isinstance(s, str) for s, m in zip(a, na)) and a.dtype.kind == "O":
                raise ValueError(f"column '{name}': mixed-type object column")
            return np.array([None if m else str(s) for s, m in zip(a, na)], dtype=object)
        raise NotImplementedError(f"column '{name}' of dtype {a.dtype} not implemented")
    codes = codes.astype(np.int64).ravel()          # -1: missing (pandas), R's NA
    if codes.ndim != 1 or (codes < -1).any():
        raise ValueError(f"column '{name}': invalid categorical codes")
    levels = [as_character(c) for c in list(cats)]
    if len(set(levels)) != len(levels):
        raise ValueError(f"column '{name}': duplicated factor levels")
    return RFactor(levels, codes, ordered)


def _nrow(v) -> int:
    if isinstance(v, RFactor):
        return len(v.codes)
    if isinstance(v, RMatrix):
        return v.x.shape[0]
    return len(v)


def _na_rows(v) -> np.ndarray:
    """Rows where R's is.na() is TRUE (a matrix: in any column, na.omit.data.frame)."""
    if isinstance(v, RFactor):
        return v.codes < 0
    x = v.x if isinstance(v, RMatrix) else np.asarray(v)
    if x.dtype.kind == "f":
        na = np.isnan(x)
    elif x.dtype.kind == "O":
        na = np.array([s is None or (isinstance(s, float) and s != s) for s in x.ravel()],
                      bool).reshape(x.shape)
    else:
        na = np.zeros(x.shape, bool)
    return na.any(axis=1) if na.ndim == 2 else na


def _has_na(v) -> bool:
    return bool(_na_rows(v).any())


def _take(v, rows: np.ndarray):
    """Model-frame rows ``rows`` (0-based) of a frame value."""
    if isinstance(v, RFactor):
        return RFactor(v.levels, v.codes[rows], v.ordered, v.contrasts)
    if isinstance(v, RMatrix):
        return RMatrix(v.x[rows], v.colnames)
    a = np.asarray(v)
    if a.ndim == 0:                     # a Categorical given as is (model_frame): its factor
        return _take(data_column({"x": a.item()}, "x"), rows)
    return a[rows]


# ---- evaluation (R arithmetic on numeric vectors) ----------------------------------------

def _r_pow(x: float, y: float) -> float:
    """R_POW (src/main/arithmetic.{h,c}): x*x for y == 2, else R_pow."""
    if y == 2.0:
        return x * x
    if x == 1.0 or y == 0.0:
        return 1.0
    if x == 0.0:
        return 0.0 if y > 0 else (math.inf if y < 0 else y)
    if math.isfinite(x) and math.isfinite(y):
        try:
            return math.pow(x, y)                     # C pow() for finite arguments
        except ValueError:
            return math.nan                           # negative base, non-integer y
        except OverflowError:
            return math.copysign(math.inf, x) if x < 0 and y == int(y) and int(y) % 2 else math.inf
    raise NotImplementedError("^ with infinite or NaN operands not implemented")


def _r_log(x: float) -> float:
    return math.log(x) if x > 0 else (-math.inf if x == 0 else math.nan)


def _logbase(x: float, base: float) -> float:
    """logbase (arithmetic.h): log10/log2 for those bases, else R_log(x)/R_log(base)."""
    if base == 10:
        return math.log10(x) if x > 0 else (-math.inf if x == 0 else math.nan)
    if base == 2:
        return math.log2(x) if x > 0 else (-math.inf if x == 0 else math.nan)
    return _r_log(x) / _r_log(base)


def _exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _expm1(x: float) -> float:
    try:
        return math.expm1(x)
    except OverflowError:
        return math.inf


def _sqrt(x: float) -> float:
    return math.sqrt(x) if x >= 0 else math.nan


def _log1p(x: float) -> float:
    return math.log1p(x) if x > -1 else (-math.inf if x == -1 else math.nan)


_MATH1 = {"log": _r_log, "exp": _exp, "sqrt": _sqrt, "log1p": _log1p, "expm1": _expm1,
          "log10": lambda x: _logbase(x, 10.0), "log2": lambda x: _logbase(x, 2.0)}


def _numeric(v, what: str) -> np.ndarray:
    if isinstance(v, RFactor) or (isinstance(v, np.ndarray) and v.dtype.kind in "UO"):
        raise ValueError(f"non-numeric argument to {what}")
    if isinstance(v, RMatrix):
        raise NotImplementedError(f"matrix operands of {what} not implemented")
    return v


def _elementwise(f, *xs) -> np.ndarray:
    xs = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64) for x in xs])
    return np.array([f(*map(float, t)) for t in zip(*(x.ravel() for x in xs))],
                    dtype=np.float64).reshape(xs[0].shape)


def _recycle_ok(a, b, op):
    na, nb = np.size(a), np.size(b)
    if na != nb and na != 1 and nb != 1:
        raise NotImplementedError(f"recycling vectors of lengths {na} and {nb} in `{op}` not implemented")


@dataclass
class _NALogical:
    """A logical vector with R NAs (``values`` where ``na`` is False): what a comparison
    of missing values gives at the top of a ``subset=`` expression (Track T)."""
    values: np.ndarray
    na: np.ndarray


class _Eval:
    def __init__(self, data: Mapping[str, Any], na_logical: bool = False):
        self.data = data
        self.na_logical = na_logical          # comparisons of NAs -> _NALogical (subset=)

    def __call__(self, e):
        if isinstance(e, Num):
            return np.array([int(e.value)], np.int64) if e.integer else np.array([e.value])
        if isinstance(e, Lgl):
            return np.array([e.value])
        if isinstance(e, Str):
            return np.array([e.value], dtype=object)
        if isinstance(e, Sym):
            if e.name in self.data:
                return data_column(self.data, e.name)
            consts = {"T": np.array([True]), "F": np.array([False]), "pi": np.array([math.pi])}
            if e.name in consts:
                return consts[e.name]
            raise KeyError(f"object '{e.name}' not found")
        return self.call(e)

    def call(self, e: Call):
        fn, args = e.fn, e.args
        pos = [a for n, a in args if n is None]
        named = {n: a for n, a in args if n is not None}
        if fn == "(" or (fn in ("I", "offset") and len(args) == 1 and not named):
            return self(pos[0])
        if fn in ("+", "-") and len(args) == 1:
            x = _numeric(self(pos[0]), f"unary {fn}")
            if x.dtype.kind == "b":
                x = x.astype(np.int64)
            return x if fn == "+" else -x
        if fn == "!" and len(args) == 1:
            x = self(pos[0])
            if not (isinstance(x, np.ndarray) and x.dtype.kind == "b"):
                raise NotImplementedError("`!` of a non-logical value not implemented")
            return ~x
        if fn in ("+", "-", "*", "/", "^") and len(args) == 2 and not named:
            a = _numeric(self(pos[0]), fn)
            b = _numeric(self(pos[1]), fn)
            _recycle_ok(a, b, fn)
            ints = a.dtype.kind in "bi" and b.dtype.kind in "bi"
            if fn == "^":
                return _elementwise(_r_pow, a, b)
            if fn == "/":
                return np.asarray(a, np.float64) / np.asarray(b, np.float64)
            if ints:                                    # R integer arithmetic
                a, b = a.astype(np.int64), b.astype(np.int64)
                r = a + b if fn == "+" else a - b if fn == "-" else a * b
                if np.abs(r).max(initial=0) > 2**31 - 1:
                    raise NotImplementedError("integer overflow (R gives NA) not implemented")
                return r
            a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
            return a + b if fn == "+" else a - b if fn == "-" else a * b
        if fn in ("==", "!=", "<", ">", "<=", ">=") and len(args) == 2 and not named:
            a, b = self(pos[0]), self(pos[1])
            if any(isinstance(x, _NALogical) for x in (a, b)):
                raise NotImplementedError(f"`{fn}` of logical values with NAs not implemented")
            na = None
            if any(not isinstance(x, RMatrix) and _has_na(x) for x in (a, b)):
                if not self.na_logical:
                    # R gives NA there; ported for a subset= expression only (_subset_rows)
                    raise NotImplementedError(f"`{fn}` of missing values (R gives NA) not implemented")
                na = np.logical_or(*np.broadcast_arrays(_na_rows(a), _na_rows(b)))
            a = np.array(a.levels, dtype=object)[a.codes] if isinstance(a, RFactor) else a
            b = np.array(b.levels, dtype=object)[b.codes] if isinstance(b, RFactor) else b
            if isinstance(a, RMatrix) or isinstance(b, RMatrix):
                raise NotImplementedError("comparisons of matrices not implemented")
            if (a.dtype.kind in "UO") != (b.dtype.kind in "UO"):
                raise NotImplementedError("comparing character and numeric values not implemented")
            if a.dtype.kind in "UO" and fn not in ("==", "!="):
                raise NotImplementedError(f"`{fn}` on character values (locale collation) not implemented")
            _recycle_ok(a, b, fn)
            r = {"==": np.equal, "!=": np.not_equal, "<": np.less, ">": np.greater,
                 "<=": np.less_equal, ">=": np.greater_equal}[fn](a, b)
            return r if na is None else _NALogical(np.asarray(r, bool), na)
        if fn == "&" and len(args) == 2 and not named:      # (`|` is always an lme4 bar)
            a, b = self(pos[0]), self(pos[1])
            if not all(isinstance(x, np.ndarray) and x.dtype.kind == "b" for x in (a, b)):
                raise NotImplementedError(f"`{fn}` of non-logical values not implemented")
            _recycle_ok(a, b, fn)
            return a & b
        if fn in _MATH1 and len(pos) == 1 and not named:
            return _elementwise(_MATH1[fn], _numeric(self(pos[0]), fn))
        if fn == "log" and len(args) == 2 and (not named or set(named) == {"base"}):
            base = named.get("base", pos[1] if len(pos) == 2 else None)
            x = _numeric(self(pos[0]), "log")
            return _elementwise(_logbase, x, _numeric(self(base), "log"))
        if fn == "abs" and len(pos) == 1 and not named:
            x = _numeric(self(pos[0]), "abs")
            return np.abs(x.astype(np.int64) if x.dtype.kind == "b" else x)
        if fn in ("factor", "as.factor", "ordered") and len(pos) == 1 and not named:
            x = self(pos[0])
            if fn == "as.factor" and isinstance(x, RFactor):
                return x
            return r_factor(x, ordered=(fn == "ordered"))
        if fn == "cbind" and len(pos) == len(args):
            cols, cnames = [], []
            for nm, a in args:
                x = self(a)
                if isinstance(x, RFactor):
                    x = x.codes.astype(np.float64)
                if isinstance(x, RMatrix):
                    x = x.x
                cols.append(np.asarray(x, np.float64))
                cnames.append(nm if nm is not None else
                              (deparse(a) if isinstance(a, Sym) else ""))
            n = max(c.size for c in cols)
            cols = [np.full(n, c[0]) if c.size == 1 else c for c in cols]
            return RMatrix(np.column_stack(cols), cnames)
        if fn == "poly":
            return self.poly(e, pos, named)
        if fn == "scale" and len(pos) == 1 and not named:
            return _scale(_numeric(self(pos[0]), "scale"))
        if fn == "dummy":
            # lme4 dummy(f, levelsToKeep): model.frame evaluates it like any variable
            # (merge of Tracks I+J: reuse J's port, modular._dummy_columns)
            from .modular import _dummy_columns
            mats, names = _dummy_columns(deparse(e), self.data)
            return RMatrix(np.column_stack(mats), names)
        raise NotImplementedError(f"`{deparse(e)}`: function or operator `{fn}` in formulas "
                                  "not implemented")

    def poly(self, e, pos, named):
        if set(named) - {"degree", "raw"} or len(pos) > 2 or (len(pos) == 2 and "degree" in named):
            raise NotImplementedError(f"`{deparse(e)}`: poly() of several variables or with "
                                      "coefs/simple not implemented")
        x = _numeric(self(pos[0]), "poly")
        deg = self(pos[1] if len(pos) == 2 else named["degree"]) if (len(pos) == 2 or "degree" in named) \
            else np.array([1.0])
        raw = self(named["raw"]) if "raw" in named else np.array([False])
        if deg.size != 1 or raw.size != 1 or raw.dtype.kind != "b":
            raise ValueError(f"`{deparse(e)}`: invalid degree or raw")
        return _poly(x, int(deg[0]), bool(raw[0]))


def _scale(x: np.ndarray) -> RMatrix:
    """scale.default(x) (center = scale = TRUE) of a NA-free vector."""
    from .driver import _LD, _r_mean        # R's colMeans/sum accumulate in long double
    x = np.asarray(x, np.float64)
    if np.isnan(x).any():
        raise NotImplementedError("scale() of a variable with missing values (R: na.rm) not implemented")
    s = _LD(0)
    for v in x:
        s += v
    center = float(s / len(x))              # colMeans: LDOUBLE sum / n, one pass
    x = x - center
    s = _LD(0)
    for v in x:
        s += v * v                          # v^2 (R_POW: v * v), rsum in LDOUBLE
    sc = math.sqrt(float(s) / max(1, len(x) - 1))
    return RMatrix((x / sc)[:, None], None)


def _col_sums(Z: np.ndarray) -> np.ndarray:
    from .driver import _LD                 # colSums: LDOUBLE accumulation per column
    out = []
    for j in range(Z.shape[1]):
        s = _LD(0)
        for v in Z[:, j]:
            s += v
        out.append(float(s))
    return np.array(out)


def _poly(x: np.ndarray, degree: int, raw: bool) -> RMatrix:
    """stats::poly(x, degree, raw) for a vector x (fitting branch)."""
    from . import linpack
    from .driver import _r_mean
    if degree < 1:
        raise ValueError("'degree' must be at least 1")
    names = [str(k) for k in range(1, degree + 1)]
    if raw:
        return RMatrix(_elementwise(_r_pow, x[:, None], np.arange(1, degree + 1)[None, :]), names)
    if np.isnan(np.asarray(x, np.float64)).any():
        raise ValueError("missing values are not allowed in 'poly'")
    if degree >= len(np.unique(x)):
        raise ValueError("'degree' must be less than number of unique points")
    x = np.asarray(x, np.float64)
    xbar = _r_mean(x)
    x = x - xbar
    X = _elementwise(_r_pow, x[:, None], np.arange(0, degree + 1)[None, :])
    qr, rank, qraux, _ = linpack.dqrdc2(X, 1e-7)
    if rank < degree:
        raise ValueError("'degree' must be less than number of unique points")
    z = qr * np.eye(*qr.shape)
    Z = linpack.qr_qy(qr, rank, qraux, z)
    norm2 = _col_sums(Z * Z)
    Z = Z / np.sqrt(norm2)[None, :]
    return RMatrix(np.asfortranarray(Z[:, 1:]), names)


# ---- contrasts (R/contrast.R, R/contr.poly.R) ----------------------------------------------

def _contr_poly(n: int) -> tuple[np.ndarray, list[str]]:
    from . import linpack
    from .driver import _r_mean
    if n < 2:
        raise ValueError(f"contrasts not defined for {n - 1} degrees of freedom")
    if n > 95:
        raise ValueError(f"orthogonal polynomials cannot be represented accurately enough for {n - 1} degrees of freedom")
    scores = np.arange(1, n + 1)                       # integer 1:n
    y = scores - _r_mean(scores)                       # integer - double -> double
    X = _elementwise(_r_pow, y[:, None], (np.arange(n) * 1.0)[None, :])
    qr, rank, qraux, _ = linpack.dqrdc2(X, 1e-7)
    z = qr * np.eye(n)
    raw = linpack.qr_qy(qr, rank, qraux, z)
    from .driver import _LD
    nrm = []
    for j in range(n):
        s = _LD(0)
        for v in raw[:, j]:
            s += v * v                                 # sum(x^2), LDOUBLE
        nrm.append(math.sqrt(float(s)))
    Z = raw / np.array(nrm)[None, :]
    dn = [f"^{k}" for k in range(n)]
    dn[1:min(4, n)] = [".L", ".Q", ".C"][:min(3, n - 1)]
    return Z[:, 1:], dn[1:]


def contrast_matrix(f: RFactor, contrasts: bool) -> tuple[np.ndarray, list[str] | None]:
    """``contrasts(f, contrasts)`` as model.c evaluates it: (matrix, colnames or None)."""
    n = len(f.levels)
    if not contrasts:
        return np.eye(n), list(f.levels)                # .Diag(levels)
    ctr = f.contrasts
    if ctr is None:
        ctr = "contr.poly" if f.ordered else "contr.treatment"
    if not isinstance(ctr, str):
        m = np.asarray(ctr, dtype=np.float64)
        return m, None
    if ctr == "contr.treatment":
        return np.eye(n)[:, 1:], list(f.levels[1:])
    if ctr == "contr.SAS":
        return np.eye(n)[:, :-1], list(f.levels[:-1])
    if ctr == "contr.sum":
        m = np.eye(n)[:, :-1]
        m[-1, :] = -1.0
        return m, None
    if ctr == "contr.helmert":
        m = np.full((n, n - 1), -1.0)
        for i in range(n):
            for j in range(n - 1):
                if j + 1 <= i - 1:                       # col <= row - 2 (1-based)
                    m[i, j] = 0.0
                elif j + 1 == i:                         # col == row - 1
                    m[i, j] = float(i)
        return m, None
    if ctr == "contr.poly":
        return _contr_poly(n)
    raise NotImplementedError(f"contrast function '{ctr}' not implemented "
                              "(contr.treatment, contr.sum, contr.helmert, contr.SAS, contr.poly)")


def _set_contrasts(f: RFactor, value) -> RFactor:
    """``contrasts(f) <- value`` for a contr.* name or a numeric matrix."""
    if len(f.levels) < 2:
        raise ValueError("contrasts can be applied only to factors with 2 or more levels")
    if isinstance(value, str):
        cm = value
    else:
        m = np.asarray(value, dtype=np.float64)
        if m.ndim != 2 or m.shape[0] != len(f.levels):
            raise ValueError("wrong number of contrast matrix rows")
        if m.shape[1] < len(f.levels) - 1:
            raise NotImplementedError("a contrast matrix with fewer than nlevels - 1 columns "
                                      "(R completes it by qr) not implemented")
        cm = m[:, :len(f.levels) - 1]
    return RFactor(f.levels, f.codes, f.ordered, cm)


# ---- model.matrix (model.matrix.default + model.c modelmatrix) -------------------------------

def model_matrix(t: Terms, values: list, contrasts_arg: Mapping[str, Any] | None = None,
                 assign_out: list | None = None):
    """X and column names. ``values[i]`` is the model-frame value of t.variables[i].
    ``assign_out``: if a list, R's ``attr(X, "assign")`` is appended to it (Track M)."""
    nvar = len(t.varnames)
    data = list(values)
    is_f = [False] * nvar
    for i, v in enumerate(data):
        if i == t.response - 1 and t.response:
            continue
        if isinstance(v, np.ndarray) and v.dtype.kind in "UO":
            v = r_factor(v)                                  # character -> factor
        if isinstance(v, np.ndarray) and v.dtype.kind == "b":
            v = RFactor(["FALSE", "TRUE"], v.astype(np.int64))  # factor(x, levels = c(FALSE, TRUE))
        if isinstance(v, RFactor):
            is_f[i] = True
            if v.contrasts is None:
                v = _set_contrasts(v, "contr.poly" if v.ordered else "contr.treatment")
        data[i] = v
    for nm, ca in (contrasts_arg or {}).items():
        if nm not in t.varnames:
            warnings.warn(f"variable '{nm}' is absent, its contrast will be ignored")
            continue
        i = t.varnames.index(nm)
        if not isinstance(data[i], RFactor):
            raise ValueError("contrasts apply only to factors")
        data[i] = _set_contrasts(data[i], ca)

    nterms = len(t.terms)
    factors = t.factors.copy()
    nlevs = [len(v.levels) if isinstance(v, RFactor) else 0 for v in data]
    ncols = [v.x.shape[1] if isinstance(v, RMatrix) else 1 for v in data]
    if not t.intercept:
        done = False
        for j in range(nterms):
            for i in range(t.response, nvar):
                if nlevs[i] > 1 and factors[i, j] > 0:
                    factors[i, j] = 2
                    done = True
                    break
            if done:
                break
    contr = {}
    for i in range(nvar):
        if nlevs[i]:
            codes = set(factors[i, :].tolist())
            if 1 in codes:
                contr[i, 1] = contrast_matrix(data[i], True)
            if 2 in codes:
                contr[i, 2] = contrast_matrix(data[i], False)
    if t.response:
        for j in range(nterms):
            if factors[t.response - 1, j] and (factors[:, j] > 0).sum() == 1:
                raise NotImplementedError("the response on the right-hand side (R drops it "
                                          "with a warning) not implemented")
    n = _nrow(data[0])
    cols, names = [], []
    if t.intercept:
        cols.append(np.ones(n))
        names.append("(Intercept)")
    assign = [0] * len(cols)
    for j in range(nterms):
        tcols: list[np.ndarray] | None = None
        tnames: list[str] | None = None
        for i in range(nvar):
            fik = factors[i, j]
            if not fik:
                continue
            v = data[i]
            if isinstance(v, RFactor):
                cm, cn = contr[i, fik]
                vc = [cm[v.codes, k] for k in range(cm.shape[1])]
                vn = [t.varnames[i] + (cn[k] if cn is not None else str(k + 1))
                      for k in range(cm.shape[1])]
            else:
                x = v.x if isinstance(v, RMatrix) else v
                if isinstance(x, np.ndarray) and x.dtype.kind not in "biuf":
                    raise ValueError(f"variables of type '{x.dtype}' are not allowed in model matrices")
                x = np.asarray(x, np.float64)
                x2 = x if x.ndim == 2 else x[:, None]
                vc = [x2[:, k] for k in range(x2.shape[1])]
                cn = v.colnames if isinstance(v, RMatrix) else None
                if len(vc) > 1:
                    vn = [t.varnames[i] + (cn[k] if cn is not None else str(k + 1))
                          for k in range(len(vc))]
                else:
                    vn = [t.varnames[i]]
            if tcols is None:
                tcols, tnames = vc, vn
            else:                       # addfactor/addvar: column k*ncx + j = c_k * x_j
                tcols = [ck * xj for ck in vc for xj in tcols]
                tnames = [f"{a}:{b}" for b in vn for a in tnames]
        if not tcols:
            warnings.warn(f"problem with term {j + 1} in model.matrix: no columns are assigned")
            continue
        cols += tcols
        names += tnames
        assign += [j + 1] * len(tcols)
    if assign_out is not None:
        assign_out.extend(assign)
    if not cols:
        # R gives an n x 0 X and fits it. lme4's C++ leaves ldRX2 uninitialized then;
        # our core initializes it to 0 (owner decision E1, predModule.h change log).
        return np.zeros((_nrow(values[0]), 0), order="F"), names
    return np.asfortranarray(np.column_stack(cols)), names


def _bar_in_call(e, in_call: bool = False) -> bool:
    """True if a `|`/`||` sits inside a function call (not formula operators)."""
    if not isinstance(e, Call):
        return False
    if _is_bar(e):
        return in_call
    inner = in_call or e.fn not in ("+", "-", "*", "/", ":", "^", "%in%", "(")
    return any(_bar_in_call(a, inner) for _, a in e.args)


def _plus_operands(e) -> list:
    """Operands of the top-level ``+`` chain."""
    if isinstance(e, Call) and e.fn == "+" and len(e.args) == 2:
        return _plus_operands(e.arg(0)) + _plus_operands(e.arg(1))
    return [e]


# ---- the fixed part of lFormula ------------------------------------------------------------

@dataclass
class FixedPart:
    y: np.ndarray                      # model.response(fr), R type kept (int / double)
    X: np.ndarray                      # Fortran order
    X_colnames: list[str]
    offset: np.ndarray | None          # model.offset(fr); None = no offset (R NULL)
    n: int
    # ---- Track K (WP-DATA): the model frame's rows
    weights: np.ndarray | None = None  # model.weights(fr); None = no weights (R NULL)
    rows: np.ndarray | None = None     # 0-based data row of each frame row (subset, na.action)
    row_names: list[str] | None = None  # row.names(fr): data rows as R's "1".."N"
    na_action: "NaAction | None" = None  # attr(fr, "na.action"); None = R NULL


@dataclass
class NaAction:
    """R ``attr(fr, "na.action")``: class ``kind`` ("omit" / "exclude"), the
    omitted rows as 1-based positions in the frame before omission (``omit``,
    R's integer values) and their row names (``names``)."""
    kind: str
    omit: np.ndarray
    names: list[str]


def napredict(na: NaAction | None, x: np.ndarray) -> np.ndarray:
    """R ``napredict``/``naresid``: x unchanged, except for na.exclude: NA (nan)
    inserted at the omitted positions (stats naresid.exclude)."""
    if na is None or na.kind != "exclude":
        return x
    out = np.full(len(x) + len(na.omit), np.nan)
    keep = np.ones(len(out), bool)
    keep[na.omit - 1] = False
    out[keep] = x
    return out


_NA_ACTIONS = ("na.omit", "na.exclude", "na.fail")


def _extra(value, data: Mapping[str, Any], what: str) -> np.ndarray:
    """``weights=`` / ``offset=``: an R expression (str) evaluated in data, as
    model.frame evaluates its extras, or a 1-D numeric array (DESIGN, Track K)."""
    v = _Eval(data)(parse(value)) if isinstance(value, str) else np.asarray(value)
    if isinstance(v, (RFactor, RMatrix)) or v.ndim != 1 or v.dtype.kind not in "iuf":
        raise ValueError(f"'{what}' must be a numeric vector")
    return v


def _subset_rows(subset, data: Mapping[str, Any], N: int) -> np.ndarray:
    """R model.frame ``subset``: a logical vector (an R expression evaluated in data,
    or a bool array) selects rows; an NA selects an all-NA row (row -1 here; R's
    ``[.data.frame``). Integer arrays are **Python 0-based indices with numpy
    semantics** (owner decision E2, DESIGN D15): order and repeats kept, negative
    = from the end; row k then behaves as R's row k + 1 (names, repeats 1.1, ...)."""
    if not isinstance(subset, str):
        a = np.asarray(subset)
        if a.dtype.kind in "iu":
            if a.ndim != 1:
                raise ValueError(f"subset indices must be 1-D, got shape {a.shape}")
            bad = a[(a < -N) | (a >= N)]
            if bad.size:
                raise IndexError(f"subset index {int(bad[0])} is out of bounds for {N} rows")
            return np.where(a < 0, a + N, a).astype(np.int64)
        if a.dtype.kind == "f":
            raise TypeError("subset indices must be integers (Python 0-based) or a "
                            "boolean mask, not floats")
    v = _Eval(data, na_logical=True)(parse(subset)) if isinstance(subset, str) else np.asarray(subset)
    na = None
    if isinstance(v, _NALogical):
        v, na = v.values, v.na
    if not (isinstance(v, np.ndarray) and v.dtype.kind == "b"):
        # an R expression giving numbers would be R's 1-based indices (it is R code);
        # shortcut: not supported, pass a Python index array or a logical expression
        raise NotImplementedError("subset= as an R expression must be logical; for row "
                                  "indices pass a Python (0-based) integer array")
    if v.shape != (N,):
        # shortcut: R recycles a shorter logical subset; length N only
        raise NotImplementedError(f"a logical subset of length {v.size} != {N} rows (R recycles) "
                                  "not implemented")
    if na is None:
        return np.flatnonzero(v)
    return np.where(na, -1, np.arange(N))[v | na]


def model_frame(formula: str, data: Mapping[str, Any], fixed_only: bool = False) -> dict:
    """R ``m@frame`` / ``model.frame(m, fixed.only=)``: one column per variable of
    ``subbars(formula)`` (or of the fixed formula), named as R deparses it, response
    first. Plain names are returned as the user gave them (D9 B1); expressions
    (``log(Days)``, ``I(...)``) evaluated as model.frame does. (Merge of Tracks
    H+I: H stored the frame by term label, I made terms expressions.)"""
    form = no_specials_(parse(formula))
    fr_terms = terms_formula(subbars(form), list(data.keys()))
    ev = _Eval(data)
    frame = {nm: (np.asarray(data[v.name]) if isinstance(v, Sym) else ev(v))
             for v, nm in zip(fr_terms.variables, fr_terms.varnames)}
    if not fixed_only:
        return frame
    return {nm: frame[nm] for nm in frame_varnames(formula, list(frame), fixed_only=True)}


def frame_varnames(formula: str, framenames: list[str], fixed_only: bool = False) -> list[str]:
    """Names of the model-frame variables (R deparse), response first; with
    ``fixed_only`` those of ``nobars(formula)`` (R ``model.frame(m, fixed.only=TRUE)``)."""
    form = no_specials_(parse(formula))
    fr_terms = terms_formula(subbars(form), framenames)
    if not fixed_only:
        return fr_terms.varnames
    rhs = nobars_(form.arg(1))
    fixedform = Call("~", ((None, form.arg(0)), (None, Num(1.0) if rhs is None else rhs)))
    return terms_formula(fixedform, fr_terms.varnames).varnames


def fixed_part(formula: str, data: Mapping[str, Any],
               contrasts: Mapping[str, Any] | None = None, subset=None, weights=None,
               offset=None, na_action: str = "na.omit",
               assign_out: dict | None = None,
               allow_matrix: bool = False) -> FixedPart:
    """model.response / model.offset / model.weights / model.matrix(nobars(formula),
    fr, contrasts) as lme4 2.0-6 mkFormula computes them, with
    ``fr <- model.frame(subbars(formula), data, subset, weights, na.action, offset,
    drop.unused.levels = TRUE)``: every variable is evaluated on all of data, then
    rows are subset, then NA rows dropped (R's order: poly()/scale() see all rows).
    ``assign_out`` (Track M, anova): receives attr(X, "assign") and term labels."""
    if na_action not in _NA_ACTIONS:
        raise NotImplementedError(f"na_action={na_action!r} not implemented "
                                  f"(one of {', '.join(_NA_ACTIONS)})")
    form = parse(formula)
    if not (isinstance(form, Call) and form.fn == "~" and len(form.args) == 2):
        raise NotImplementedError(f"one-sided formulas (no response) not implemented; got {formula!r}")
    form = no_specials_(form)
    if "||" in _all_names(form) and "." in _all_names(form):
        raise NotImplementedError("'.' together with '||' terms not implemented")
    for t in _plus_operands(form.arg(1)):
        if not {"|", "||"} & _all_names(t) or (isinstance(t, Call) and t.fn == "(" and _is_bar(t.arg(0))):
            continue
        if _bar_in_call(t):
            # lme4 (findbars) takes any `|` for a random-effects term and stops later
            raise ValueError(f"`|` outside a random-effects term `(lhs | g)`: `{deparse(t)}` "
                             "(lme4 reads it as a grouping-factor bar and stops)")
        # e.g. `x + (1|g) - 1`: modular.parse_formula only finds bars joined by `+`
        raise NotImplementedError(f"a random-effects term not joined by `+` (`{deparse(t)}`) "
                                  "not implemented")
    # model frame: variables of subbars(formula), '.' = data columns
    fr_terms = terms_formula(subbars(form), list(data.keys()))
    fr_names = fr_terms.varnames
    ev = _Eval(data)

    # fixed formula: RHS <- nobars(RHS); '.' expands to the frame's columns
    rhs = nobars_(form.arg(1))
    fixedform = Call("~", ((None, form.arg(0)), (None, Num(1.0) if rhs is None else rhs)))
    if "." in _all_names(fixedform) and any(not isinstance(v, Sym) for v in fr_terms.variables):
        raise NotImplementedError("'.' in a formula that also has non-name variables not implemented")
    t = terms_formula(fixedform, fr_names)
    for nm in t.varnames:
        if nm not in fr_names:
            raise ValueError("model frame and formula mismatch in model.matrix()")
    # every frame variable is evaluated by model.frame (errors / lengths), on all rows;
    # extras (weights), (offset) after the variables, in R's match_vars order
    vals = {nm: ev(v) for v, nm in zip(fr_terms.variables, fr_names)}
    if weights is not None:
        vals["(weights)"] = _extra(weights, data, "weights")
    if offset is not None:
        vals["(offset)"] = _extra(offset, data, "offset")
    N = _nrow(vals[fr_names[0]])
    for nm, v in vals.items():
        if _nrow(v) != N:
            raise ValueError(f"variable lengths differ (found for '{nm}')")   # model.frame
    # C_modelframe: data[subset, , drop = FALSE], then na.action (na.omit.data.frame)
    rows = np.arange(N) if subset is None else _subset_rows(subset, data, N)
    na_sub = rows < 0               # an NA in subset: an all-NA row (named NA, NA.1, ...),
    vals = {nm: _take(v, np.where(na_sub, 0, rows)) for nm, v in vals.items()}  # always omitted
    k = np.cumsum(na_sub) - 1
    row_names = [(f"NA.{k[j]}" if k[j] else "NA") if r < 0 else str(r + 1)
                 for j, r in enumerate(rows)]
    if len(set(row_names)) != len(row_names):       # [.data.frame: repeated rows (E2)
        from .accessors import make_unique
        row_names = make_unique(row_names)
    omit = na_sub.copy()
    for v in vals.values():
        omit |= _na_rows(v)
    na = None
    if omit.any():
        if na_action == "na.fail":
            raise ValueError("missing values in object")
        out = np.flatnonzero(omit)
        na = NaAction(na_action[3:], out + 1, [row_names[i] for i in out])
        keep = np.flatnonzero(~omit)
        vals = {nm: _take(v, keep) for nm, v in vals.items()}
        rows, row_names = rows[keep], [row_names[i] for i in keep]
    vals = {nm: _drop_unused(v) if isinstance(v, RFactor) else v for nm, v in vals.items()}
    n = len(rows)
    if n == 0:
        raise ValueError("0 (non-NA) cases")
    # model.response
    y = vals[fr_names[0]]
    if isinstance(y, RMatrix):
        if allow_matrix and y.x.shape[1] == 2:
            y = y.x                                    # binomial cbind(successes, failures)
        elif y.x.shape[1] == 1:
            y = y.x[:, 0]
        else:
            raise NotImplementedError("matrix responses not implemented")
    if isinstance(y, RFactor) or y.dtype.kind not in "biuf":
        raise ValueError("response must be numeric")         # mkRespMod
    if y.dtype.kind == "b":
        y = y.astype(np.int64)                               # mkRespMod: as.integer(y)
    # model.offset(fr): fr$"(offset)" (else 0 if there are offset() terms) + each
    # offset() variable, in variable order
    off = vals.get("(offset)")
    off = None if off is None else np.asarray(off, np.float64)
    for i in fr_terms.offset:
        o = vals[fr_names[i]]
        if isinstance(o, RFactor) or isinstance(o, RMatrix) or o.dtype.kind not in "biuf":
            raise ValueError("'offset' must be numeric")
        off = (0.0 if off is None else off) + np.asarray(o, np.float64)
    assign = None if assign_out is None else []
    kw = {} if assign is None else {"assign_out": assign}
    X, names = model_matrix(t, [vals[nm] for nm in t.varnames], contrasts, **kw)
    if assign_out is not None:     # Track M (anova): attr(X, "assign"), term.labels
        assign_out.update(assign=assign, term_labels=list(t.term_labels))
    return FixedPart(y, X, names, off, n, vals.get("(weights)"), rows, row_names, na)
