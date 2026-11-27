"""R's number formatting and printing primitives, ported for the printed text of
``summary``/``print`` (Track H). Sources: R 4.5.3 src/nmath/fround.c (round),
src/main/format.c (scientific, formatReal), printutils.c (EncodeReal0),
paste.c (do_format), printvector.c (printNamedVector), printarray.c
(printMatrix, character), character.c (stripchars = abbreviate), base R
format.R / character.R, stats quantile.R / anova.R (printCoefmat). Defaults are
R's: options(digits = 7, width = 80, scipen = 0), print.gap 1, OutDec ".".
Only finite and NaN doubles (no NA_real_/Inf handling beyond R's widths).
"""
from __future__ import annotations

import math
import re

import numpy as np

_LD = np.longdouble
_TBL = [_LD(1)]
for _k in range(1, 28):                 # 1e0..1e27, exact in x87 long double (KP_MAX 27)
    _TBL.append(_TBL[-1] * _LD(10))
_KP_MAX = 27
_LOG10_2 = math.log10(2.0)


def _pow_di(x: float, n: int) -> float:
    """R_pow_di (arithmetic.c)."""
    xn = 1.0
    neg = n < 0
    n = -n if neg else n
    while True:
        if n & 1:
            xn *= x
        n >>= 1
        if n:
            x *= x
        else:
            break
    return 1.0 / xn if neg else xn


def fround(x: float, digits: float) -> float:
    """R ``round(x, digits)`` (nmath/fround.c, R >= 4.0.0)."""
    if math.isnan(x) or math.isnan(digits):
        return x + digits
    if not math.isfinite(x):
        return x
    if digits > 308 + 15 or x == 0.0:
        return x
    if digits < -308:
        return 0.0
    if digits == 0.0:
        return float(np.rint(x))                  # nearbyint
    dig = int(math.floor(digits + 0.5))
    sgn = 1.0
    if x < 0.0:
        sgn, x = -1.0, -x
    l10x = _LOG10_2 * (0.5 + (math.frexp(x)[1] - 1))   # logb(x)
    if l10x + dig > 15:
        return sgn * x
    if dig <= 308:
        pow10 = _pow_di(10.0, dig)
        x10 = x * pow10
        i10 = math.floor(x10)
        xd = i10 / pow10
        xu = math.ceil(x10) / pow10
    else:
        e10 = dig - 308
        p10, pow10 = _pow_di(10.0, e10), _pow_di(10.0, 308)
        x10 = (x * pow10) * p10
        i10 = math.floor(x10)
        xd = i10 / pow10 / p10
        xu = math.ceil(x10) / pow10 / p10
    du, dd = xu - x, x - xd
    return sgn * (xu if (du < dd or (math.fmod(i10, 2.0) == 1 and du == dd)) else xd)


def rround(x, digits: float):
    """Vectorised ``round`` (array or scalar)."""
    if np.ndim(x) == 0:
        return fround(float(x), digits)
    return np.array([fround(float(v), digits) for v in np.ravel(x, order="F")]).reshape(
        np.shape(x), order="F")


def _scientific(x: float, digits: int):
    """format.c scientific(): (neg, kpower, nsig, roundingwidens)."""
    if x == 0.0:
        return 0, 0, 1, False
    neg, r = (1, -x) if x < 0 else (0, x)
    if digits >= 16:
        s = "%#.*e" % (digits - 1, r)
        kpower = int(s[digits + 1:].lstrip("e"))
        i = digits
        while i >= 2 and s[i] == "0":
            i -= 1
        return neg, kpower, i, False
    kp = int(math.floor(math.log10(r))) - digits + 1
    r_prec = _LD(r)
    if abs(kp) <= _KP_MAX:
        if kp > 0:
            r_prec /= _TBL[kp]
        elif kp < 0:
            r_prec *= _TBL[-kp]
    else:
        r_prec /= np.power(_LD(10), _LD(kp))          # powl
    if r_prec < _TBL[digits - 1]:
        r_prec *= _LD(10)
        kp -= 1
    alpha = float(np.rint(r_prec))                    # nearbyintl
    nsig = digits
    for _ in range(digits):
        alpha /= 10.0
        if alpha == math.floor(alpha):
            nsig -= 1
        else:
            break
    if nsig == 0 and digits > 0:
        nsig = 1
        kp += 1
    kpower = kp + digits - 1
    rgt = min(max(digits - kpower, 0), _KP_MAX)
    fuzz = 0.5 / float(_TBL[rgt])
    widens = 0 < kpower <= _KP_MAX and _LD(r) < _TBL[kpower] - _LD(fuzz)
    return neg, kpower, nsig, bool(widens)


def formatReal(x, digits: int = 7, nsmall: int = 0, scipen: int = 0) -> tuple[int, int, int]:
    """format.c formatReal: common (w, d, e) for the values ``x``."""
    naflag = nanflag = posinf = neginf = False
    neg = 0
    mnl, mxl, rgt, mxsl, mxns = 2**31, -2**31, -2**31, -2**31, -2**31
    for v in np.ravel(x, order="F"):
        v = float(v)
        if not math.isfinite(v):
            if math.isnan(v):
                nanflag = True
            elif v > 0:
                posinf = True
            else:
                neginf = True
            continue
        neg_i, kpower, nsig, widens = _scientific(v, digits)
        left = kpower + 1
        if widens:
            left -= 1
        sleft = neg_i + (1 if left <= 0 else left)
        right = nsig - left
        if neg_i:
            neg = 1
        rgt, mxl, mnl = max(rgt, right), max(mxl, left), min(mnl, left)
        mxsl, mxns = max(mxsl, sleft), max(mxns, nsig)
    if digits == 0:
        rgt = 0
    if mxl < 0:
        mxsl = 1 + neg
    if rgt < 0:
        rgt = 0
    wF = mxsl + rgt + (rgt != 0)
    e = 2 if (mxl > 100 or mnl <= -99) else 1
    if mxns != -2**31:
        d = mxns - 1
        w = neg + (d > 0) + d + 4 + e
        if wF <= w + scipen:
            e = 0
            if nsmall > rgt:
                rgt = nsmall
                wF = mxsl + rgt + (rgt != 0)
            d, w = rgt, wF
    else:
        w = d = e = 0
    if nanflag and w < 3:
        w = 3
    if posinf and w < 3:
        w = 3
    if neginf and w < 4:
        w = 4
    return w, d, e


def encodeReal(x: float, w: int, d: int, e: int) -> str:
    """printutils.c EncodeReal0 (OutDec ".")."""
    x = float(x)
    if x == 0.0:
        x = 0.0                                       # no "-0"
    if math.isnan(x):
        return "%*s" % (w, "NaN")
    if math.isinf(x):
        return "%*s" % (w, "Inf" if x > 0 else "-Inf")
    if e:
        return ("%#*.*e" if d else "%*.*e") % (w, d, x)
    return "%*.*f" % (w, d, x)


def format_num(x, digits: int = 7, nsmall: int = 0, width: int = 0) -> np.ndarray:
    """``format(x, digits = digits, nsmall = nsmall)`` of a double vector or
    matrix (common width; shape kept, column-major like R)."""
    a = np.asarray(x, dtype=np.float64)
    w, d, e = formatReal(a, digits, nsmall)
    w = max(w, width)
    out = np.array([encodeReal(v, w, d, e) for v in a.ravel(order="F")], dtype=object)
    return out.reshape(a.shape, order="F")


def format_int(x) -> list[str]:
    """``format()`` of an integer vector: common width, right-justified."""
    s = [str(int(v)) for v in x]
    w = max((len(t) for t in s), default=0)
    return [t.rjust(w) for t in s]


def format_str(x, justify: str = "left") -> list[str]:
    """``format()`` of a character vector (default justify = "left")."""
    w = max((len(t) for t in x), default=0)
    return [t.ljust(w) if justify == "left" else t.rjust(w) for t in x]


def zapsmall(x, digits: int = 7):
    """base ``zapsmall(x, digits)``."""
    a = np.asarray(x, dtype=np.float64)
    if np.all(np.isnan(a)):
        return a
    mx = float(np.max(np.abs(a[~np.isnan(a)])))
    return rround(a, max(0.0, digits - math.log10(mx)) if mx > 0 else digits)


def quantile7(x, probs=(0.0, 0.25, 0.5, 0.75, 1.0)) -> np.ndarray:
    """stats ``quantile(x, probs, type = 7)`` (fuzz 0)."""
    xs = np.sort(np.asarray(x, dtype=np.float64))
    n = len(xs)
    out = []
    for p in probs:
        index = 1 + max(n - 1, 0) * p
        lo, hi = math.floor(index), math.ceil(index)
        qs = xs[lo - 1]
        if index > lo and xs[hi - 1] != qs:
            h = index - lo
            qs = (1 - h) * qs + h * xs[hi - 1]
        out.append(float(qs))
    return np.array(out)


def print_named(values: list[str], names: list[str], gap: int = 1, width: int = 80) -> str:
    """printNamedVector for already-formatted (character) values, quote = FALSE:
    names and values right-justified in a common field, wrapped at ``width``."""
    n = len(values)
    w = max([len(v) for v in values] + [len(s) for s in names] + [0])
    per = max(width // (w + gap), 1)
    lines = []
    for i in range(0, n, per):
        lines.append("".join(s.rjust(w) + " " * gap for s in names[i:i + per]))
        lines.append("".join(v.rjust(w) + " " * gap for v in values[i:i + per]))
    return "\n".join(lines) + "\n"


def print_named_real(x, names: list[str], digits: int = 7, gap: int = 1, width: int = 80) -> str:
    """``print(<named double vector>, digits = digits)``."""
    return print_named(list(format_num(x, digits)), names, gap, width)


def print_matrix(M, rownames: list[str] | None, colnames: list[str] | None,
                 right: bool = False, gap: int = 1, width: int = 80) -> str:
    """printStringMatrix with quote = FALSE (``print(<character matrix>)``).
    ``M``: list of rows of strings."""
    r = len(M)
    c = len(M[0]) if r else len(colnames or [])
    if rownames is not None:
        rlabw = max((len(s) for s in rownames), default=0)
    else:
        rlabw = len(str(r + 1)) + 3
    w = []
    for j in range(c):
        wj = max((len(M[i][j]) for i in range(r)), default=0)
        clabw = len(colnames[j]) if colnames is not None else len(str(j + 1)) + 3
        w.append(max(wj, clabw))

    def rowlab(i):
        if rownames is not None:
            return rownames[i].ljust(rlabw)
        lab = f"[{i + 1},]"
        return lab.rjust(rlabw)

    def collab(j):
        lab = colnames[j] if colnames is not None else f"[,{j + 1}]"
        return " " * gap + (lab.rjust(w[j]) if right else lab.ljust(w[j]))

    out, jmin = "", 0
    if c == 0:
        return " " * rlabw + "".join("\n" + rowlab(i) for i in range(r)) + "\n"
    while jmin < c:
        wd, jmax = rlabw, jmin
        while True:
            wd += w[jmax] + gap
            jmax += 1
            if not (jmax < c and wd + w[jmax] + gap < width):
                break
        out += " " * rlabw + "".join(collab(j) for j in range(jmin, jmax))
        for i in range(r):
            out += "\n" + rowlab(i) + "".join(
                " " * gap + (M[i][j].rjust(w[j]) if right else M[i][j].ljust(w[j]))
                for j in range(jmin, jmax))
        out += "\n"
        jmin = jmax
    return out


def _stripchars(s: str, minlen: int, usecl: bool = True) -> str:
    """character.c stripchars() for ASCII input (C-buffer semantics kept)."""
    b = list(s) + ["\0"] * (len(s) + 2)

    def slen():
        return b.index("\0")

    def cpy(i):                                     # mystrcpy(s + i, s + i + 1)
        L = slen()
        b[i:L] = b[i + 1:L + 1]

    def sp(i):
        return b[i] != "\0" and b[i].isspace()

    def lc_vowel(i):
        return b[i] in "aeiou" and b[i] != "\0"

    def first(i):
        return sp(i - 1)

    def last(i):
        return not sp(i - 1) and (b[i + 1] == "\0" or sp(i + 1))

    def islower(i):
        return "a" <= b[i] <= "z"

    nspace = 0
    done = slen() < minlen
    if not done:
        j = 1
        for i in range(slen() - 1, 0, -1):
            if sp(i):
                if j:
                    b[i] = "\0"
                else:
                    nspace += 1
            else:
                j = 0
            if slen() - nspace <= minlen:
                done = True
                break
    passes = []
    if usecl:
        passes = [lambda i: lc_vowel(i) and last(i), lambda i: lc_vowel(i) and not first(i),
                  lambda i: islower(i) and last(i), lambda i: islower(i) and not first(i)]
    passes.append(lambda i: not first(i) and not sp(i))
    for cond in passes:
        if done:
            break
        for i in range(slen() - 1, 0, -1):
            if cond(i):
                cpy(i)
            if slen() - nspace <= minlen:
                done = True
                break
    upper = slen()
    if upper > minlen:
        for i in range(upper - 1, 0, -1):
            if sp(i):
                cpy(i)
    return "".join(b[:slen()])


def abbreviate(names: list[str], minlength: int = 4) -> list[str]:
    """base ``abbreviate(names, minlength)`` (method "left.kept", strict FALSE)."""
    if minlength <= 0:
        return [""] * len(names)
    names = [re.sub(r"^ +", "", re.sub(r" +$", "", s)) for s in names]
    if any(not s.isascii() for s in names):
        raise NotImplementedError("abbreviate() of non-ASCII names")
    old = names
    uniq = list(dict.fromkeys(names))
    x = list(uniq)
    dup2 = [True] * len(uniq)
    these = list(uniq)
    while True:
        ans = [s if len(s) <= minlength else _stripchars(s, minlength) for s in these]
        it = iter(ans)
        x = [next(it) if d else v for v, d in zip(x, dup2)]
        seen, dup = set(), []
        for v in x:
            dup.append(v in seen)
            seen.add(v)
        if not any(dup):
            break
        minlength += 1
        dupvals = {v for v, d in zip(x, dup) if d}
        dup2 = [d or v in dupvals for v, d in zip(x, dup)]
        these = [u for u, d in zip(uniq, dup2) if d]
    return [x[uniq.index(s)] for s in old]


def cat_fill(*items: str, width: int = 80) -> str:
    """``cat(..., fill = TRUE)`` of character items (R 4.5.3 builtin.c do_cat):
    the separator is written first, then a newline if the next item would pass
    ``width`` (so a wrapped line keeps its trailing space)."""
    out, w = "", 0
    for k, p in enumerate(items):
        if k > 0:
            out += " "
            if w + len(p) + 1 > width:
                out, w = out + "\n", 0
        out += p
        w += len(p) + 1
    return out + "\n"


def cat_num(x: float, digits: int = 7) -> str:
    """How ``cat()`` writes one double (formatReal of that value alone)."""
    w, d, e = formatReal([x], digits)
    return encodeReal(x, w, d, e)
