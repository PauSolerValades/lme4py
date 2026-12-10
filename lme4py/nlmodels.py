"""R 4.5.3's ``stats`` selfStart models (src/library/stats/R/zzModels.R), the model
functions only: value and ``"gradient"`` attribute, operation for operation as R
evaluates them (Track N1, DESIGN D39). Read from R as ``deparse(SSlogis)`` etc.

Each ``SSx(*args)`` takes the evaluated arguments (numbers or equal-length / length-1
arrays, R's recycling) and returns ``(value, gradient)``; ``gradient`` is n x k with
columns in R's parameter order (``SELF_START[name].pnames``). R gives the gradient
only when every parameter argument is a name (``.actualArgs``); ``nlmer`` checks that
and names the columns by the actual arguments.

Bits: ``+ - * /`` are IEEE (R and numpy agree); ``exp``/``log``/``^`` go through libm
per element as R's do (numpy's SIMD exp/log differ, pitfall 115; ``^`` is R_POW).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np


def _map(f, x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.fromiter((f(v) for v in x.ravel().tolist()), np.float64, x.size).reshape(x.shape)


_RNAN = -math.nan      # R_NaN = 0.0/0.0: x86's default NaN has the sign bit (pitfall 129)


def _exp1(x: float) -> float:
    """R's exp() (arithmetic.c math1): libm exp; a NaN argument is returned as is."""
    if x != x:
        return x
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _log1(x: float) -> float:
    """R_log: log(x) for x > 0, -Inf at 0, R_NaN below (R also warns "NaNs produced");
    a NaN argument is returned as is (math1)."""
    if x > 0:
        return math.log(x)
    return -math.inf if x == 0 else (x if x != x else _RNAN)


def _pow1(x: float, y: float) -> float:
    """R_POW (arithmetic.c): x * x for y == 2, else R_pow (R 4.5.3 arithmetic.c)."""
    if y == 2.0:
        return x * x
    if x == 1.0 or y == 0.0:
        return 1.0
    if x == 0.0:
        return 0.0 if y > 0 else (math.inf if y < 0 else y)
    if math.isfinite(x) and math.isfinite(y):
        try:
            return math.pow(x, y)
        except ValueError:
            return _RNAN                               # glibc pow(<0, non-integer): 0/0
        except OverflowError:                          # pow() returns +-HUGE_VAL
            return -math.inf if x < 0 and y == math.floor(y) and math.fmod(y, 2.0) != 0 \
                else math.inf
    if math.isnan(x) or math.isnan(y):
        return x + y
    if not math.isfinite(x):
        if x > 0:
            return 0.0 if y < 0 else math.inf
        if math.isfinite(y) and y == math.floor(y):
            return 0.0 if y < 0 else (x if math.fmod(y, 2.0) != 0 else -x)
    if not math.isfinite(y) and x >= 0:
        if y > 0:
            return math.inf if x >= 1 else 0.0
        return math.inf if x < 1 else 0.0
    return _RNAN


def r_exp(x) -> np.ndarray:
    return _map(_exp1, x)


def r_log(x) -> np.ndarray:
    return _map(_log1, x)


def r_pow(x, y) -> np.ndarray:
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    return np.fromiter((_pow1(a, b) for a, b in zip(x.ravel().tolist(), y.ravel().tolist())),
                       np.float64, x.size).reshape(x.shape)


def _f(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _quiet(f):
    """R's arithmetic is silent on inf/NaN results; numpy's would warn (pitfall 93)."""
    def g(*args):
        with np.errstate(all="ignore"):
            return f(*args)
    g.__name__, g.__doc__ = f.__name__, f.__doc__
    return g


def _grad(value: np.ndarray, *cols) -> np.ndarray:
    """``.grad <- array(0, c(length(.value), k)); .grad[, j] <- col_j`` (recycled)."""
    g = np.zeros((np.size(value), len(cols)))
    for j, c in enumerate(cols):
        g[:, j] = c
    return g


# ---- the ten models (R 4.5.3 deparse; comments: R's statements) ---------------------

@_quiet
def SSasymp(input, Asym, R0, lrc):
    input, Asym, R0, lrc = map(_f, (input, Asym, R0, lrc))
    e1 = R0 - Asym                                   # .expr1 <- R0 - Asym
    e2 = r_exp(lrc)                                  # .expr2 <- exp(lrc)
    e5 = r_exp((-e2) * input)                        # .expr5 <- exp(((-.expr2) * input))
    value = Asym + (e1 * e5)
    return value, _grad(value, 1 - e5, e5, -(e1 * (e5 * (e2 * input))))


@_quiet
def SSasympOff(input, Asym, lrc, c0):
    input, Asym, lrc, c0 = map(_f, (input, Asym, lrc, c0))
    e1 = r_exp(lrc)
    e3 = input - c0
    e5 = r_exp((-e1) * e3)
    e6 = 1 - e5
    value = Asym * e6
    return value, _grad(value, e6, Asym * (e5 * (e1 * e3)), -(Asym * (e5 * e1)))


@_quiet
def SSasympOrig(input, Asym, lrc):
    input, Asym, lrc = map(_f, (input, Asym, lrc))
    e1 = r_exp(lrc)
    e4 = r_exp((-e1) * input)
    e5 = 1 - e4
    value = Asym * e5
    return value, _grad(value, e5, Asym * (e4 * (e1 * input)))


@_quiet
def SSbiexp(input, A1, lrc1, A2, lrc2):
    input, A1, lrc1, A2, lrc2 = map(_f, (input, A1, lrc1, A2, lrc2))
    e1 = r_exp(lrc1)
    e4 = r_exp((-e1) * input)
    e6 = r_exp(lrc2)
    e9 = r_exp((-e6) * input)
    value = (A1 * e4) + (A2 * e9)
    return value, _grad(value, e4, -(A1 * (e4 * (e1 * input))), e9,
                        -(A2 * (e9 * (e6 * input))))


@_quiet
def SSfol(Dose, input, lKe, lKa, lCl):
    Dose, input, lKe, lKa, lCl = map(_f, (Dose, input, lKe, lKa, lCl))
    e4 = Dose * r_exp((lKe + lKa) - lCl)
    e5 = r_exp(lKe)
    e8 = r_exp(-e5 * input)
    e9 = r_exp(lKa)
    e12 = r_exp(-e9 * input)
    e14 = e4 * (e8 - e12)
    e15 = e9 - e5
    e16 = e14 / e15
    e23 = r_pow(e15, 2.0)                            # .expr15^2
    value = e16
    return value, _grad(value,
                        (e14 - e4 * (e8 * (e5 * input))) / e15 + e14 * e5 / e23,
                        (e14 + e4 * (e12 * (e9 * input))) / e15 - e14 * e9 / e23,
                        -e16)


@_quiet
def SSfpl(input, A, B, xmid, scal):
    input, A, B, xmid, scal = map(_f, (input, A, B, xmid, scal))
    e1 = B - A
    e2 = xmid - input
    e_2 = e2 / scal                                  # .e2 <- .expr2/scal
    e4 = r_exp(e_2)
    e5 = 1 + e4
    value = A + e1 / e5
    e8 = 1 / e5
    e13 = r_pow(e5, 2.0)
    xm = e1 * e4 / scal / e13
    return value, _grad(value, 1 - e8, e8, -xm, xm * e_2)


@_quiet
def SSgompertz(x, Asym, b2, b3):
    x, Asym, b2, b3 = map(_f, (x, Asym, b2, b3))
    e2 = r_pow(b3, x)
    e4 = r_exp(-b2 * e2)
    value = Asym * e4
    return value, _grad(value, e4, -Asym * (e4 * e2),
                        -Asym * (e4 * (b2 * (r_pow(b3, x - 1) * x))))


@_quiet
def SSlogis(input, Asym, xmid, scal):
    input, Asym, xmid, scal = map(_f, (input, Asym, xmid, scal))
    e1 = xmid - input
    e_2 = e1 / scal
    e3 = r_exp(e_2)
    e4 = 1 + e3
    value = Asym / e4
    e10 = r_pow(e4, 2.0)
    xm = Asym * e3 / scal / e10
    return value, _grad(value, 1 / e4, -xm, xm * e_2)


@_quiet
def SSmicmen(input, Vm, K):
    input, Vm, K = map(_f, (input, Vm, K))
    e1 = Vm * input
    e2 = K + input
    value = e1 / e2
    return value, _grad(value, input / e2, -(e1 / r_pow(e2, 2.0)))


@_quiet
def SSweibull(x, Asym, Drop, lrc, pwr):
    x, Asym, Drop, lrc, pwr = map(_f, (x, Asym, Drop, lrc, pwr))
    e1 = r_exp(lrc)
    e3 = r_pow(x, pwr)
    ee = e1 * e3
    e5 = r_exp(-ee)
    De = Drop * e5
    value = Asym - De
    g_lrc = De * ee
    return value, _grad(value, 1.0, -e5, g_lrc, g_lrc * r_log(x))


@dataclass(frozen=True)
class SelfStart:
    """A selfStart model: R's formal arguments, its parameters (= gradient columns,
    R's ``attr(, "pnames")``) and the value + gradient function."""
    name: str
    formals: tuple[str, ...]
    pnames: tuple[str, ...]
    fn: Callable


SELF_START = {s.name: s for s in (
    SelfStart("SSasymp", ("input", "Asym", "R0", "lrc"), ("Asym", "R0", "lrc"), SSasymp),
    SelfStart("SSasympOff", ("input", "Asym", "lrc", "c0"), ("Asym", "lrc", "c0"), SSasympOff),
    SelfStart("SSasympOrig", ("input", "Asym", "lrc"), ("Asym", "lrc"), SSasympOrig),
    SelfStart("SSbiexp", ("input", "A1", "lrc1", "A2", "lrc2"), ("A1", "lrc1", "A2", "lrc2"),
              SSbiexp),
    SelfStart("SSfol", ("Dose", "input", "lKe", "lKa", "lCl"), ("lKe", "lKa", "lCl"), SSfol),
    SelfStart("SSfpl", ("input", "A", "B", "xmid", "scal"), ("A", "B", "xmid", "scal"), SSfpl),
    SelfStart("SSgompertz", ("x", "Asym", "b2", "b3"), ("Asym", "b2", "b3"), SSgompertz),
    SelfStart("SSlogis", ("input", "Asym", "xmid", "scal"), ("Asym", "xmid", "scal"), SSlogis),
    SelfStart("SSmicmen", ("input", "Vm", "K"), ("Vm", "K"), SSmicmen),
    SelfStart("SSweibull", ("x", "Asym", "Drop", "lrc", "pwr"), ("Asym", "Drop", "lrc", "pwr"),
              SSweibull),
)}
