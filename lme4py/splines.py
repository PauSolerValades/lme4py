"""R's splines package (R 4.5.3 src/library/splines: R/splineClasses.R,
src/splines.c) as profile() uses it (Track O): ``interpSpline`` (natural cubic
interpolation spline, B-spline design solved by LAPACK dgesv as R's ``solve``),
``polySpline``, ``backSpline`` (monotone inverse) and ``predict`` for the
polynomial forms. The C (spline_basis, spline_value) is ported statement by
statement; R builds it without FMA contraction, so Python doubles give R's bits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .modular import _r_pow
from .rlapack import solve


@dataclass
class PolySpline:
    """R ``polySpline`` (``natural``: class ``npolySpline``, linear extrapolation
    outside the knots; else NA there): ``knots`` and ``coefficients`` (one row
    per knot: constant, linear, quadratic, cubic)."""
    knots: np.ndarray
    coefficients: np.ndarray
    natural: bool = False


# ---- splines.c -------------------------------------------------------------------

class _Spl:
    def __init__(self, knots: np.ndarray, order: int):
        self.order, self.ordm1 = order, order - 1
        self.knots = [float(k) for k in knots]
        self.nknots = len(self.knots)
        self.ldel = [0.0] * self.ordm1
        self.rdel = [0.0] * self.ordm1
        self.a = [0.0] * order
        self.curs = -1
        self.boundary = 0

    def set_cursor(self, x: float) -> int:
        self.curs, self.boundary = -1, 0
        for i in range(self.nknots):
            if self.knots[i] >= x:
                self.curs = i
            if self.knots[i] > x:
                break
        if self.curs > self.nknots - self.order:
            last = self.nknots - self.order
            if x == self.knots[last]:
                self.boundary, self.curs = 1, last
        return self.curs

    def diff_table(self, x: float, ndiff: int) -> None:
        for i in range(ndiff):
            self.rdel[i] = self.knots[self.curs + i] - x
            self.ldel[i] = x - self.knots[self.curs - (i + 1)]

    def basis_funcs(self, x: float) -> list[float]:
        self.diff_table(x, self.ordm1)
        b = [0.0] * self.order
        b[0] = 1.
        for j in range(1, self.ordm1 + 1):
            saved = 0.
            for r in range(j):
                den = self.rdel[r] + self.ldel[j - 1 - r]
                if den != 0:
                    term = b[r] / den
                    b[r] = saved + self.rdel[r] * term
                    saved = self.ldel[j - 1 - r] * term
                else:
                    if r != 0 or self.rdel[r] != 0.:
                        b[r] = saved
                    saved = 0.
            b[j] = saved
        return b

    def evaluate(self, x: float, nder: int) -> float:
        a, kn, ti = self.a, self.knots, self.curs
        outer = self.ordm1
        if self.boundary and nder == self.ordm1:
            return 0.0
        while nder:
            nder -= 1
            for k in range(outer):
                lp = ti - outer + k
                a[k] = outer * (a[k + 1] - a[k]) / (kn[lp + outer] - kn[lp])
            outer -= 1
        self.diff_table(x, outer)
        while outer:
            outer -= 1
            for k in range(outer + 1):
                lp, rp = self.ldel[outer - k], self.rdel[k]
                a[k] = (a[k + 1] * lp + a[k] * rp) / (rp + lp)
        return a[0]


def spline_value(knots, coeff, order: int, x, deriv: int) -> np.ndarray:
    sp = _Spl(knots, order)
    coeff = [float(c) for c in coeff]
    nk = sp.nknots
    out = np.empty(len(x))
    for i, xi in enumerate(np.asarray(x, dtype=np.float64)):
        xi = float(xi)
        sp.set_cursor(xi)
        if sp.curs < order or sp.curs > nk - order:
            out[i] = math.nan
        else:
            sp.a[:] = coeff[sp.curs - order:sp.curs]
            out[i] = sp.evaluate(xi, deriv)
    return out


def spline_basis(knots, order: int, x, derivs) -> tuple[np.ndarray, np.ndarray]:
    sp = _Spl(knots, order)
    nk, nd = sp.nknots, len(derivs)
    x = np.asarray(x, dtype=np.float64)
    val = np.empty((order, len(x)), order="F")
    offsets = np.empty(len(x), dtype=np.int64)
    for i, xi in enumerate(x):
        xi = float(xi)
        sp.set_cursor(xi)
        io = offsets[i] = sp.curs - order
        der = int(derivs[i % nd])
        if io < 0 or io > nk:
            val[:, i] = math.nan
        elif der > 0:
            if der >= order:
                raise ValueError(f"derivs = {der} >= ord = {order}, but should be in {{0,..,ord-1}}")
            for ii in range(order):
                sp.a[:] = [0.0] * order
                sp.a[ii] = 1.
                val[ii, i] = sp.evaluate(xi, der)
        else:
            val[:, i] = sp.basis_funcs(xi)
    return val, offsets


# ---- splineClasses.R ---------------------------------------------------------------

def splineDesign(knots, x, ord: int = 4, derivs=(0,)) -> np.ndarray:
    """splineDesign(knots, x, ord, derivs) (outer.ok = FALSE, dense)."""
    knots = np.sort(np.asarray(knots, dtype=np.float64), kind="stable")
    x = np.asarray(x, dtype=np.float64)
    nk, nx = len(knots), len(x)
    if len(derivs) > nx:
        raise ValueError("length of 'derivs' is larger than length of 'x'")
    if ord > nk or ord < 1:
        raise ValueError("'ord' must be positive integer, at most the number of knots")
    if nk < 2 * ord - 1:
        raise ValueError(f"need at least 2*ord -1 (={2 * ord - 1}) knots")
    degree = ord - 1
    if np.any((x < knots[ord - 1]) | (knots[nk - degree - 1] < x)):
        raise ValueError(f"the 'x' data must be in the range {knots[ord - 1]:g} to "
                         f"{knots[nk - degree - 1]:g} unless you set 'outer.ok = TRUE'")
    temp, off = spline_basis(knots, ord, x, derivs)
    design = np.zeros((nx, nk - ord), order="F")
    for i in range(nx):
        for k in range(ord):
            design[i, off[i] + k] = temp[k, i]
    return design


def _bSpline_predict(knots, coeff, ord: int, x, deriv: int = 0) -> np.ndarray:
    """predict.bSpline for x inside [knots[ord], knots[ncoeff + 1]]."""
    return spline_value(knots, coeff, ord, x, deriv)


def interpSpline(x, y, ord: int = 4, na_omit: bool = False) -> PolySpline:
    """R ``interpSpline(x, y)`` (interpSpline.default, bSpline = FALSE): the
    natural cubic interpolation spline as an ``npolySpline``. ``na_omit``: R's
    ``na.action = na.omit`` (default na.fail raises on NA)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    bad = np.isnan(x) | np.isnan(y)
    if bad.any():
        if not na_omit:
            raise ValueError("missing values in object")
        x, y = x[~bad], y[~bad]
    o = np.argsort(x, kind="stable")                  # frm[order(frm$x), ]
    x, y = x[o], y[o]
    ndat = len(x)
    if len(np.unique(x)) < ndat:
        raise ValueError("values of 'x' must be distinct")
    if ndat < ord:
        raise ValueError(f"must have at least 'ord'={ord} points")
    degree = ord - 1
    iDeg = np.arange(degree)
    knots = np.r_[x[iDeg] + x[0] - x[ord - 1], x,
                  x[ndat + iDeg - degree] + x[ndat - 1] - x[ndat - 1 - degree]]
    nu = ord // 2                                     # ord even: natural conditions
    derivs = [nu] + [0] * ndat + [nu]
    xx = np.r_[x[0], x, x[ndat - 1]]
    des = splineDesign(knots, xx, ord, derivs)
    coeff = solve(des, np.r_[0., y, 0.])
    value = polySpline_bSpline(knots, coeff, ord)
    value.natural = True
    value.coefficients[:, 0] = y
    value.coefficients[0, degree - 1] = value.coefficients[-1, degree - 1] = 0.
    return value


def polySpline_bSpline(knots, coeff, ord: int) -> PolySpline:
    """polySpline.bSpline: values and scaled derivatives at the inner knots."""
    knots = np.asarray(knots, dtype=np.float64)
    if np.any(np.diff(knots) < 0):
        raise ValueError("knot positions must be non-decreasing")
    kn = knots[ord - 1:len(knots) + 1 - ord]
    out = np.zeros((len(kn), ord), order="F")
    out[:, 0] = _bSpline_predict(knots, coeff, ord, kn)
    for i in range(2, ord + 1):
        out[:, i - 1] = _bSpline_predict(knots, coeff, ord, kn, i - 1) / float(math.prod(range(1, i)))
    return PolySpline(kn, out)


def _bincode(x: float, breaks: np.ndarray) -> int | None:
    """cut(x, breaks) code (right = TRUE, include.lowest = FALSE), 1-based; None = NA."""
    if math.isnan(x) or x <= breaks[0] or x > breaks[-1]:
        return None
    return int(np.searchsorted(breaks, x, side="left"))


def predict(s: PolySpline, x, deriv: int = 0) -> np.ndarray:
    """predict.polySpline / predict.npolySpline: the spline (or a derivative) at
    ``x``; NA (nan) outside the knots unless ``s.natural`` (linear extrapolation)."""
    knots, coeff = s.knots, np.array(s.coefficients, dtype=np.float64)
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    if len(np.unique(knots)) < len(knots):
        raise ValueError("'breaks' are not unique")
    ord = coeff.shape[1]
    if deriv < 0 or deriv >= ord:
        raise ValueError(f"'deriv' must be between 0 and {ord - 1}")
    d = deriv
    while d > 0:
        ord -= 1
        coeff = coeff[:, 1:] * np.arange(1, ord + 1)       # t(t(coeff[, -1]) * seq_len(ord))
        d -= 1
    y = np.empty(len(x))
    for k, xv in enumerate(x):
        i = 1 if xv == knots[0] else _bincode(float(xv), knots)
        if i is None:
            y[k] = math.nan
            continue
        delx = xv - knots[i - 1]
        v = coeff[i - 1, ord - 1]
        for j in range(ord - 1, 0, -1):
            v = v * delx + coeff[i - 1, j - 1]
        y[k] = v
    if s.natural and np.isnan(y).any():
        nk = len(knots)
        c = np.array(s.coefficients, dtype=np.float64)[[0, nk - 1], :]
        o = c.shape[1]
        if o >= 3:
            c[:, 2:] = 0
        d = deriv
        while d:
            o -= 1
            c = c[:, 1:] * np.arange(1, o + 1)
            d -= 1
        nc = c.shape[1]
        for k, xv in enumerate(x):
            if not math.isnan(y[k]):
                continue
            if xv < knots[0]:
                y[k] = 0 if nc == 0 else c[0, 0] if nc == 1 else c[0, 0] + c[0, 1] * (xv - knots[0])
            elif xv > knots[nk - 1]:
                y[k] = 0 if nc == 0 else c[0, 0] if nc == 1 else c[1, 0] + c[1, 1] * (xv - knots[nk - 1])
    return y


def backSpline(s: PolySpline) -> PolySpline:
    """backSpline.npolySpline: the inverse of a monotone natural cubic spline."""
    knots = s.knots
    nk = len(knots)
    nkm1 = nk - 1
    kdiff = np.diff(knots)
    if np.any(kdiff <= 0):
        raise ValueError("knot positions must be strictly increasing")
    coeff = s.coefficients
    if coeff.shape[1] != 4:
        raise ValueError("currently implemented only for cubic splines")
    bknots = coeff[:, 0].copy()
    adiff = np.diff(bknots)
    if np.all(adiff < 0):
        revKnots = True
    elif np.all(adiff > 0):
        revKnots = False
    else:
        raise ValueError("spline must be monotone")
    bcoeff = np.zeros(coeff.shape, order="F")
    bcoeff[:, 0] = knots
    bcoeff[:, 1] = 1 / coeff[:, 1]
    adiff2 = np.array([_r_pow(float(v), 2.0) for v in adiff])
    adiff3 = np.array([_r_pow(float(v), 3.0) for v in adiff])
    b1 = kdiff - adiff * bcoeff[:-1, 1]
    b2 = bcoeff[1:, 1] - bcoeff[:-1, 1]
    for i in range(nkm1):
        # a[i, , ] = matrix(c(adiff^2, 2 adiff, adiff^3, 3 adiff^2), 2, 2) (column-major)
        a = np.array([[adiff2[i], adiff3[i]], [2 * adiff[i], 3 * adiff2[i]]])
        bcoeff[i, 2:4] = solve(a, [b1[i], b2[i]])
    bcoeff[nk - 1, 1:4] = math.nan                     # NA
    if nk > 2:
        bcoeff[0, 3] = bcoeff[nkm1 - 1, 3] = 0
        bcoeff[0, 1:3] = solve(np.array([[adiff[0], adiff2[0]], [1., 2 * adiff[0]]]),
                               [kdiff[0], 1 / coeff[1, 1]])
        bcoeff[nkm1 - 1, 2] = (kdiff[nkm1 - 1] - adiff[nkm1 - 1] * bcoeff[nkm1 - 1, 1]) / adiff2[nkm1 - 1]
    if bcoeff[0, 2] > 0:
        bcoeff[0, 2] = 0
        bcoeff[0, 1] = kdiff[0] / adiff[0]
    if bcoeff[nkm1 - 1, 2] < 0:
        bcoeff[nkm1 - 1, 2] = 0
        bcoeff[nkm1 - 1, 1] = kdiff[nkm1 - 1] / adiff[nkm1 - 1]
    if revKnots:
        return PolySpline(bknots[::-1].copy(), np.asfortranarray(bcoeff[::-1]))
    return PolySpline(bknots, bcoeff)
