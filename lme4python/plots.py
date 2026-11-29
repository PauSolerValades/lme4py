"""Plots (Track Z3, DESIGN D34/D35): lme4 2.0-6's lattice plot methods as
pure-numpy ``*_data`` functions plus thin optional matplotlib renderers.

Each ``*_data`` function returns what R's trellis object holds and what its panel
function draws when printed (graded bitwise against R, tests/test_plots.py):

    {"xlab": str | None, "ylab": str | None, "main": str | None,
     "panels": [{"strip": str | None, "x": ndarray, "y": ndarray,
                 "draw": [(kind, dict), ...]}, ...],
     ...plot-specific keys ("ylevels": factor-axis labels at y = 1..n)}

``panels`` keep R's panel order; ``x``/``y`` are R's ``panel.args``; ``draw`` lists
the lattice primitives the panel function calls, in R's order:
``("grid", {"h", "v"})`` (panel.grid; -1 = at the axis ticks, k > 0 = k lines),
``("points", {"x", "y"})``, ``("lines", {"x", "y"})``,
``("segments", {"x0", "y0", "x1", "y1"})`` (NaN = not drawn),
``("text", {"x", "y", "labels"})``, ``("abline", {"a", "b"})`` (intercept, slope),
``("hline", {"y"})``, ``("vline", {"x"})``. Scalars R recycles are full arrays.
Labels that are R plotmath expressions are their ``deparse`` (``"zeta"``,
``"sigma[1L]"``). Renderers need matplotlib (not a dependency, D34).
"""
from __future__ import annotations

import math
import re

import numpy as np

from .accessors import fitted, ranef, residuals
from .rformat import quantile7
from .rrng import qnorm


# ---- R helpers -----------------------------------------------------------------------

def _qnorm(p) -> np.ndarray:
    return np.array([qnorm(float(v)) for v in np.atleast_1d(p)])


def _ppoints(n: int) -> np.ndarray:
    """R ``ppoints(n)``."""
    a = 3 / 8 if n <= 10 else 1 / 2
    return np.array([(i - a) / ((n + 1) - 2 * a) for i in range(1, n + 1)])


def _order(x) -> np.ndarray:
    """R ``order(x)`` (radix: stable), 0-based."""
    return np.argsort(np.asarray(x, dtype=np.float64), kind="stable")


def _seq_len_out(a: float, b: float, n: int) -> np.ndarray:
    """R ``seq(a, b, len = n)`` for doubles, n > 2 (seq.default)."""
    if a == b:
        return np.full(n, a)
    n1, d = n - 1, b - a
    return np.array([a] + [a + k * (d / n1) for k in range(1, n - 1)] + [b])


def _extend_limits(lim) -> np.ndarray:
    """lattice ``extend.limits(lim)`` (axis.padding 0.07) of a numeric range."""
    lo, hi = float(lim[0]), float(lim[1])
    if lo == hi:
        return np.array([lo - 0.5, hi + 0.5])
    pd = 0.07 * (hi - lo)
    return np.array([lo + pd * -1, hi + pd * 1])


def _full(v, n: int) -> np.ndarray:
    return np.broadcast_to(np.asarray(v, dtype=np.float64), (n,)).copy()


def _id_labels(m) -> list[str]:
    """lme4 ``getIDLabels(object)``: ``interaction()`` of the grouping factors of
    ``findbars(formula(object))``, per observation (labels joined by ".")."""
    from .modular import parse_formula
    cols = []
    for bar in parse_formula(m.call["formula"]).bars:
        f = m.flist.get(":".join(bar.group))
        if f is None:
            raise NotImplementedError(f"idLabels for grouping factor {':'.join(bar.group)!r}")
        cols.append(np.asarray(f.levels)[f.codes])
    return [".".join(str(c[i]) for c in cols) for i in range(len(cols[0]))]


def _ids(m, id, values, idLabels):
    """plot.merMod / qqmath.merMod ``id``/``idLabels`` handling (numeric id only)."""
    if id is None:
        return None, None
    if isinstance(id, bool) or not isinstance(id, (int, float)):
        raise NotImplementedError("'id' as a formula is not implemented; give a number in (0, 1)")
    if id <= 0 or id >= 1:
        raise ValueError("'id' must be between 0 and 1")
    ids = np.abs(values) > -qnorm(id / 2)
    if idLabels is None:
        labels = _id_labels(m)
    elif isinstance(idLabels, str):
        raise NotImplementedError("'idLabels' as a formula is not implemented; give a sequence")
    else:
        labels = [_as_character(v) for v in idLabels]
        if len(labels) != len(ids):
            raise ValueError('"idLabels" of incorrect length')
    return ids, labels


def _as_character(v) -> str:
    from .rformula import as_character
    return as_character(v)


# ---- plot.merMod ---------------------------------------------------------------------

_DEFAULT_FORM = 'resid(., type = "pearson") ~ fitted(.)'
_MISSING = object()


def plot_merMod_data(m, form: str | None = None, abline=_MISSING, id=None, idLabels=None,
                     grid: bool | None = None) -> dict:
    """R ``plot(m, form, abline, id, idLabels, grid)`` (plot.merMod). ``form``:
    None (R's default ``resid(., type = "pearson") ~ fitted(.)``) or that formula
    with ``| <factor>`` (a grouping factor or model-frame column); others raise
    NotImplementedError. ``abline``: missing -> R's default (``c(0, 0)`` for the
    default form, none otherwise); a number = horizontal line, two = (a, b)."""
    cond = None
    if form is not None:
        lhs_rhs, _, cond = form.partition("|")
        cond = cond.strip() or None
        if re.sub(r"\s", "", lhs_rhs) != re.sub(r"\s", "", _DEFAULT_FORM) or (
                "|" in form and cond is None):
            raise NotImplementedError(
                f"plot form {form!r}: only {_DEFAULT_FORM!r} [| <factor>] is implemented")
    if abline is _MISSING:
        abline = (0.0, 0.0) if form is None else None
    if grid is None:
        grid = True                                     # xyplot
    x = np.asarray(fitted(m), dtype=np.float64)
    y = np.asarray(residuals(m, type="pearson"), dtype=np.float64)
    ids, labels = _ids(m, id, y / m.sigma, idLabels)
    if cond is None:
        groups = [(None, np.arange(len(x)))]
    else:
        lev, codes = _cond_factor(m, cond)
        groups = [(lv, np.flatnonzero(codes == k)) for k, lv in enumerate(lev)]
    panels = []
    for strip, sub in groups:
        px, py = x[sub], y[sub]
        draw = []
        if grid:
            draw.append(("grid", {"h": 3, "v": 3}))
        draw.append(("points", {"x": px, "y": py}))
        if ids is not None and ids[sub].any():
            k = ids[sub]
            draw.append(("text", {"x": px[k], "y": py[k],
                                  "labels": [labels[i] for i in sub[k]]}))
        if abline is not None:
            ab = np.atleast_1d(np.asarray(abline, dtype=np.float64))
            if len(ab) == 2:
                draw.append(("abline", {"a": float(ab[0]), "b": float(ab[1])}))
            else:
                draw.append(("hline", {"y": ab}))
        panels.append({"strip": strip, "x": px, "y": py, "draw": draw})
    return {"xlab": "fitted(.)", "ylab": 'resid(., type = "pearson")', "main": None,
            "panels": panels}


def _cond_factor(m, name: str):
    """A conditioning variable: grouping factor (its levels) or a model-frame column
    (levels sorted as R's factor(), code-point order, DESIGN D9 B2)."""
    f = m.flist.get(name)
    if f is not None and len(f.codes) == len(m.mu):
        return [str(v) for v in f.levels], np.asarray(f.codes)
    col = (m.frame or {}).get(name)
    if col is None:
        raise ValueError(f"{name} not found in data")
    col = np.asarray(col)
    lev, codes = np.unique(col, return_inverse=True)
    return [_as_character(v) for v in lev], codes


# ---- qqmath.merMod -------------------------------------------------------------------

def qqmath_merMod_data(m, id=None, idLabels=None) -> dict:
    """R ``qqmath(m, id, idLabels)`` (qqmath.merMod): scaled Pearson residuals vs
    standard normal quantiles, the quartile line (panel.qqmathline) and labels."""
    values = np.asarray(residuals(m, type="pearson", scaled=True), dtype=np.float64)
    ids, labels = _ids(m, id, values, idLabels)
    ok = values[~np.isnan(values)]
    n = len(ok)
    yy = quantile7(ok, (0.25, 0.75))
    xx = _qnorm([0.25, 0.75])
    r = (yy[1] - yy[0]) / (xx[1] - xx[0])
    o = _order(values)
    qx = _qnorm(_ppoints(n))
    draw = [("abline", {"a": float(yy[0] - xx[0] * r), "b": float(r)}),
            ("points", {"x": qx, "y": values[o][:n]})]
    if ids is not None and ids.any():
        rank = np.empty(len(values), dtype=np.int64)
        rank[o] = np.arange(len(values))
        draw.append(("text", {"x": qx[rank[ids]], "y": values[ids],
                              "labels": [l for l, k in zip(labels, ids) if k]}))
    return {"xlab": "Standard normal quantiles", "ylab": "Standardized residuals", "main": None,
            "panels": [{"strip": None, "x": values, "y": None, "draw": draw}]}
