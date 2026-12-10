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

from .accessors import fitted, residuals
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
    """R ``seq(a, b, len = n)`` for doubles, n > 2 (seq.default); also R 4.5.3's C
    ``seq.int(a, b, length.out = n)`` (same bits on 300 random cases, plots/seq_int)."""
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


def _panel_xrange(xlim) -> np.ndarray:
    """lattice ``current.panel.limits()$xlim`` while drawing: grid converts npc 0/1
    to native as ``min + (npc * w / w) * (max - min)``, so the upper end is
    ``lo + (hi - lo)``, not ``hi`` (checked on every fixture panel, 88 of them)."""
    lo, hi = float(xlim[0]), float(xlim[1])
    return np.array([lo + 0.0 * (hi - lo), lo + 1.0 * (hi - lo)])


def _id_labels(m) -> list[str]:
    """lme4 ``getIDLabels(object)``: ``interaction()`` of the grouping factors of
    ``findbars(formula(object))``, per observation (labels joined by ".")."""
    from .modular import parse_formula
    if m.devcomp.dims.get("NLMM"):               # nlmer's three-part formula (Track N2)
        from .formula_tools import findbars
        groups = [b.split("|", 1)[1].strip() for b in findbars(m.call["formula"])]
    else:
        groups = [":".join(bar.group) for bar in parse_formula(m.call["formula"]).bars]
    cols = []
    for g in groups:
        f = m.flist.get(g)
        if f is None:
            raise NotImplementedError(f"idLabels for grouping factor {g!r}")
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
    with np.errstate(invalid="ignore"):
        ids = np.abs(values) > -qnorm(id / 2)          # NA residual (na.exclude): NA id
    if idLabels is None:
        labels = _id_labels(m)
    elif isinstance(idLabels, str):
        raise NotImplementedError("'idLabels' as a formula is not implemented; give a sequence")
    else:
        labels = [_as_character(v) for v in idLabels]
        if len(labels) != len(ids):
            raise ValueError('"idLabels" of incorrect length')
    return ids, labels


def _label(labels: list, i: int, na: bool):
    """``idLabels[...][i]`` in R: NA (None) for an NA index or past the end (an
    na.exclude fit's labels come from the model frame, the ids from padded residuals)."""
    return None if na or i >= len(labels) else labels[i]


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
        if ids is not None:
            na = np.isnan(py)                          # NA in id[subscripts]
            k = ids[sub]
            if k.any():                                # x[ids]: an NA index gives NA
                sel = k | na
                draw.append(("text", {"x": np.where(na, np.nan, px)[sel],
                                      "y": np.where(na, np.nan, py)[sel],
                                      "labels": [_label(labels, i, n) for i, n in
                                                 zip(sub[sel], na[sel])]}))
            elif na.any():                             # if (any(<NA>)): lattice's panel.error
                draw.append(("error", {"message": "missing value where TRUE/FALSE needed"}))
                panels.append({"strip": strip, "x": px, "y": py, "draw": draw})
                continue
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
    from .rformula import RFactor, data_column
    if name not in (m.frame or {}):
        raise ValueError(f"{name} not found in data")
    col = data_column(m.frame, name)
    if isinstance(col, RFactor):        # a factor: its levels in order, unused ones dropped
        codes = np.asarray(col.codes)    # (lattice's drop.unused.levels; Track P1)
        used = np.flatnonzero(np.bincount(codes[codes >= 0], minlength=len(col.levels)))
        new = np.full(len(col.levels), -1)
        new[used] = np.arange(len(used))
        return [str(col.levels[k]) for k in used], np.where(codes >= 0, new[codes], -1)
    col = np.asarray(col)
    if col.dtype.kind in "fiu":            # lattice: a numeric condition is a shingle with
        ok = ~np.isnan(col.astype(float))  # one point interval per value, "{ v }" (Track P1)
        lev = np.unique(col[ok])
        codes = np.where(ok, np.searchsorted(lev, col), -1)
        return ["{ " + _as_character(v) + " }" for v in lev], codes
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
        # R names the ppoints of *all* values (NA included) by sort()'s order (NA dropped)
        # and looks the identified ones up by name: NA ids give NA, labels idLabels[ids]
        na = np.isnan(values)
        rank = np.empty(len(values), dtype=np.int64)
        rank[o] = np.arange(len(values))
        qall = _qnorm(_ppoints(len(values)))
        sel = ids | na
        draw.append(("text", {"x": np.where(na, np.nan, qall[rank])[sel],
                              "y": np.where(na, np.nan, values)[sel],
                              "labels": [_label(labels, i, n)
                                         for i, n in zip(np.flatnonzero(sel), na[sel])]}))
    elif ids is not None and np.isnan(values).any():
        draw.append(("error", {"message": "missing value where TRUE/FALSE needed"}))
    return {"xlab": "Standard normal quantiles", "ylab": "Standardized residuals", "main": None,
            "panels": [{"strip": None, "x": values, "y": None, "draw": draw}]}


# ---- ranef: dotplot / qqmath / plot ----------------------------------------------------

def _se_blocks(f) -> np.ndarray | None:
    """asDf0's ``se``: sqrt of the conditional variances, term by term (postVar an
    array; a dict for a factor with several terms: concatenated in its order)."""
    pv = getattr(f, "postVar", None)
    if pv is None:
        return None
    blocks = pv.values() if isinstance(pv, dict) else [pv]
    return np.concatenate([np.sqrt(b[i, i, :]) for b in blocks for i in range(b.shape[0])])


def _reorder_levels(rownames: list[str], scores) -> list[str]:
    """``levels(reorder(factor(rownames), scores, FUN = mean))`` for one row per
    level: factor() sorts the labels (code-point order = R's C collation, D9 B2),
    then levels are stably ordered by score (NA last)."""
    lev = sorted(rownames)
    s = dict(zip(rownames, np.asarray(scores, dtype=np.float64)))
    key = np.array([s[v] for v in lev])
    return [lev[i] for i in np.argsort(key, kind="stable")]       # argsort: NaN last


def dotplot_ranef_data(re: dict, main: bool = True, transf=None, level: float = 0.95) -> dict:
    """R ``dotplot(ranef(m), main, transf, level)`` (dotplot.ranef.mer): one plot per
    grouping factor (dict in ranef's order), one panel per term; levels ordered by
    the first term (``ylevels``, drawn at y = 1..n); intervals +- qnorm((1+level)/2)
    conditional sd when ``ranef`` has ``postVar``. ``transf``: a vectorised
    function applied to the ends and points (R's ``transf``; for R's bits use libm,
    e.g. ``lambda v: np.array([math.exp(t) for t in v])``, pitfall 115)."""
    tf = (lambda v: v) if transf is None else (lambda v: np.asarray(transf(v), dtype=np.float64))
    rng = qnorm((1 + level) / 2)
    out = {}
    for nx, f in re.items():
        cols = list(f.columns)
        nr = len(f.row_names)
        lev = _reorder_levels(list(f.row_names), f.columns[cols[0]])
        pos = {v: i + 1 for i, v in enumerate(lev)}
        yy = np.array([float(pos[v]) for v in f.row_names])
        se = _se_blocks(f)
        panels = []
        for k, term in enumerate(cols):
            x = np.asarray(f.columns[term], dtype=np.float64)
            draw = [("hline", {"y": _unique(yy)}), ("vline", {"x": np.zeros(1)})]
            if se is not None:
                s = se[k * nr:(k + 1) * nr]
                draw.append(("segments", {"x0": tf(x - rng * s), "y0": yy,
                                          "x1": tf(x + rng * s), "y1": yy}))
            draw.append(("points", {"x": tf(x), "y": yy}))
            panels.append({"strip": term, "x": x, "y": yy, "draw": draw})
        out[nx] = {"xlab": None, "ylab": None, "main": nx if main else None,
                   "ylevels": lev, "panels": panels}
    return out


def _unique(v) -> np.ndarray:
    _, i = np.unique(v, return_index=True)
    return np.asarray(v)[np.sort(i)]


def qqmath_ranef_data(re: dict, main: bool = True, level: float = 0.95) -> dict:
    """R ``qqmath(ranef(m), main, level)`` (qqmath.ranef.mer): per grouping factor,
    one panel per term. With ``postVar``: sorted effects vs qnorm((1:n - 0.5)/n)
    with +- qnorm((1+level)/2) sd segments; without: lattice's default qqmath
    (qnorm(ppoints(n)) vs sorted effects)."""
    rng = qnorm((1 + level) / 2)
    out = {}
    for nx, f in re.items():
        cols = list(f.columns)
        nr = len(f.row_names)
        pv = getattr(f, "postVar", None)
        panels = []
        if pv is not None:
            if isinstance(pv, dict):          # R: dim(<list>) is NULL -> seq_len() fails
                raise ValueError("argument must be coercible to non-negative integer")
            se = _se_blocks(f)
            y = _qnorm([(r - 0.5) / nr for r in range(1, nr + 1)])
            for k, term in enumerate(cols):
                v = np.asarray(f.columns[term], dtype=np.float64)
                o = _order(v)
                x, s = v[o], se[k * nr:(k + 1) * nr][o]
                draw = [("grid", {"h": -1, "v": -1}), ("vline", {"x": np.zeros(1)}),
                        ("segments", {"x0": x - rng * s, "y0": y, "x1": x + rng * s, "y1": y}),
                        ("points", {"x": x, "y": y})]
                panels.append({"strip": term, "x": x, "y": y, "draw": draw})
            out[nx] = {"xlab": None, "ylab": "Standard normal quantiles",
                       "main": nx if main else None, "panels": panels}
        else:
            for term in cols:
                v = np.asarray(f.columns[term], dtype=np.float64)
                panels.append({"strip": term, "x": v, "y": None, "draw": [_qq_points(v)]})
            out[nx] = {"xlab": "Standard normal quantiles", "ylab": None,
                       "main": nx if main else None, "panels": panels}
    return out


def _qq_points(v) -> tuple:
    """lattice panel.qqmath default: qnorm(ppoints(n)) vs sort(x) (NA dropped)."""
    s = np.sort(v[~np.isnan(v)])
    return ("points", {"x": _qnorm(_ppoints(len(s))), "y": s})


def plot_ranef_data(re: dict) -> dict:
    """R ``plot(ranef(m))`` (plot.ranef.mer), per grouping factor: one term ->
    qqmath of it; two -> xyplot of the first against the second; more -> lattice's
    default ``splom(~ x)``: points of every pair, cells as in ``splom_profile_data``."""
    out = {}
    for nx, f in re.items():
        cols = list(f.columns)
        if len(cols) == 1:
            v = np.asarray(f.columns[cols[0]], dtype=np.float64)
            out[nx] = {"xlab": "qnorm", "ylab": cols[0], "main": None,
                       "panels": [{"strip": None, "x": v, "y": None, "draw": [_qq_points(v)]}]}
        elif len(cols) == 2:
            y, x = (np.asarray(f.columns[c], dtype=np.float64) for c in cols)
            out[nx] = {"xlab": cols[1], "ylab": cols[0], "main": None,
                       "panels": [{"strip": None, "x": x, "y": y,
                                   "draw": [("points", {"x": x, "y": y})]}]}
        else:
            z = [np.asarray(f.columns[c], dtype=np.float64) for c in cols]
            lims = [_extend_limits((np.min(v[np.isfinite(v)]), np.max(v[np.isfinite(v)])))
                    for v in z]
            panels = [{"strip": None, "i": i, "j": j, "x": z[j], "y": z[i],
                       "xlim": lims[j], "ylim": lims[i],
                       "kind": "diag" if i == j else "lower" if i < j else "upper",
                       "draw": [] if i == j else [("points", {"x": z[j], "y": z[i]})]}
                      for i in range(len(z)) for j in range(len(z))]
            for p in panels:
                if p["kind"] == "diag":
                    p["varname"] = cols[p["i"]]
            out[nx] = {"xlab": "Scatter Plot Matrix", "ylab": None, "main": None,
                       "varnames": cols, "panels": panels}
    return out


# ---- xyplot.thpr (profile zeta plots) ---------------------------------------------------

_NVP = re.compile(r"^(\.sig[0-9]+|.sigma|sd_|cor_)")


def _strip_expr(nm: str) -> str:
    """profile.R stripExpr: the strip label of a profile parameter, as R's deparse
    of the plotmath expression (``.sig01`` -> ``sigma[1L]``)."""
    fixed = {".sigma": "sigma", ".lsigma": "log(sigma)", ".sigmasq": "sigma^2"}
    if nm in fixed:
        return fixed[nm]
    for pat, start, tmpl in ((r"^\.sig[0-9]+", 4, "sigma[{}L]"),
                             (r"^\.lsig[0-9]+", 5, "log(sigma[{}L])"),
                             (r"^\.sigsq[0-9]+", 6, "{{    sigma[{}L]}}^2")):
        if re.match(pat, nm):
            return tmpl.format(int(nm[start:]))     # as.integer(substring(nm, start + 1))
    return nm


def _prof_which(which, names: list[str]) -> list[int]:
    """xyplot.thpr's get.which, for None / "theta_" / "beta_" only. R matches
    explicit names against levels(.par) (sorted by the locale's collation) but
    then indexes the splines (parameter order) by those positions: a name can
    select another parameter's panel, so explicit names are refused."""
    nvp = sum(1 for n in names if _NVP.match(n))
    if which is None:
        return list(range(len(names)))
    wh = [which] if isinstance(which, str) else list(which)
    if any(w not in ("theta_", "beta_") for w in wh):
        raise NotImplementedError("xyplot of a profile: which = None, 'theta_' or 'beta_' "
                                  "(R selects explicit names by locale-sorted position)")
    wi = list(range(nvp)) if "theta_" in wh else []
    if "beta_" in wh and len(names) > nvp:
        wi += list(range(nvp, len(names)))
    return wi


def _approx(x, y, xout) -> np.ndarray:
    """R ``approx(x, y, xout)$y`` (linear, rule 1: NA outside; C approx1). shortcut: tied
    x (R averages them, ties = mean) raises; profile zetas are distinct."""
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    if len(np.unique(x)) < len(x):
        raise NotImplementedError("approx() with tied x (ties = mean) is not implemented")
    out = np.empty(len(xout))
    for k, v in enumerate(np.asarray(xout, dtype=np.float64)):
        n = len(x)
        if n == 0 or math.isnan(v):
            out[k] = math.nan if n == 0 else v
            continue
        i, j = 0, n - 1
        if v < x[i] or v > x[j]:
            out[k] = math.nan
            continue
        while i < j - 1:
            ij = (i + j) // 2
            if v < x[ij]:
                j = ij
            else:
                i = ij
        out[k] = (y[j] if v == x[j] else y[i] if v == x[i] else
                  y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i])))
    return out


def xyplot_profile_data(pr, levels=None, conf=(0.5, 0.8, 0.9, 0.95, 0.99),
                        absVal: bool = False, which=None) -> dict:
    """R ``xyplot(profile(m), levels, conf, absVal, which)`` (xyplot.thpr): one
    panel per parameter (profile order). Panel x/y are the parameter values where
    the backward spline reaches zeta = 0, +-sqrt(qchisq(conf, 1)); the panel draws
    them as segments to zeta = 0 (with ``absVal``: |zeta|, joined across), the
    zeta = 0 line, and the forward spline at 101 points across the panel's x range
    (lattice's limits, ``xlim``) within its knots, as panel.thpr computes at draw time."""
    import warnings
    from . import splines
    from .qgamma import qchisq
    conf = np.atleast_1d(np.asarray(conf, dtype=np.float64))
    if np.any(~np.isfinite(conf) | (conf <= 0) | (conf >= 1)):
        raise ValueError("values of 'conf' must be strictly between 0 and 1")
    if levels is None:
        levels = [math.sqrt(qchisq(min(1.0, max(0.0, float(c))), 1.0)) for c in conf]
    levels = np.sort(np.array([v for v in np.atleast_1d(levels) if math.isfinite(v) and v > 0]))
    names = list(pr.forward)
    sel = [names[i] for i in _prof_which(which, names)]
    zeta0 = np.r_[-levels[::-1], 0.0, levels]
    panels = []
    for k, nm in enumerate(sel):
        spl, bs = pr.forward[nm], pr.backward[nm]
        raw = None
        if spl is None:            # no spline: the raw profile, linear interpolation (approx)
            rows = [r for r, p in enumerate(pr.par) if p == nm]
            raw = (np.asarray(pr.columns[nm], dtype=np.float64)[rows],
                   np.asarray(pr.columns[".zeta"], dtype=np.float64)[rows])
            pval = _approx(raw[1], raw[0], zeta0)
        elif isinstance(bs, splines.PolySpline):
            pval = splines.predict(bs, zeta0)
        else:                                       # an error object: rep(NA)
            pval = np.full(len(zeta0), math.nan)
        zeta = zeta0.copy()
        na = np.isnan(pval)
        zeta[na] = 0.0
        if spl is not None:
            pval[na] = float(np.min(spl.knots))
        if absVal:
            zeta = np.abs(zeta)
        x, y = pval, zeta
        n = len(x)
        draw = [("grid", {"h": -1, "v": -1}),
                ("segments", {"x0": x, "y0": y, "x1": x, "y1": np.zeros(n)})]
        if absVal:
            y2 = np.where(y == 0, math.nan, y)
            draw.append(("segments", {"x0": x, "y0": y2, "x1": x[::-1].copy(), "y1": y2}))
        else:
            draw.append(("hline", {"y": np.zeros(1)}))
        fin = x[np.isfinite(x)]
        xlim = _extend_limits((fin.min(), fin.max()))
        if raw is not None:                         # panel.thpr's 'difficult data' branch
            ry = np.abs(raw[1]) if absVal else raw[1]
            draw += [("lines", {"x": raw[0], "y": ry}), ("points", {"x": raw[0], "y": ry})]
            warnings.warn(f"bad profile for variable {k + 1}: using linear interpolation")
        else:
            lims = _panel_xrange(xlim)
            k0, k1 = float(np.min(spl.knots)), float(np.max(spl.knots))
            xs = _seq_len_out(max(lims[0], k0), min(lims[1], k1), 101)
            ys = splines.predict(spl, xs)
            draw.append(("lines", {"x": xs, "y": np.abs(ys) if absVal else ys}))
        panels.append({"strip": _strip_expr(nm), "name": nm, "x": x, "y": y, "xlim": xlim,
                       "draw": draw})
    return {"xlab": None, "ylab": '"|" * zeta * "|"' if absVal else "zeta", "main": None,
            "panels": panels}



# ---- tier 2 (data only) -------------------------------------------------------------------

_M_1_SQRT_2PI = 0.398942280401432677939946059934


def _dnorm(x: float) -> float:
    """nmath dnorm4(x, 0, 1, FALSE) (R 4.5.3, not MATHLIB_FAST_dnorm), libm exp."""
    if math.isnan(x):
        return x
    x = abs(x)
    if x >= 2 * math.sqrt(1.7976931348623157e308):
        return 0.0
    if x < 5:
        return _M_1_SQRT_2PI * math.exp(-0.5 * x * x) / 1.0
    if x > math.sqrt(-2 * math.log(2) * (-1021 + 1 - 53)):
        return 0.0
    x1 = math.ldexp(float(round(math.ldexp(x, 16))), -16)   # R_forceint: nearbyint (even)
    x2 = x - x1
    return _M_1_SQRT_2PI / 1.0 * (math.exp(-0.5 * x1 * x1) * math.exp((-0.5 * x2 - x1) * x2))


def densityplot_profile_data(pr, npts: int = 201, upper: float = 0.999) -> dict:
    """R ``densityplot(profile(m), npts, upper)`` (densityplot.thpr via profile.R's
    ``dens``): per parameter, the profile-based density ``dnorm(zeta(x)) * zeta'(x)``
    on ``npts`` points between the backward spline at -+qnorm(upper); drawn as a
    line with a grid (lattice type = c("l", "g"))."""
    import warnings
    from . import splines
    from .modular import _r_pow
    npts = int(npts)
    names = list(pr.forward)
    if not (npts > 0 and 0.5 < upper < 1 and names == list(pr.backward)):
        raise ValueError("npts > 0, 0.5 < upper < 1 and matching splines are required")
    q = qnorm(upper)
    zeta = np.array([-1 * q, 1 * q])
    bad, rng = [], {}
    for nm in names:
        bs = pr.backward[nm]
        if not isinstance(bs, splines.PolySpline):
            rng[nm] = np.full(npts, math.nan)
            bad.append(nm)
            continue
        r0 = splines.predict(bs, zeta)
        if math.isnan(r0[0]):
            r0[0] = 0.0
        if math.isnan(r0[1]):
            for e in _seq_len_out(-4.0, -1.0, 21):
                r0[1] = splines.predict(bs, [qnorm(1 - _r_pow(10.0, float(e)))])[0]
                if not math.isnan(r0[1]):
                    break
            if math.isnan(r0[1]):         # R then fails building its data frame (gl length)
                raise NotImplementedError(f"densityplot: no upper bound for the profile of {nm}")
        rng[nm] = _seq_len_out(float(r0[0]), float(r0[1]), npts)
    panels = []
    for nm in names:
        spl, x = pr.forward[nm], rng[nm]
        if isinstance(spl, splines.PolySpline):
            zz = splines.predict(spl, x)
            dens = np.array([_dnorm(float(z)) for z in zz]) * splines.predict(spl, x, deriv=1)
        else:
            dens = np.full(npts, math.nan)
        panels.append({"strip": _strip_expr(nm), "name": nm, "x": x, "y": dens,
                       "draw": [("grid", {"h": -1, "v": -1}), ("lines", {"x": x, "y": dens})]})
    if bad:
        warnings.warn("unreliable profiles for some variables skipped: " + ", ".join(bad))
        # then R's xyplot fails on the all-NA panel (free scales' limits; Track P1, R 2.1-0)
        raise ValueError("missing value where TRUE/FALSE needed")
    return {"xlab": None, "ylab": "density", "main": None, "panels": panels}


# ---- splom.thpr (profile pairs plot; Track P1) ------------------------------------------

def _predict_grid(s, nseg: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """``predict(<polySpline>)`` without x: the spline at nseg + 1 points over its knots."""
    from . import splines
    x = _seq_len_out(float(s.knots[0]), float(s.knots[-1]), nseg + 1)
    return x, splines.predict(s, x)


def _predy(sp, v) -> np.ndarray:
    """lme4 ``predy``: NA for a missing / failed spline, else predict(sp, v)$y."""
    from . import splines
    if not isinstance(sp, splines.PolySpline):
        return np.full(len(np.atleast_1d(v)), math.nan)
    return splines.predict(sp, v)


def _periodic_spline_grid(x, y, nseg: int, period: float = 2 * math.pi):
    """``predict(periodicSpline(x, y), nseg = nseg)`` (R 4.5.3 splines, ord 4): the
    interpolating periodic cubic B-spline (coefficients by LINPACK ``qr.coef``) at
    nseg + 1 points over one period from the first knot."""
    from . import splines
    from .linpack import dqrdc2
    from .lmfit import NA_REAL, _dqrsl_1110
    ord_, x, y = 4, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    lenx = len(x)
    ind = _order(x)
    x = x[ind]
    if len(np.unique(x)) != lenx:
        raise ValueError("values of 'x' must be distinct")
    if np.any(x[1:] - x[:-1] <= 0):
        raise ValueError("values of 'x' must be strictly increasing")
    degree = ord_ - 1
    knots = np.r_[x[lenx - (ord_ - 2) - 1:] - period, x, x[:ord_] + period]
    if x[-1] - x[0] >= period:
        raise ValueError("the range of 'x' values exceeds one period")
    y = y[ind]
    cm = splines.splineDesign(knots, x, ord_)
    sysm = np.array(cm[:, :lenx], order="F")
    sysm[:, :degree] = sysm[:, :degree] + cm[:, lenx:lenx + degree]
    qr, k, qraux, pivot = dqrdc2(sysm)                     # qr.coef(qr(sys.mat), y)
    coef = np.full(lenx, NA_REAL)
    if k > 0:
        _, b, _ = _dqrsl_1110(qr.reshape(-1, order="F"), lenx, k, qraux, y)
        coef[pivot[:k] - 1] = b
    coef = np.r_[coef, coef[:degree]]
    xs = _seq_len_out(float(knots[ord_ - 1]), float(knots[ord_ - 1]) + period, nseg + 1)
    # predict.pbSpline wraps x outside [knots[ord], knots[ncoeff + 1]]: never here, since
    # both ends are knots[ord] and knots[ord] + period, computed alike
    assert xs[0] >= knots[ord_ - 1] and xs[-1] <= knots[len(coef)]
    return xs, splines.spline_value(knots, coef, ord_, xs, 0)


def _sacos(v) -> np.ndarray:
    """profile.R ``sacos``: acos(pmax(-0.999, pmin(0.999, x))) (NA stays NA), libm acos."""
    return np.array([t if math.isnan(t) else math.acos(max(-0.999, min(0.999, t)))
                     for t in np.asarray(v, dtype=np.float64)])


def _ad(xc, yc) -> tuple[np.ndarray, np.ndarray]:
    """profile.R ``ad``: (sign(d) * a, abs(d)) with a = (xc + yc)/2, d = xc - yc."""
    a = (xc + yc) / 2
    d = xc - yc
    return np.sign(d) * a, np.abs(d)


def _cont(sij, sji, levels: np.ndarray, nseg: int = 101) -> dict:
    """profile.R ``cont``: the pairwise contours (``pts[k]``: (nseg + 1) x 2 in zeta
    coordinates) and the tau predictions ``tki``/``tkj`` at -levels, 0, levels."""
    from . import splines
    ada = [_ad(0.0, _sacos(_predy(sij, levels) / levels)),
           _ad(_sacos(_predy(sji, levels) / levels), 0.0),
           _ad(math.pi, _sacos(_predy(sij, -levels) / levels)),
           _ad(_sacos(_predy(sji, -levels) / levels), math.pi)]
    pts = []
    for i, lev in enumerate(levels):
        xs, ys = _periodic_spline_grid([a[0][i] for a in ada], [a[1][i] for a in ada], nseg)
        half = ys / 2                         # tauij: lev * cos(x + outer(y/2, c(-1, 1)))
        pts.append(np.column_stack([np.array([lev * math.cos(t) for t in xs + half * -1.0]),
                                    np.array([lev * math.cos(t) for t in xs + half * 1.0])]))
    levs = np.r_[-levels[::-1], 0.0, levels]
    return {"tki": (levs, splines.predict(sij, levs)), "tkj": (levs, splines.predict(sji, levs)),
            "pts": pts}


def _get_which(which, nvp: int, nptot: int, names: list[str]) -> list[int]:
    """lme4 ``get.which`` (0-based): None = all; names, "theta_" (the nvp variance
    parameters) and "beta_" (the fixed effects), in parameter order."""
    import warnings
    if which is None:
        return list(range(nptot))
    wh = [which] if isinstance(which, str) else list(which)
    if not all(isinstance(w, str) for w in wh):
        raise NotImplementedError("which: parameter names, 'theta_' or 'beta_' (integer "
                                  "positions are not accepted, DESIGN O2)")
    wi = []
    if "theta_" in wh:
        wi = list(range(nvp))
        wh = [w for w in wh if w != "theta_"]
    if "beta_" in wh and nptot > nvp:
        wi += list(range(nvp, nptot))
        wh = [w for w in wh if w != "beta_"]
    sel = [k for k, n in enumerate(names) if n in wh]
    if sel:
        wi = sorted(set(wi) | set(sel))
    if not wi:
        dep = '"%s"' % which if isinstance(which, str) else (
            "c(" + ", ".join('"%s"' % w for w in which) + ")")
        warnings.warn(f"Nothing selected by 'which={dep}'")
    return wi


def splom_profile_data(pr, levels=None, conf=(0.5, 0.8, 0.9, 0.95, 0.99), which=None,
                       draw_lower: bool = True, draw_upper: bool = True) -> dict:
    """R ``splom(profile(m), levels, conf, which, draw.lower, draw.upper)``
    (splom.thpr): the profile pairs plot. ``varnames``: the parameters shown;
    ``panels``: lattice's pairs cells in R's drawing order (row variable ``i``, column
    variable ``j``, 0-based into ``varnames``; ``i`` counts from the bottom row).
    ``kind`` "lower" (i < j: profile traces, tau ticks and the 2-d contours at
    ``levels``, in zeta units; ``xlim``/``ylim`` = the panel's own +-1.07 max(levels)
    scale), "upper" (i > j: the same curves in the parameters' units; limits =
    lattice's padded range of the variables), "diag" (``varname``; axes are left to
    the renderer) or "blank" (``draw_lower``/``draw_upper`` False). ``x``/``y`` are
    R's panel data (each variable's range ``z``: the backward splines at -+max(levels),
    clipped to the forward knots)."""
    import warnings
    from . import splines
    from .driver import getSingTol
    from .qgamma import qchisq
    cols = {k: np.asarray(v, dtype=np.float64) for k, v in pr.columns.items()}
    keep = ~np.any(np.isnan(np.column_stack(list(cols.values()))), axis=1)     # na.omit
    cols = {k: v[keep] for k, v in cols.items()}
    par = [p for p, k in zip(pr.par, keep) if k]
    nms = list(pr.forward)
    nptot = len(nms)
    if nptot < 1:
        raise ValueError("1 <= (nptot <- length(nms <- names(attr(x, \"forward\")))) is not TRUE")
    zero_zeta = cols[".zeta"] == 0
    if any(np.any(zero_zeta & (np.abs(v) <= getSingTol()))
           for k, v in cols.items() if re.match(r"^(\.sig[0-9]|sd_)", k)):
        warnings.warn("splom is unreliable for singular fits")
    nvp = sum(1 for n in nms if _NVP.match(n))
    wi = _get_which(which, nvp, nptot, nms)
    ok = [pr.forward.get(nms[w]) is not None and pr.backward.get(nms[w]) is not None
          and not isinstance(pr.backward[nms[w]], BaseException) for w in wi]
    if not all(ok):
        warnings.warn("Dropping parameters from splom due to failed spline interpolation: "
                      + ", ".join(nms[w] for w, k in zip(wi, ok) if not k))
        wi = [w for w, k in zip(wi, ok) if k]
    if len(wi) == 1:
        raise ValueError("can't draw a scatterplot matrix for a single variable")
    if levels is None:
        levels = [math.sqrt(qchisq(min(1.0, max(0.0, float(c))), 2.0)) for c in np.atleast_1d(conf)]
    levels = np.asarray(levels, dtype=np.float64)
    mlev = float(np.max(levels))
    vn = [nms[w] for w in wi]
    spl = {n: pr.forward[n] for n in vn}
    bsp = {n: pr.backward[n] for n in vn}
    pfr = []
    for n in vn:
        lo, hi = _predy(bsp[n], [-mlev, mlev])
        k0, k1 = float(np.min(spl[n].knots)), float(np.max(spl[n].knots))
        pfr.append(np.array([k0 if math.isnan(lo) else max(lo, k0),       # pmax.int(na.rm)
                             k1 if math.isnan(hi) else min(hi, k1)]))
    rows = [r for r, p in enumerate(par) if p in vn]
    rpar = [par[r] for r in rows]
    fr = {n: splines.predict(spl[n], cols[n][rows]) for n in vn}               # zeta scale
    traces = {}
    for j in range(1, len(vn)):
        rj = [r for r, p in enumerate(rpar) if p == vn[j]]
        for i in range(j):
            ri = [r for r, p in enumerate(rpar) if p == vn[i]]
            sij = splines.interpSpline(fr[vn[i]][ri], fr[vn[j]][ri])
            sji = splines.interpSpline(fr[vn[j]][rj], fr[vn[i]][rj])
            traces[j, i] = (sij, sji, _cont(sij, sji, levels))
    zlim = _panel_xrange(np.array([-1.07, 1.07]) * mlev)     # lower panels' viewport
    dd = (zlim[1] - zlim[0]) / 50                             # equal for x and y
    lims = [_extend_limits((p.min(), p.max())) for p in pfr]   # range(finite) of 2 values
    n = len(vn)
    panels = []
    for i in range(n):
        for j in range(n):
            cell = {"strip": None, "i": i, "j": j, "x": pfr[j], "y": pfr[i],
                    "xlim": lims[j], "ylim": lims[i], "draw": []}
            if i == j:
                cell.update(kind="diag", varname=vn[i])
            elif (i < j and not draw_lower) or (i > j and not draw_upper):
                cell["kind"] = "blank"
            elif i < j:
                sij, sji, ll = traces[j, i]
                psij, psji = _predict_grid(sij), _predict_grid(sji)
                (lx, ly), (kx, ky) = ll["tki"], ll["tkj"]
                d = [("grid", {"h": -1, "v": -1}),
                     ("lines", {"x": psij[1], "y": psij[0]}),
                     ("lines", {"x": psji[0], "y": psji[1]}),
                     ("segments", {"x0": ly - dd, "y0": lx, "x1": ly + dd, "y1": lx}),
                     ("segments", {"x0": kx, "y0": ky - dd, "x1": kx, "y1": ky + dd})]
                d += [("lines", {"x": p[:, 0], "y": p[:, 1]}) for p in ll["pts"]]
                cell.update(kind="lower", xlim=np.array([-1.07, 1.07]) * mlev,
                            ylim=np.array([-1.07, 1.07]) * mlev, draw=d)
            else:
                sij, sji, ll = traces[i, j]
                bi, bj = bsp[vn[j]], bsp[vn[i]]
                psij, psji = _predict_grid(sij), _predict_grid(sji)
                d = [("grid", {"h": -1, "v": -1}),
                     ("lines", {"x": _predy(bi, psij[0]), "y": _predy(bj, psij[1])}),
                     ("lines", {"x": _predy(bi, psji[1]), "y": _predy(bj, psji[0])})]
                d += [("lines", {"x": _predy(bi, p[:, 1]), "y": _predy(bj, p[:, 0])})
                      for p in ll["pts"]]
                cell.update(kind="upper", draw=d)
            panels.append(cell)
    return {"xlab": "Scatter Plot Matrix", "ylab": None, "main": None, "varnames": vn,
            "panels": panels}


def dotplot_coef_data(cf: dict, main: bool = True, transf=None, level: float = 0.95) -> dict:
    """R ``dotplot(coef(m))`` (dotplot.coef.mer = dotplot.ranef.mer on the
    coefficients; no intervals, ``coef`` has no conditional variances)."""
    return dotplot_ranef_data(cf, main, transf, level)


def plot_coef_data(cf: dict) -> dict:
    """R ``plot(coef(m))`` (plot.coef.mer): drop the columns constant over levels,
    then ``plot(ranef)``'s layout. With one varying column R's ``[, j]`` drops the
    frame to a vector and lme4 2.0-6 fails; so does this (ValueError, R's message)."""
    from .accessors import RanefFrame
    reduced = {}
    for nx, f in cf.items():
        keep = {k: v for k, v in f.columns.items() if not np.all(v == v[0])}
        if len(keep) == 1:
            # R's message verbatim (plot.coef.mer with one varying coefficient)
            raise ValueError("argument must be coercible to non-negative integer")
        reduced[nx] = RanefFrame(keep, list(f.row_names))
    return plot_ranef_data(reduced)


# ---- lmList plots (Track P1) ------------------------------------------------------------

def _lmlist_blocks(x, per_fit) -> np.ndarray:
    """nlme's ``fitted/residuals.lmList`` (asList = FALSE): one block per group, in
    ``origOrder`` (first appearance), NA for a failed fit; not the data's row order."""
    from .lmfit import NA_REAL
    names = list(x.fits)
    counts = np.bincount(np.asarray(x.groups.codes)[np.asarray(x.groups.codes) >= 0],
                         minlength=len(x.groups.levels))
    n = dict(zip(x.groups.levels, counts))
    blocks = []
    for k in x.origOrder:
        nm = names[int(k) - 1]
        f = x.fits[nm]
        blocks.append(np.full(n[nm], NA_REAL) if f is None else
                      np.asarray(per_fit(f), dtype=np.float64))
    return np.concatenate(blocks) if blocks else np.zeros(0)


def plot_lmList4_data(x, form: str | None = None, abline=_MISSING, id=None, idLabels=None,
                      grid: bool | None = None) -> dict:
    """R ``plot(<lmList4>, form, abline, id, idLabels, grid)`` (nlme's plot.lmList, as lme4
    uses it): pooled Pearson residuals (``resid(., type = "pool")``) against fitted values,
    both in nlme's group-block order (``origOrder``); default labels for ``id`` are the
    groups in the data's row order, as R pairs them. ``form``: None (R's default) only."""
    from .lmfit import NA_REAL
    from .lmlist import _resid, pooledSD
    if form is not None:
        raise NotImplementedError("plot of an lmList: only the default form "
                                  "resid(., type = \"pool\") ~ fitted(.) is implemented")
    if abline is _MISSING:
        abline = (0.0, 0.0)
    if grid is None:
        grid = True
    psd = float(pooledSD(x))
    xv = _lmlist_blocks(x, lambda f: f.fitted_values)
    yv = _lmlist_blocks(x, lambda f: _resid(f) / psd)
    draw = [("grid", {"h": 3, "v": 3})] if grid else []
    draw.append(("points", {"x": xv, "y": yv}))
    if id is not None:
        if isinstance(id, bool) or not isinstance(id, (int, float)):
            raise NotImplementedError("'id' as a formula is not implemented; give a number")
        if id <= 0 or id >= 1:
            raise ValueError("'id' must be between 0 and 1")
        na = np.isnan(yv)                                   # failed groups: NA in id
        with np.errstate(invalid="ignore"):
            ids = np.abs(yv) > -qnorm(id / 2)
        if idLabels is None:
            g = x.groups
            labels = [g.levels[c] if c >= 0 else "NA" for c in np.asarray(g.codes)]
        else:
            labels = [_as_character(v) for v in idLabels]
            if len(labels) != len(ids):
                raise ValueError("'idLabels' of incorrect length")
        if ids.any():                       # x[ids]: an NA index gives an NA element
            sel = ids | na
            draw.append(("text", {"x": np.where(na, NA_REAL, xv)[sel],
                                  "y": np.where(na, NA_REAL, yv)[sel],
                                  "labels": [None if n else l
                                             for l, k, n in zip(labels, sel, na) if k]}))
        elif na.any():                      # if (any(<NA>)): lattice's panel.error
            draw.append(("error", {"message": "missing value where TRUE/FALSE needed"}))
            return {"xlab": "Fitted values", "ylab": "Standardized residuals", "main": None,
                    "panels": [{"strip": None, "x": xv, "y": yv, "draw": draw}]}
    if abline is not None:
        ab = np.atleast_1d(np.asarray(abline, dtype=np.float64))
        draw.append(("abline", {"a": float(ab[0]), "b": float(ab[1])}) if len(ab) == 2
                    else ("hline", {"y": ab}))
    return {"xlab": "Fitted values", "ylab": "Standardized residuals", "main": None,
            "panels": [{"strip": None, "x": xv, "y": yv, "draw": draw}]}


def plot_lmList4_confint_data(ci, order: int | None = None) -> dict:
    """R ``plot(confint(<lmList4>), order)`` (plot.lmList4.confint): one panel per
    coefficient; groups on the y axis (``ylevels``, at y = 1..n), each group's interval
    as ticks at both ends joined by a segment, a horizontal line per drawn end.
    ``order``: 1-based coefficient (as R) whose interval sums order the groups."""
    arr = np.asarray(ci.values, dtype=np.float64)
    groups, _, coefs = ci.dimnames
    ng, ne, nc = arr.shape
    levs = list(groups)
    if order is not None and round(order) in range(1, nc + 1):     # R's round(): even
        s = arr[:, 0, round(order) - 1] + arr[:, 1, round(order) - 1]   # rowSums, 2 terms
        levs = [levs[k] for k in np.argsort(s, kind="stable")]        # NA last
    pos = {g: float(k + 1) for k, g in enumerate(levs)}
    gy = np.array([pos[g] for g in groups] * ne)
    panels = []
    for k, nm in enumerate(coefs):
        xv = arr[:, :, k].ravel(order="F")
        ok = ~np.isnan(xv)
        xx, yy = xv[ok], gy[ok]
        nams = np.unique(yy)                       # tapply(xx, yy, .): levels sorted
        lo = np.array([xx[yy == v].min() for v in nams])
        hi = np.array([xx[yy == v].max() for v in nams])
        draw = [("hline", {"y": yy}), ("points", {"x": xx, "y": yy}),
                ("segments", {"x0": lo, "y0": nams, "x1": hi, "y1": nams})]
        panels.append({"strip": nm, "x": xv, "y": gy, "draw": draw})
    return {"xlab": "intervals", "ylab": None, "main": None, "ylevels": levs,
            "panels": panels}


def plot_allFit_data(x, abbr: int | None = 16) -> dict:
    """lme4 2.0-6 ``plot.allFit(x, abbr)`` (internal, not registered as a method;
    ggplot2): one panel per fixed effect, each optimizer's estimate (x) against the
    optimizer's (abbreviated) name; ``ylevels`` = the names sorted in code-point order
    (R's ggplot sorts with the locale's collation; the fixture uses C, DESIGN D9 B2),
    drawn at y = 1..n."""
    from .allfit import summary_allFit
    from .rformat import abbreviate
    ss = summary_allFit(x)
    opt = list(ss.fit_names)
    if abbr is not None:
        opt = abbreviate(opt, minlength=abbr)
    lev = sorted(set(opt))
    y = np.array([float(lev.index(o) + 1) for o in opt])
    panels = []
    for j, nm in enumerate(ss.fixef_names):
        v = np.asarray(ss.fixef[:, j], dtype=np.float64)
        panels.append({"strip": nm, "x": v, "y": y, "draw": [("points", {"x": v, "y": y})]})
    return {"xlab": "values", "ylab": "opt", "main": None, "ylevels": lev, "panels": panels}


# ---- matplotlib renderers (tier 1; DESIGN D34) --------------------------------------------
# matplotlib is imported inside the functions and is not a dependency. Artists hold the
# *_data arrays unchanged; the lattice look is not imitated.

def _mpl(name: str):
    import importlib
    try:
        importlib.import_module("matplotlib")
    except ImportError:
        raise ImportError(f"install matplotlib to draw; the data is available via {name}_data()") from None


def _new_axes(n: int) -> list:
    import matplotlib.pyplot as plt
    _, axs = plt.subplots(1, n, squeeze=False)
    return list(axs[0])


def _draw_panel(ax, panel: dict, plot: dict, main_on_axes: bool) -> None:
    from matplotlib.collections import LineCollection
    for kind, a in panel["draw"]:
        if kind == "grid":
            ax.grid(True)
        elif kind == "points":
            ax.plot(a["x"], a["y"], linestyle="none", marker="o", markerfacecolor="none")
        elif kind == "lines":
            ax.plot(a["x"], a["y"])
        elif kind == "segments":
            seg = np.stack([np.c_[a["x0"], a["y0"]], np.c_[a["x1"], a["y1"]]], axis=1)
            seg = seg[~np.isnan(seg).any(axis=(1, 2))]          # NA: not drawn (as R)
            ax.add_collection(LineCollection(list(seg), colors="black"))
        elif kind == "text":
            for x, y, s in zip(a["x"], a["y"], a["labels"]):
                ax.text(x, y, s, ha="center", va="center")
        elif kind == "abline":
            ax.axline((0, a["a"]), slope=a["b"])
        elif kind == "hline":
            for y in a["y"]:
                ax.axhline(y, color="lightgray")
        elif kind == "vline":
            for x in a["x"]:
                ax.axvline(x, color="lightgray")
    if plot.get("xlab") is not None:
        ax.set_xlabel(plot["xlab"])
    if plot.get("ylab") is not None:
        ax.set_ylabel(plot["ylab"])
    if plot.get("ylevels") is not None:
        ax.set_yticks(range(1, len(plot["ylevels"]) + 1), labels=plot["ylevels"])
    title = panel["strip"] if panel["strip"] is not None else (plot["main"] if main_on_axes else None)
    if title is not None:
        ax.set_title(title)
    ax.autoscale_view()


def _render(plot: dict, axes) -> list:
    """Draw every panel of one plot on ``axes`` (created if None); main on the figure
    when the panels have strips."""
    n = len(plot["panels"])
    axes = _new_axes(n) if axes is None else list(axes)
    if len(axes) != n:
        raise ValueError(f"need {n} axes (one per panel), got {len(axes)}")
    strips = any(p["strip"] is not None for p in plot["panels"])
    for ax, panel in zip(axes, plot["panels"]):
        _draw_panel(ax, panel, plot, main_on_axes=not strips)
    if strips and plot.get("main") is not None:
        axes[0].figure.suptitle(plot["main"])
    return axes


def _render_list(plots_: dict, axes) -> dict:
    """A named list of plots (one per grouping factor): ``axes`` is one sequence for
    all their panels, in order; returns name -> list of Axes."""
    total = sum(len(p["panels"]) for p in plots_.values())
    if axes is not None and total != len(list(axes)):
        raise ValueError(f"need {total} axes (one per panel), got {len(list(axes))}")
    out, pos = {}, 0
    for nx, p in plots_.items():
        n = len(p["panels"])
        out[nx] = _render(p, None if axes is None else list(axes)[pos:pos + n])
        pos += n
    return out


def plot_merMod(m, form: str | None = None, abline=_MISSING, id=None, idLabels=None,
                grid: bool | None = None, ax=None, axes=None):
    """Draw ``plot_merMod_data(...)``: one Axes (``ax``); with ``form``'s ``| factor``
    one per panel (``axes``, returned as a list)."""
    _mpl("plot_merMod")
    d = plot_merMod_data(m, form, abline, id, idLabels, grid)
    if d["panels"][0]["strip"] is None:
        if axes is not None:
            raise TypeError("a single-panel plot takes ax=, not axes=")
        return _render(d, None if ax is None else [ax])[0]
    if ax is not None:
        raise TypeError("a multi-panel plot takes axes= (one per panel), not ax=")
    return _render(d, axes)


def qqmath_merMod(m, id=None, idLabels=None, ax=None):
    """Draw ``qqmath_merMod_data(...)`` on one Axes."""
    _mpl("qqmath_merMod")
    return _render(qqmath_merMod_data(m, id, idLabels), None if ax is None else [ax])[0]


def dotplot_ranef(re: dict, main: bool = True, transf=None, level: float = 0.95, axes=None) -> dict:
    """Draw ``dotplot_ranef_data(...)``: grouping factor -> list of Axes (one per term)."""
    _mpl("dotplot_ranef")
    return _render_list(dotplot_ranef_data(re, main, transf, level), axes)


def qqmath_ranef(re: dict, main: bool = True, level: float = 0.95, axes=None) -> dict:
    """Draw ``qqmath_ranef_data(...)``: grouping factor -> list of Axes (one per term)."""
    _mpl("qqmath_ranef")
    return _render_list(qqmath_ranef_data(re, main, level), axes)


def xyplot_profile(pr, levels=None, conf=(0.5, 0.8, 0.9, 0.95, 0.99), absVal: bool = False,
                   which=None, axes=None) -> list:
    """Draw ``xyplot_profile_data(...)``: a list of Axes, one per parameter."""
    _mpl("xyplot_profile")
    return _render(xyplot_profile_data(pr, levels, conf, absVal, which), axes)
