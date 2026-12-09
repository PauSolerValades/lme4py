"""Track Z3: plot data vs genuine R lattice objects (tests/fixtures/plots/<case>/,
generator tools/gen_fixture_plots.R). Every value bitwise, every label byte-equal.

The fixture holds, per plot, the trellis object's labels / panel.args and every
drawing call the panel function made when R printed it (traced lattice
primitives). ``r_plot`` turns those calls into the ``draw`` list format of
lme4python.plots (an R abline call -> "abline"/"hline"/"vline" entries; scalars
recycled as R does) and ``check`` compares them with the Python data.
"""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

from blas_tolerance import IS_SCIPY, TOL
import pytest

from fixtures_io import read_fixture
from test_random_terms import load

from lme4python import lmer
from lme4python import plots

FX = Path(__file__).parent / "fixtures" / "plots"


# ---- fixture side ---------------------------------------------------------------------

@lru_cache(maxsize=None)
def fixture(case: str):
    d = FX / case
    T = {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}
    return read_fixture(d), T


def r_plot(case: str, k: str) -> dict:
    """R's plot k as {"xlab", "ylab", "main", "strips", "ylevels", "panels"}."""
    R, T = fixture(case)
    one = lambda key: T[key][0] if key in T else None      # noqa: E731
    out = {"xlab": one(k + "_xlab"), "ylab": one(k + "_ylab"), "main": one(k + "_main"),
           "strips": T.get(k + "_strip", T.get(k + "_condlevels")),
           "ylevels": T.get(k + "_ylevels")}
    npanel = int(one(k + "_npanel"))
    panels = [{"x": R[f"{k}_p{i}_x"], "y": R.get(f"{k}_p{i}_y"), "draw": [],
               "xlim": R.get(f"{k}_xlim{i}")} for i in range(1, npanel + 1)]
    for j, call in enumerate(T[k + "_calls"], start=1):
        if not call:
            continue
        p, fn = call.split(":")
        a = {n: R[f"{k}_c{j}_{n}"] for n in ("x", "y", "x0", "y0", "x1", "y1", "a", "b", "h", "v")
             if f"{k}_c{j}_{n}" in R}
        draw = panels[int(p) - 1]["draw"]
        if fn == "grid":
            draw.append(("grid", {"h": int(a["h"][0]), "v": int(a["v"][0])}))
        elif fn in ("points", "lines"):
            draw.append((fn, {"x": a["x"], "y": a["y"]}))
        elif fn == "text":
            draw.append(("text", {"x": a["x"], "y": a["y"], "labels": T[f"{k}_c{j}_labels"]}))
        elif fn == "segments":
            n = max(len(a[s]) for s in ("x0", "y0", "x1", "y1"))
            draw.append(("segments", {s: np.resize(a[s], n) for s in ("x0", "y0", "x1", "y1")}))
        elif fn == "abline":
            if "a" in a:
                coef = np.r_[a["a"], a["b"]]
                draw.append(("abline", {"a": coef[0], "b": coef[1]}))
            if "h" in a:
                draw.append(("hline", {"y": a["h"]}))
            if "v" in a:
                draw.append(("vline", {"x": a["v"]}))
        elif fn == "error":                                  # lattice's panel.error (Track P1)
            draw.append(("error", {"message": T[f"{k}_c{j}_message"][0]}))
        else:
            raise AssertionError(fn)
    out["panels"] = panels
    return out


def nan_bits(a) -> bytes:
    a = np.array(a, dtype="<f8").ravel()
    a[np.isnan(a)] = np.nan                       # R's NA payload vs NaN (pitfall 113)
    return a.tobytes()


def same_nums(a, b, strict: bool = False) -> bool:
    """Bitwise on the dev build. On a scipy-openblas wheel (DESIGN E6, option A) the
    plot coordinates built from an `lmList`/profile move by <= 5.7e-14 absolute
    through BLAS-solved splines, so the measured `coord` tolerance applies; see
    tests/blas_tolerance.py."""
    A, B = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if IS_SCIPY and not strict and A.shape == B.shape:
        return bool(np.allclose(A, B, rtol=TOL["coord"][0], atol=TOL["coord"][1], equal_nan=True))
    return nan_bits(a) == nan_bits(b)


def diffs(py: dict, r: dict, strict: bool = False) -> list[str]:
    """Every mismatch between Python plot data and R's (empty = identical).
    ``strict`` compares bits on a wheel too: the controls use it, since their point
    is that a deliberate perturbation is detected (E6's tolerance would hide a
    1-ulp one)."""
    bad = [f"{k}: {py.get(k)!r} != {r[k]!r}" for k in ("xlab", "ylab", "main")
           if py.get(k) != r[k]]
    strips = [p["strip"] for p in py["panels"]]
    if r["strips"] is not None and strips != r["strips"]:
        bad.append(f"strips {strips} != {r['strips']}")
    if r["strips"] is None and any(s is not None for s in strips):
        bad.append(f"strips {strips} != None")
    if r["ylevels"] is not None and py.get("ylevels") != r["ylevels"]:
        bad.append(f"ylevels {py.get('ylevels')} != {r['ylevels']}")
    if len(py["panels"]) != len(r["panels"]):
        return bad + [f"{len(py['panels'])} panels != {len(r['panels'])}"]
    for i, (pp, rp) in enumerate(zip(py["panels"], r["panels"]), start=1):
        for ax in ("x", "y"):
            if rp[ax] is not None and not same_nums(pp[ax], rp[ax], strict):
                bad.append(f"panel {i} {ax}")
        if rp["xlim"] is not None and "xlim" in pp and not same_nums(pp["xlim"], rp["xlim"], strict):
            bad.append(f"panel {i} xlim")
        kinds, rkinds = [d[0] for d in pp["draw"]], [d[0] for d in rp["draw"]]
        if kinds != rkinds:
            bad.append(f"panel {i} draw {kinds} != {rkinds}")
            continue
        for j, ((kind, a), (_, b)) in enumerate(zip(pp["draw"], rp["draw"])):
            if set(a) != set(b):
                bad.append(f"panel {i} {kind}#{j} keys {sorted(a)} != {sorted(b)}")
                continue
            for key in a:
                if key in ("labels", "message") or kind == "grid":
                    if list(a[key]) != list(b[key]) if key == "labels" else a[key] != b[key]:
                        bad.append(f"panel {i} {kind}#{j} {key}")
                elif not same_nums(a[key], b[key], strict):
                    bad.append(f"panel {i} {kind}#{j} {key}")
    return bad


# ---- models ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def model(case: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if case == "sleepstudy":
            m = lmer("Reaction ~ Days + (Days | Subject)", load("acc_intercept"))
        elif case == "penicillin":
            m = lmer("diameter ~ 1 + (1 | plate) + (1 | sample)", load("acc_penicillin"))
        else:
            from lme4python.glmer import glmer
            from test_glmer import FIX, load_data
            m = glmer("cbind(incidence, size - incidence) ~ period + (1 | herd)",
                      load_data(FIX / "cbpp_binomial_nAGQ1"), family="binomial")
    R, _ = fixture(case)
    assert nan_bits(list(m.fixef.values())) == nan_bits(R["fixef"])
    assert nan_bits(m.theta) == nan_bits(R["theta"])
    return m


CASES = ["sleepstudy", "penicillin", "cbpp"]


# ---- plot.merMod / qqmath.merMod ----------------------------------------------------------

@pytest.mark.parametrize("case", CASES)
def test_plot_merMod(case):
    m = model(case)
    assert diffs(plots.plot_merMod_data(m), r_plot(case, "plot")) == []
    assert diffs(plots.plot_merMod_data(m, id=0.05), r_plot(case, "plot_id")) == []
    lab = [f"o{i}" for i in range(1, len(m.mu) + 1)]
    assert diffs(plots.plot_merMod_data(m, id=0.2, idLabels=lab), r_plot(case, "plot_idlab")) == []


def test_plot_merMod_form():
    m = model("sleepstudy")
    form = 'resid(., type="pearson") ~ fitted(.) | Subject'
    assert diffs(plots.plot_merMod_data(m, form), r_plot("sleepstudy", "plot_form")) == []
    with pytest.raises(NotImplementedError, match="only"):
        plots.plot_merMod_data(m, "Reaction ~ fitted(.)")


@pytest.mark.parametrize("case", CASES)
def test_qqmath_merMod(case):
    m = model(case)
    assert diffs(plots.qqmath_merMod_data(m), r_plot(case, "qq")) == []
    assert diffs(plots.qqmath_merMod_data(m, id=0.05), r_plot(case, "qq_id")) == []


def test_plot_controls():
    """Each mechanism can fail: wrong id level, wrong default abline, other quantiles."""
    m = model("sleepstudy")
    assert diffs(plots.plot_merMod_data(m, id=0.1), r_plot("sleepstudy", "plot_id"), strict=True) != []
    assert diffs(plots.plot_merMod_data(m, abline=None), r_plot("sleepstudy", "plot"), strict=True) != []
    assert diffs(plots.qqmath_merMod_data(m, id=0.1), r_plot("sleepstudy", "qq_id"), strict=True) != []


# ---- ranef plots ------------------------------------------------------------------------

def _rexp(v):
    import math
    return np.array([math.exp(t) for t in v])            # R's exp = libm (pitfall 115)


def _list_diffs(py: dict, case: str, k: str, strict: bool = False) -> list[str]:
    _, T = fixture(case)
    assert list(py) == T[k + "_names"]
    return [f"{nx}: {d}" for nx in py for d in diffs(py[nx], r_plot(case, f"{k}_{nx}"),
                                                          strict=strict)]


@pytest.mark.parametrize("case", CASES)
def test_dotplot_ranef(case):
    from lme4python import ranef
    re = ranef(model(case))
    assert _list_diffs(plots.dotplot_ranef_data(re), case, "dot") == []
    assert _list_diffs(plots.dotplot_ranef_data(re, level=0.8, main=False), case, "dot_lev") == []
    assert _list_diffs(plots.dotplot_ranef_data(re, transf=_rexp), case, "dot_exp") == []


@pytest.mark.parametrize("case", CASES)
def test_qqmath_ranef(case):
    from lme4python import ranef
    m = model(case)
    assert _list_diffs(plots.qqmath_ranef_data(ranef(m)), case, "qqre") == []
    assert _list_diffs(plots.qqmath_ranef_data(ranef(m, condVar=False)), case, "qqre_nocv") == []


@pytest.mark.parametrize("case", ["sleepstudy", "penicillin"])
def test_plot_ranef(case):
    from lme4python import ranef
    assert _list_diffs(plots.plot_ranef_data(ranef(model(case))), case, "plotre") == []


def test_ranef_plot_controls():
    """level, transf (numpy exp, pitfall 115) and the level order must be able to fail."""
    from lme4python import ranef
    re = ranef(model("sleepstudy"))
    assert _list_diffs(plots.dotplot_ranef_data(re, level=0.9), "sleepstudy", "dot", strict=True) != []
    assert _list_diffs(plots.dotplot_ranef_data(re, transf=np.exp), "sleepstudy", "dot_exp", strict=True) != []
    d = plots.dotplot_ranef_data(re)
    d["Subject"]["ylevels"] = sorted(d["Subject"]["ylevels"])
    assert _list_diffs(d, "sleepstudy", "dot", strict=True) != []
    assert _list_diffs(plots.qqmath_ranef_data(re, level=0.9), "sleepstudy", "qqre", strict=True) != []


def test_grid_native_range():
    """current.panel.limits()$xlim (recorded at draw time) = plots._panel_xrange of
    lattice's x.limits, on every recorded panel; x.limits itself differs on many."""
    import re
    n = differ = 0
    for case in CASES:
        R, _ = fixture(case)
        for k, v in R.items():
            m = re.match(r"(.*)_dlim(\d+)$", k)
            lim = m and R.get(f"{m[1]}_xlim{m[2]}", R.get(f"{m[1]}_xlim"))
            if lim is None or not m:
                continue
            n += 1
            differ += lim.tobytes() != v.tobytes()
            assert plots._panel_xrange(lim).tobytes() == v.tobytes(), k
    assert n == 117 and differ > 0


# ---- xyplot(profile) ------------------------------------------------------------------------

@lru_cache(maxsize=None)
def prof(case: str):
    from lme4python.profiling import profile
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return profile(model(case))


@pytest.mark.parametrize("case", ["sleepstudy", "penicillin"])
def test_xyplot_profile(case):
    pr = prof(case)
    _, T = fixture(case)
    for k, kw in (("prof", {}), ("prof_abs", {"absVal": True}),
                  ("prof_conf", {"conf": (0.9, 0.5), "which": "theta_"})):
        d = plots.xyplot_profile_data(pr, **kw)
        assert diffs(d, r_plot(case, k)) == [], k
        assert [p["name"] for p in d["panels"]] == T[k + "_condlevels"]


def test_xyplot_profile_controls():
    """lattice's axis padding decides the spline's x range; levels decide the points."""
    pr = prof("penicillin")
    d = plots.xyplot_profile_data(pr)
    p = d["panels"][0]
    lines = dict(p["draw"])["lines"]
    lo, hi = p["xlim"]
    p["xlim"] = np.array([lo - 0.01 * (hi - lo), hi])
    assert diffs(d, r_plot("penicillin", "prof"), strict=True) != []
    assert diffs(plots.xyplot_profile_data(pr, conf=(0.5, 0.8, 0.9, 0.95, 0.98)),
                 r_plot("penicillin", "prof")) != []
    assert len(lines["x"]) == 101
    with pytest.raises(NotImplementedError, match="theta_"):
        plots.xyplot_profile_data(pr, which="(Intercept)")
    with pytest.raises(ValueError, match="strictly between"):
        plots.xyplot_profile_data(pr, conf=(0.5, 1.0))


# ---- renderers without matplotlib ---------------------------------------------------------

def test_renderers_need_matplotlib(monkeypatch):
    """Without matplotlib a renderer raises the clear ImportError (data still works)."""
    import sys
    monkeypatch.setitem(sys.modules, "matplotlib", None)     # import matplotlib -> ImportError
    m = model("penicillin")
    for fn, arg in ((plots.plot_merMod, m), (plots.qqmath_merMod, m)):
        with pytest.raises(ImportError, match=r"^install matplotlib to draw; the data is "
                                              rf"available via {fn.__name__}_data\(\)$"):
            fn(arg)
    with pytest.raises(ImportError, match="dotplot_ranef_data"):
        plots.dotplot_ranef({})
    with pytest.raises(ImportError, match="qqmath_ranef_data"):
        plots.qqmath_ranef({})
    with pytest.raises(ImportError, match="xyplot_profile_data"):
        plots.xyplot_profile(None)


def test_import_does_not_load_matplotlib():
    import subprocess
    import sys
    code = "import sys, lme4python, lme4python.plots; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parent.parent)


# ---- tier 2: densityplot(profile), coef plots, plot.allFit, strip labels -----------------

@pytest.mark.parametrize("case", ["sleepstudy", "penicillin"])
def test_densityplot_profile(case):
    pr = prof(case)
    _, T = fixture(case)
    for k, kw in (("dens", {}), ("dens_np", {"npts": 51, "upper": 0.99})):
        d = plots.densityplot_profile_data(pr, **kw)
        assert diffs(d, r_plot(case, k)) == [], k
        assert [p["name"] for p in d["panels"]] == T[k + "_condlevels"]


def test_densityplot_controls(monkeypatch):
    """A shifted upper bound or numpy's exp in dnorm (pitfall 115) must fail."""
    pr = prof("sleepstudy")
    assert diffs(plots.densityplot_profile_data(pr, upper=0.998), r_plot("sleepstudy", "dens"), strict=True) != []
    assert plots._dnorm(1.5) == 0.12951759566589174          # R: sprintf("%.17g", dnorm(1.5))
    monkeypatch.setattr(plots, "_dnorm",
                        lambda x: plots._M_1_SQRT_2PI * float(np.exp(np.array([-0.5 * x * x]))[0]))
    assert diffs(plots.densityplot_profile_data(pr), r_plot("sleepstudy", "dens"), strict=True) != []


@pytest.mark.parametrize("case", CASES)
def test_coef_plots(case):
    from lme4python import coef
    cf = coef(model(case))
    assert _list_diffs(plots.dotplot_coef_data(cf), case, "dotcoef") == []
    _, T = fixture(case)
    if "plotcoef_error" in T:                        # R fails: one varying column
        with pytest.raises(ValueError, match=T["plotcoef_error"][0]):
            plots.plot_coef_data(cf)
    else:
        assert _list_diffs(plots.plot_coef_data(cf), case, "plotcoef") == []


@lru_cache(maxsize=None)
def allfit():
    from lme4python import allFit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return allFit(model("sleepstudy"), verbose=False)


@pytest.mark.parametrize("abbr", [16, 4])
def test_plot_allFit(abbr):
    R, T = fixture("sleepstudy")
    k = f"allfit{abbr}"
    d = plots.plot_allFit_data(allfit(), abbr=abbr)
    assert (d["xlab"], d["ylab"]) == (T[k + "_xlab"][0], T[k + "_ylab"][0])
    assert [p["strip"] for p in d["panels"]] == T[k + "_strip"]
    for i, p in enumerate(d["panels"], start=1):
        assert d["ylevels"] == T[f"{k}_ylevels{i}"]
        pts = dict(p["draw"])["points"]
        assert nan_bits(pts["x"]) == nan_bits(R[f"{k}_p{i}_x"])
        assert nan_bits(pts["y"]) == nan_bits(R[f"{k}_p{i}_y"])
    # control: the locale's collation (en_US puts bobyqa before Nelder_Mead) is not ours
    assert sorted(d["ylevels"], key=str.lower) != T[f"{k}_ylevels1"]


def test_strip_labels():
    _, T = fixture("strip")
    assert [plots._strip_expr(n) for n in T["names"]] == T["strip"]
