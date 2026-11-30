"""Track Z3: tier-1 matplotlib renderers (DESIGN D34). Tested by data, never by
pixels: every artist holds exactly the ``*_data`` arrays (bytes), and the axis
labels / titles / tick labels equal R's strings (fixture tests/fixtures/plots).
Skipped when matplotlib is not installed (it is not a dependency)."""
from __future__ import annotations

import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from test_plots import model, prof, r_plot  # noqa: E402

from lme4python import plots, ranef  # noqa: E402


def b(a) -> bytes:
    return np.asarray(a, dtype="<f8").tobytes()


def artist_diffs(ax, panel: dict) -> list[str]:
    """Compare the artists on ``ax`` with one panel's draw list, in creation order."""
    bad = []
    lines, cols, texts = list(ax.lines), list(ax.collections), list(ax.texts)
    for kind, a in panel["draw"]:
        if kind in ("points", "lines"):
            ln = lines.pop(0)
            if ln.get_xydata().tobytes() != b(np.c_[a["x"], a["y"]]):
                bad.append(kind)
            if (ln.get_linestyle() == "None") != (kind == "points"):
                bad.append(kind + " style")
        elif kind == "abline":
            ln = lines.pop(0)
            if b(ln.get_xy1()) != b([0, a["a"]]) or b([ln.get_slope()]) != b([a["b"]]):
                bad.append("abline")
        elif kind in ("hline", "vline"):
            key, get = ("y", "get_ydata") if kind == "hline" else ("x", "get_xdata")
            for v in a[key]:
                if b(getattr(lines.pop(0), get)()) != b([v, v]):
                    bad.append(kind)
        elif kind == "segments":
            seg = np.stack([np.c_[a["x0"], a["y0"]], np.c_[a["x1"], a["y1"]]], axis=1)
            seg = seg[~np.isnan(seg).any(axis=(1, 2))]
            got = cols.pop(0).get_segments()
            if len(got) != len(seg) or any(b(g) != b(s) for g, s in zip(got, seg)):
                bad.append("segments")
        elif kind == "text":
            for x, y, s in zip(a["x"], a["y"], a["labels"]):
                t = texts.pop(0)
                if b(t.get_position()) != b([x, y]) or t.get_text() != s:
                    bad.append("text")
    if lines or cols or texts:
        bad.append(f"extra artists {len(lines)} {len(cols)} {len(texts)}")
    return bad


def label_diffs(axes, r: dict) -> list[str]:
    """Axis labels, panel titles (strip, or main for one unstripped panel), suptitle
    and factor tick labels vs R's strings."""
    bad = []
    for ax, (i, rp) in zip(axes, enumerate(r["panels"])):
        if ax.get_xlabel() != (r["xlab"] or "") or ax.get_ylabel() != (r["ylab"] or ""):
            bad.append(f"labels {ax.get_xlabel()!r} {ax.get_ylabel()!r}")
        title = r["strips"][i] if r["strips"] is not None else (r["main"] or "")
        if ax.get_title() != title:
            bad.append(f"title {ax.get_title()!r} != {title!r}")
        if r["ylevels"] is not None and [t.get_text() for t in ax.get_yticklabels()] != r["ylevels"]:
            bad.append("ylevels")
    if r["strips"] is not None and r["main"] is not None:
        st = axes[0].figure._suptitle
        if st is None or st.get_text() != r["main"]:
            bad.append("suptitle")
    return bad


def check(axes, data: dict, r: dict) -> None:
    assert len(axes) == len(data["panels"]) == len(r["panels"])
    for ax, p in zip(axes, data["panels"]):
        assert artist_diffs(ax, p) == []
    assert label_diffs(axes, r) == []


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.mark.parametrize("case", ["sleepstudy", "penicillin", "cbpp"])
def test_render_merMod(case):
    m = model(case)
    ax = plots.plot_merMod(m, id=0.05)
    check([ax], plots.plot_merMod_data(m, id=0.05), r_plot(case, "plot_id"))
    ax = plots.qqmath_merMod(m, id=0.05)
    check([ax], plots.qqmath_merMod_data(m, id=0.05), r_plot(case, "qq_id"))
    _, given = plt.subplots()
    assert plots.plot_merMod(m, ax=given) is given            # the caller's Axes, no new figure


def test_render_merMod_form():
    m = model("sleepstudy")
    form = 'resid(., type = "pearson") ~ fitted(.) | Subject'
    axes = plots.plot_merMod(m, form)
    check(axes, plots.plot_merMod_data(m, form), r_plot("sleepstudy", "plot_form"))
    with pytest.raises(TypeError, match="axes="):
        plots.plot_merMod(m, form, ax=axes[0])


@pytest.mark.parametrize("case", ["sleepstudy", "penicillin", "cbpp"])
def test_render_ranef(case):
    re = ranef(model(case))
    for fn, k in ((plots.dotplot_ranef, "dot"), (plots.qqmath_ranef, "qqre")):
        drawn = fn(re)
        data = getattr(plots, fn.__name__ + "_data")(re)
        assert list(drawn) == list(data)
        for nx in drawn:
            check(drawn[nx], data[nx], r_plot(case, f"{k}_{nx}"))


def test_render_ranef_given_axes():
    re = ranef(model("penicillin"))                    # 2 factors x 1 term = 2 panels
    _, axs = plt.subplots(1, 2)
    drawn = plots.dotplot_ranef(re, axes=axs)
    assert drawn["plate"] == [axs[0]] and drawn["sample"] == [axs[1]]
    with pytest.raises(ValueError, match="need 2 axes"):
        plots.qqmath_ranef(re, axes=axs[:1])


@pytest.mark.parametrize("case", ["sleepstudy", "penicillin"])
def test_render_profile(case):
    pr = prof(case)
    for k, kw in (("prof", {}), ("prof_abs", {"absVal": True})):
        axes = plots.xyplot_profile(pr, **kw)
        check(axes, plots.xyplot_profile_data(pr, **kw), r_plot(case, k))


def test_render_control():
    """A shifted point or a wrong label is caught."""
    m = model("sleepstudy")
    ax = plots.plot_merMod(m, id=0.05)
    d = plots.plot_merMod_data(m, id=0.05)
    d["panels"][0]["draw"][1][1]["x"] = d["panels"][0]["draw"][1][1]["x"] + 1e-12
    assert artist_diffs(ax, d["panels"][0]) == ["points"]
    r = r_plot("sleepstudy", "plot_id")
    ax.set_xlabel("fitted")
    assert label_diffs([ax], r) != []
