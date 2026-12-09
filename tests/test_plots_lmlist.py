"""Track P1: plot(<lmList4>) (nlme's plot.lmList) and plot(confint(<lmList4>))
(plot.lmList4.confint) vs genuine R (tests/fixtures/plots/lmlist_*/, generator
tools/gen_fixture_plots.R): every drawing call bitwise, labels byte-equal, R's errors."""
from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np
import pytest

from test_helpers_vcconv import load_dataset
from test_plots import diffs, fixture, r_plot

from lme4python import lmlist as LL
from lme4python import plots
from lme4python.rformula import RFactor


def _reversed(d: dict) -> dict:
    """sleepstudy[180:1, ]."""
    return {k: (RFactor(v.levels, v.codes[::-1].copy(), v.ordered) if isinstance(v, RFactor)
                else v[::-1].copy()) for k, v in d.items()}


CASES = {"lmlist_ss": ("Reaction ~ Days | Subject", lambda: load_dataset("sleepstudy"), {}),
         "lmlist_ssrev": ("Reaction ~ Days | Subject",
                          lambda: _reversed(load_dataset("sleepstudy")), {}),
         "lmlist_gtfail": ("TICKS ~ YEAR | LOCATION", lambda: load_dataset("grouseticks"), {}),
         "lmlist_cbpp": ("cbind(incidence, size - incidence) ~ period | herd",
                         lambda: load_dataset("cbpp"), {"family": "binomial"})}
# the R calls of each plot key (tools/gen_fixture_plots.R, LML)
CALLS = {"plot": ("plot", {}), "plot_id": ("plot", {"id": 0.05}),
         "plot_idlab": ("plot", {"id": 0.1, "idLabels": [f"o{i}" for i in range(1, 181)]}),
         "plot_h": ("plot", {"abline": 1, "grid": False}),
         "ci": ("ci", {}), "ci_ord": ("ci", {"order": 1}),
         "ci_pool": ("ci", {"order": 2, "pool": True})}
CALLS_CASE = {("lmlist_gtfail", "ci_ord"): ("ci", {"order": 3}),
              ("lmlist_cbpp", "plot_id"): ("plot", {"id": 0.2})}


@lru_cache(maxsize=None)
def fm(case: str):
    form, data, kw = CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LL.lmList(form, data(), **kw)


def run(case: str, k: str):
    what, kw = CALLS_CASE.get((case, k), CALLS[k])
    x = fm(case)
    if what == "plot":
        return plots.plot_lmList4_data(x, **kw)
    kw = dict(kw)
    ci = LL.confint(x, pool=kw.pop("pool", None))
    return plots.plot_lmList4_confint_data(ci, **kw)


KEYS = [(c, k) for c in CASES for k in fixture(c)[1]["plots"]]


@pytest.mark.parametrize("case,k", KEYS)
def test_lmlist_plots(case, k):
    _, T = fixture(case)
    if k + "_error" in T:
        with pytest.raises(ValueError) as e:
            run(case, k)
        assert str(e.value) == T[k + "_error"][0]
        return
    r = r_plot(case, k)
    for kind, a in r["panels"][0]["draw"]:
        if kind == "text":                        # R's NA_character_ (written "NA") = None
            a["labels"] = [None if s == "NA" else s for s in a["labels"]]
    assert diffs(run(case, k), r) == []


def test_lmlist_plot_controls():
    """Block order (origOrder vs rows), label pairing, ordering by a coefficient."""
    case = "lmlist_ssrev"
    d = run(case, "plot")
    p = d["panels"][0]
    o = np.argsort(np.concatenate([np.flatnonzero(np.asarray(fm(case).groups.codes) == g)
                                   for g in range(18)]))            # back to row order
    pts = dict(p["draw"])["points"]
    pts["x"], pts["y"] = pts["x"][o], pts["y"][o]
    assert diffs(d, r_plot(case, "plot")) != []
    d = run(case, "plot_id")
    t = dict(d["panels"][0]["draw"])["text"]
    t["labels"] = sorted(t["labels"])
    assert diffs(d, r_plot(case, "plot_id")) != []
    ci = LL.confint(fm("lmlist_ss"))
    assert diffs(plots.plot_lmList4_confint_data(ci, order=2), r_plot("lmlist_ss", "ci_ord")) != []


def test_lmlist_plot_na_controls():
    """R's x[ids] keeps an NA element per NA index; a panel error stops the panel."""
    d = run("lmlist_gtfail", "plot_id")
    t = dict(d["panels"][0]["draw"])["text"]
    keep = ~np.isnan(t["x"])
    t.update(x=t["x"][keep], y=t["y"][keep], labels=[s for s, k in zip(t["labels"], keep) if k])
    assert diffs(d, r_plot("lmlist_gtfail", "plot_id")) != []
    d = run("lmlist_cbpp", "plot_id")
    d["panels"][0]["draw"][-1] = ("abline", {"a": 0.0, "b": 0.0})
    assert diffs(d, r_plot("lmlist_cbpp", "plot_id")) != []
