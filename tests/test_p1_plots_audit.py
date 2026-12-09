"""Track P1 re-audit of Track Z3's "not run vs R" plot items against lme4 2.1-0
(tests/fixtures/plots/audit_*/, generator tools/gen_fixture_plots.R): id labels of an
na.exclude fit and of a nested (1 | a/b) fit, two terms for one factor (postVar list),
ties (singular fit), plot(m, form | <column>), densityplot's upper-bound search and a
profile with a NULL forward spline (xyplot's linear-interpolation fallback, splom)."""
from __future__ import annotations

import copy
import warnings
from functools import lru_cache

import numpy as np
import pytest

from test_confint import load_src
from test_helpers_vcconv import load_dataset
from test_plots import diffs, fixture, model, nan_bits, r_plot
from test_plots_splom import splom_diffs
from test_random_terms import load

from lme4python import lmer, ranef
from lme4python import plots
from lme4python.profiling import profile


def _na_labels(r: dict) -> dict:
    for p in r["panels"]:
        for kind, a in p["draw"]:
            if kind == "text":                   # R's NA_character_ (written "NA") = None
                a["labels"] = [None if s == "NA" else s for s in a["labels"]]
    return r


@lru_cache(maxsize=None)
def fit(case: str):
    R, _ = fixture(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if case == "audit_naexclude":
            d = dict(load("acc_intercept"))
            d["Reaction"] = R["data_Reaction"]
            m = lmer("Reaction ~ Days + (Days | Subject)", d, na_action="na.exclude")
        elif case == "audit_nested":
            m = lmer("strength ~ 1 + (1 | batch/cask)", load_dataset("Pastes"))
        elif case == "audit_twoterm":
            m = lmer("Reaction ~ Days + (1 | Subject) + (0 + Days | Subject)", load("acc_intercept"))
        elif case == "audit_ties":
            m = lmer("Yield ~ 1 + (1 | Batch)", load_src("Dyestuff2"))
        elif case == "audit_cond":
            m = model("cbpp")
        else:
            m = lmer("Yield ~ 1 + (1 | Batch)", load("acc_dyestuff"))
    assert nan_bits(list(m.fixef.values())) == nan_bits(R["fixef"])
    assert nan_bits(m.theta) == nan_bits(R["theta"])
    return m


@pytest.mark.parametrize("case", ["audit_naexclude", "audit_nested"])
def test_id_labels(case):
    """R pairs the padded residuals' id with model-frame labels (na.exclude: NA entries
    for NA indices); nested factors label as interaction(cask:batch, batch)."""
    m = fit(case)
    _, T = fixture(case)
    calls = {"plot": {}, "plot_id": {"id": 0.05}, "qq_id": {"id": 0.05},
             "plot_idlab": {"id": 0.05, "idLabels": [f"o{i}" for i in range(1, 181)]}}
    if case == "audit_nested":
        calls = {"plot_id": {"id": 0.4}, "qq_id": {"id": 0.4}}
    for k in T["plots"]:
        fn = plots.qqmath_merMod_data if k.startswith("qq") else plots.plot_merMod_data
        assert diffs(fn(m, **calls[k]), _na_labels(r_plot(case, k))) == [], k


def test_twoterm_ranef_plots():
    """Two terms for one factor: dotplot with both terms' intervals; qqmath with condVar
    is R's error; without condVar and plot(ranef) as usual."""
    from test_plots import _list_diffs
    m = fit("audit_twoterm")
    _, T = fixture("audit_twoterm")
    assert _list_diffs(plots.dotplot_ranef_data(ranef(m)), "audit_twoterm", "dot") == []
    with pytest.raises(ValueError) as e:
        plots.qqmath_ranef_data(ranef(m))
    assert str(e.value) == T["qqre_error"][0]
    assert _list_diffs(plots.qqmath_ranef_data(ranef(m, condVar=False)), "audit_twoterm",
                       "qqre_nocv") == []
    assert _list_diffs(plots.plot_ranef_data(ranef(m)), "audit_twoterm", "plotre") == []


def test_ties():
    from test_plots import _list_diffs
    m = fit("audit_ties")
    assert _list_diffs(plots.dotplot_ranef_data(ranef(m)), "audit_ties", "dot") == []
    assert _list_diffs(plots.qqmath_ranef_data(ranef(m)), "audit_ties", "qqre") == []
    assert _list_diffs(plots.qqmath_ranef_data(ranef(m, condVar=False)), "audit_ties",
                       "qqre_nocv") == []


def test_conditioned_form():
    """| <numeric column> (lattice shingle, strips "{ v }") and | <factor> not grouping."""
    form = 'resid(., type = "pearson") ~ fitted(.) | '
    d = plots.plot_merMod_data(model("sleepstudy"), form + "Days")
    assert diffs(d, r_plot("audit_cond", "form_days")) == []
    d = plots.plot_merMod_data(fit("audit_cond"), form + "period")
    assert diffs(d, r_plot("audit_cond", "form_period")) == []
    # a level of the data's factor that no row uses gets no panel (drop.unused.levels)
    from lme4python.glmer import glmer
    from test_glmer import FIX, load_data
    from lme4python.rformula import RFactor
    data = dict(load_data(FIX / "cbpp_binomial_nAGQ1"))
    p = data["period"]
    data["period"] = RFactor(["5"] + list(p.levels), np.asarray(p.codes) + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m5 = glmer("cbind(incidence, size - incidence) ~ period + (1 | herd)", data,
                   family="binomial")
    d = plots.plot_merMod_data(m5, form + "period")
    assert diffs(d, r_plot("audit_cond", "form_period5")) == []


def test_profile_fallbacks():
    m = fit("audit_profile")
    _, T = fixture("audit_profile")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = profile(m, alphamax=0.1)
    assert diffs(plots.densityplot_profile_data(pr), r_plot("audit_profile", "dens_short")) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = copy.copy(profile(m))
    pr.forward = dict(pr.forward, **{".sig01": None})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d = plots.xyplot_profile_data(pr)
    assert [str(x.message) for x in w] == T["prof_null_conditions"]
    assert diffs(d, r_plot("audit_profile", "prof_null")) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = plots.xyplot_profile_data(pr, absVal=True)
    assert diffs(d, r_plot("audit_profile", "prof_null_abs")) == []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d = plots.splom_profile_data(pr)
    assert ["W: " + str(x.message) for x in w] == T["splom_null_conditions"]
    assert splom_diffs(d, "audit_profile", "splom_null") == []


def test_audit_controls():
    """NA entries in the id labels and the qqmath label positions must be able to fail."""
    m = fit("audit_naexclude")
    d = plots.qqmath_merMod_data(m, id=0.05)
    t = dict(d["panels"][0]["draw"])["text"]
    ok = ~np.isnan(t["x"])
    t.update(x=t["x"][ok], y=t["y"][ok], labels=[s for s, k in zip(t["labels"], ok) if k])
    assert diffs(d, _na_labels(r_plot("audit_naexclude", "qq_id")), strict=True) != []
    d = plots.qqmath_merMod_data(m, id=0.05)
    t = dict(d["panels"][0]["draw"])["text"]
    t["x"] = t["x"] * (1 + 1e-15)                  # ppoints of the non-NA values would move it
    # strict: E6's wheel tolerance (2e-9) would hide a 1e-15 move, and this control
    # exists to prove the move is detected.
    assert diffs(d, _na_labels(r_plot("audit_naexclude", "qq_id")), strict=True) != []


def test_varianceProf_plots():
    """xyplot / densityplot / splom of varianceProf(profile(m)) (sleepstudy REML): R's
    densityplot fails (NA upper bound), splom drops the failed parameter."""
    from lme4python.profiling import varianceProf
    from test_plots import prof
    m = model("sleepstudy")
    R, T = fixture("audit_hermite")
    assert nan_bits(m.theta) == nan_bits(R["theta"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vp = varianceProf(prof("sleepstudy"))
    assert diffs(plots.xyplot_profile_data(vp), r_plot("audit_hermite", "prof")) == []
    with pytest.warns(UserWarning, match="unreliable profiles for some variables skipped: "
                      r"\.sigsq03"), pytest.raises(ValueError) as e:
        plots.densityplot_profile_data(vp)
    assert str(e.value) == T["dens_error"][0]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d = plots.splom_profile_data(vp)
    assert ["W: " + str(x.message) for x in w] == T["splom_conditions"]
    assert splom_diffs(d, "audit_hermite", "splom") == []
