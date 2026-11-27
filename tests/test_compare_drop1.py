"""Track M (WP-CMP item 3): drop1(m) and anova(m) (single model) vs genuine R:
tables bitwise (R NA <-> nan), printed text byte-exact, conditions
(tests/fixtures/compare/drop1_*/, anova1_*/). drop1 of a REML fit refits every
model with ML through extractAIC -> refitML, as R."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

import lme4python.inference as inf
from fixtures_io import read_fixture
from lme4python import lmer
from lme4python.compare import AnovaTable, anova, drop1, drop_scope
from test_compare_refit import facts
from test_lmer_sleepstudy import bits
from test_random_terms import load

FX = Path(__file__).parent / "fixtures" / "compare"
CASES = sorted(p.name for p in FX.iterdir() if p.name.startswith(("drop1_", "anova1_")))
CALLS = {"drop1(m)": lambda m: drop1(m),
         "drop1(m, test = \"Chisq\")": lambda m: drop1(m, test="Chisq"),
         "drop1(m, scope = \"temp\", test = \"Chisq\")": lambda m: drop1(m, scope=["temp"], test="Chisq"),
         "anova(m)": lambda m: anova(m)}


def fit(T):
    return lmer(T["formula"][0], load(T["src"][0]), REML=T["REML"][0] == "TRUE")


@pytest.mark.parametrize("name", CASES)
def test_equals_R(name) -> None:
    d = FX / name
    T, R = facts(d), read_fixture(d)
    m = fit(T)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a = CALLS[T["call"][0]](m)
    assert [f"warning: {x.message}" for x in w] == T["conditions"]
    assert isinstance(a, AnovaTable)
    assert list(a.columns) == T["colnames"] and a.row_names == T["row_names"]
    assert [h.replace("\n", "\\n") for h in a.heading] == T["heading"]
    for k, v in a.columns.items():
        r = R["col_" + "".join(c if c.isalnum() else "_" for c in k)]
        assert np.array_equal(np.isnan(v), np.isnan(r)), k
        assert bits(v[~np.isnan(v)]) == bits(r[~np.isnan(r)]), k
    assert str(a) == (d / "print.txt").read_text()


def test_extractAIC_of_REML_fit_is_refitML() -> None:
    """R extractAIC(REML fit) = AIC of refitML(fit): drop1_reml_cake's <none> row."""
    d = FX / "drop1_reml_cake"
    T, R = facts(d), read_fixture(d)
    m = fit(T)
    assert bits(inf.extractAIC(m)[1]) == bits(R["col_AIC"][0])


def test_scope_and_controls() -> None:
    T = facts(FX / "drop1_reml_cake")
    m = fit(T)
    assert drop_scope(m) == ["recipe:temp"]               # marginality: recipe, temp kept
    with pytest.raises(ValueError, match="scope is not a subset"):
        drop1(m, scope=["nonsense"])
    a = drop1(m, test="Chisq")
    from lme4python.compare import print_anova
    assert print_anova(a, digits=6) != (FX / "drop1_reml_cake" / "print.txt").read_text()
    a.columns["AIC"][1] = np.nextafter(a.columns["AIC"][1], 0)
    assert bits(a.columns["AIC"]) != bits(read_fixture(FX / "drop1_reml_cake")["col_AIC"])
