"""Track M (WP-CMP item 1): anova(m1, m2, ...) vs genuine R (tables bitwise,
printed text byte-exact minus R's "Data:" line, conditions in order), fixtures
tests/fixtures/compare/anova_*/ from tools/gen_fixture_compare.R.
Needs `make shared` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

import logging
import math
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import lmer
from lme4python.compare import AnovaTable, _formula_text, anova, format_pval, print_anova
from test_lmer_sleepstudy import bits
from test_random_terms import load

FX = Path(__file__).parent / "fixtures" / "compare"
# model name in the R script -> (formula as typed there, Track J data case, REML)
MODELS = {
    "fm0": ("Reaction ~ 1 + (1 | Subject)", "acc_intercept", False),
    "fm1": ("Reaction ~ Days + (1 | Subject)", "acc_intercept", False),
    "fm2": ("Reaction ~ Days + (Days | Subject)", "acc_intercept", False),
    "fmd": ("Reaction ~ 1 + (Days || Subject)", "acc_intercept", False),
    "p1": ("diameter ~ 1 + (1 | plate)", "acc_penicillin", False),
    "p2": ("diameter ~ 1 + (1 | plate) + (1 | sample)", "acc_penicillin", False),
    "r1": ("Reaction ~ Days + (1 | Subject)", "acc_intercept", True),
    "r2": ("Reaction ~ Days + (Days | Subject)", "acc_intercept", True),
}
# case -> (models in call order, anova keyword arguments, model_names passed or None)
CASES = {
    "anova_ml3": (["fm0", "fm2", "fm1"], {}, True),
    "anova_generic_names": (["fm1", "fm2"], {}, False),
    "anova_df0": (["fm1", "fmd"], {}, True),
    "anova_penicillin": (["p2", "p1"], {}, True),
    "anova_reml_norefit": (["r1", "r2"], {"refit": False}, True),
    "anova_mixed_norefit": (["r1", "fm2"], {"refit": False}, True),
    "anova_reml_refit": (["r1", "r2"], {}, True),
    "anova_mixed_refit": (["r2", "fm1", "fm0"], {}, True),
}


@lru_cache(maxsize=None)
def data(src: str):
    return load(src)


@lru_cache(maxsize=None)
def model(name: str):
    formula, src, reml = MODELS[name]
    return lmer(formula, data(src), REML=reml)


def facts(d: Path) -> dict[str, list[str]]:
    return {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}


def r_text(d: Path) -> str:
    lines = (d / "print.txt").read_text().splitlines(True)
    assert sum(l.startswith("Data: ") for l in lines) == 1       # DESIGN H6
    return "".join(l for l in lines if not l.startswith("Data: "))


def run(case: str, caplog=None):
    names, kw, given = CASES[case]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a = anova(*[model(n) for n in names], model_names=names if given else None, **kw)
    return a, [f"warning: {x.message}" for x in w]


@pytest.mark.parametrize("case", CASES)
def test_anova_equals_R(case, caplog) -> None:
    d = FX / case
    R, T = read_fixture(d), facts(d)
    rm = {v[0]: v[1:] for k, v in T.items() if k.startswith("model_")}
    for n in CASES[case][0]:                            # same models as R's
        assert rm[n] == [_formula_text(model(n)), str(model(n).REML).upper()]
    with caplog.at_level(logging.INFO, logger="lme4python"):
        a, conds = run(case)
    conds = [f"message: {r.getMessage()}" for r in caplog.records] + conds
    want = T["conditions"]
    if not CASES[case][2]:      # R could not deparse the names; Python never can: no warning (M2)
        want = [c for c in want if c != "warning: failed to find model names, assigning generic names"]
    assert conds == want
    assert isinstance(a, AnovaTable)
    assert list(a.columns) == T["colnames"] and a.row_names == T["row_names"]
    assert a.heading == T["heading"][1:]                # minus R's "Data: ss"
    for k, v in a.columns.items():
        r = R["col_" + "".join(c if c.isalnum() else "_" for c in k)]
        assert np.array_equal(np.isnan(v), np.isnan(r)), k          # R NA <-> nan
        assert bits(v[~np.isnan(v)]) == bits(r[~np.isnan(r)]), k
    assert str(a) == r_text(d)


def test_controls() -> None:
    """Controls: digits reach the text; the p-value bits come from pchisq."""
    a, _ = run("anova_ml3")
    d = FX / "anova_ml3"
    assert print_anova(a, digits=6) != r_text(d)
    a.columns["Pr(>Chisq)"] = np.nextafter(a.columns["Pr(>Chisq)"], 1)
    r = read_fixture(d)["col_Pr__Chisq_"]
    assert bits(a.columns["Pr(>Chisq)"][1:]) != bits(r[1:])


def test_format_pval_as_R() -> None:
    # R: format.pval(c(3.76e-27, 7.072e-10), digits = 4) -> "< 2.2e-16" "7.072e-10"
    assert format_pval([3.76e-27, 7.0721e-10], 4) == ["< 2.2e-16", "7.072e-10"]


def test_errors_as_R() -> None:
    with pytest.raises(ValueError, match="same size of dataset"):
        anova(model("fm1"), model("p1"))
    other = dict(data("acc_intercept"))
    m = lmer(MODELS["fm2"][0], other, REML=False)
    with pytest.raises(ValueError, match="same data object"):
        anova(model("fm1"), m)
    with pytest.warns(UserWarning, match="failed to find model names"):
        anova(model("fm1"), model("fm2"), model_names=["a", "a"])
    assert math.isnan(anova(model("fm1"), model("fm2")).columns["Df"][0])
