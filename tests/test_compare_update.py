"""Track M (WP-CMP item 2): update.formula and update(m, ...) vs genuine R
(tests/fixtures/compare/update_formula.txt and update_*/)."""
from __future__ import annotations

import warnings
from pathlib import Path

import pytest

import lme4python.inference as inf
from fixtures_io import read_fixture
from lme4python import lmer
from lme4python.compare import update, update_formula
from test_compare_refit import check_mod, facts, r_text
from test_random_terms import load

FX = Path(__file__).parent / "fixtures" / "compare"
UPD = sorted(p.name for p in FX.iterdir() if p.name.startswith("update_") and p.is_dir())
# R's update call -> (formula, keyword arguments) in Python
CALLS = {"update(m, . ~ . - Days)": (". ~ . - Days", {}),
         "update(m, REML = FALSE)": (None, {"REML": False}),
         "update(m, . ~ . + (0 + Days | Subject))": (". ~ . + (0 + Days | Subject)", {}),
         "update(m, . ~ . + Days)": (". ~ . + Days", {}),
         "update(m, log(.) ~ .)": ("log(.) ~ .", {})}


def test_update_formula_as_R() -> None:
    lines = (FX / "update_formula.txt").read_text().splitlines()
    assert len(lines) == 11
    for line in lines:
        old, new, want = line.split("\t")
        assert update_formula(old, new) == want, (old, new)


@pytest.mark.parametrize("name", UPD)
def test_update_equals_R(name) -> None:
    d = FX / name
    T, R = facts(d), read_fixture(d)
    m = lmer(T["formula"][0], load(T["src"][0]), REML=T["REML"][0] == "TRUE")
    f, kw = CALLS[T["update_call"][0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = update(m, f, **kw)
    assert inf.formula(u) == T["new_formula"][0]
    check_mod(u, R, T)
    assert str(inf.summary(u)) == r_text(d, "summary")
    assert inf.print_merMod(u) == r_text(d, "print")


def test_update_keeps_data_and_controls() -> None:
    from lme4python import lmerControl
    from lme4python.compare import anova
    data = load("acc_intercept")
    m = lmer("Reaction ~ Days + (Days | Subject)", data, REML=False,
             control=lmerControl(optCtrl={"maxeval": 40}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = update(m, ". ~ . - Days")
    assert u.call["data"] is data and u.optinfo.feval == m.optinfo.feval == 40   # control kept
    anova(m, u)                                   # same data object: no error
    with pytest.raises(TypeError):
        update(m, nonsense=1)                     # R: unused argument


def test_update_control() -> None:
    """Control: the checks tell the updated fit from the original one (REML kept)."""
    d = FX / "update_reml"
    T, R = facts(d), read_fixture(d)
    m = lmer(T["formula"][0], load(T["src"][0]), REML=True)
    with pytest.raises(AssertionError):
        check_mod(m, R, T)
