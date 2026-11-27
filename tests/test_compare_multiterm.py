"""Track M (WP-INF leftover): summary / print / coef / theta, par and lower names
and the per-term getME entries for models with several random-effects terms or a
structured covariance, vs genuine R (tests/fixtures/compare/multi_<case>/,
tools/gen_fixture_compare.R). Data: Track J's CSVs and column classes.
Needs `make shared` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import lme4python.inference as inf
from fixtures_io import read_fixture
from lme4python import lmer
from lme4python.rformat import cat_fill
from test_lmer_sleepstudy import bits
from test_random_terms import load

FX = Path(__file__).parent / "fixtures" / "compare"
CASES = sorted(p.name for p in FX.iterdir() if p.name.startswith("multi_"))


def facts(d: Path) -> dict[str, list[str]]:
    return {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}


def r_text(d: Path, kind: str) -> str:
    """R's capture.output text minus the "   Data: <name>" line (DESIGN H6)."""
    lines = (d / f"{kind}.txt").read_text().splitlines(True)
    assert sum(l.startswith("   Data: ") for l in lines) == 1
    return "".join(l for l in lines if not l.startswith("   Data: "))


@lru_cache(maxsize=None)
def case(name: str):
    d = FX / name
    T = facts(d)
    formula = " ".join(s.strip() for s in T["formula"])     # deparse() may split lines
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = lmer(formula, load(T["src"][0]), REML=T["REML"][0] == "TRUE")
    return m, read_fixture(d), T, d


def test_cases_exist() -> None:
    assert len(CASES) == 14


@pytest.mark.parametrize("name", CASES)
def test_fit_is_R_fit(name) -> None:
    m, R, _, _ = case(name)
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"]) and bits(m.sigma) == bits(R["sigma"])


@pytest.mark.parametrize("name", CASES)
def test_summary_and_print_text_equal_R(name) -> None:
    m, _, _, d = case(name)
    assert str(inf.summary(m)) == r_text(d, "summary")
    assert inf.print_merMod(m) == r_text(d, "print")


@pytest.mark.parametrize("name", CASES)
def test_coef_equals_R(name) -> None:
    m, R, T, _ = case(name)
    cf = inf.coef(m)
    assert list(cf) == T["coef_names"]
    for i, f in enumerate(cf.values(), 1):
        assert f.row_names == T[f"coef_{i}_rownames"] and list(f.columns) == T[f"coef_{i}_colnames"]
        assert bits(np.column_stack(list(f.columns.values()))) == bits(R[f"coef_{i}"])


@pytest.mark.parametrize("name", CASES)
def test_getME_names_equal_R(name) -> None:
    m, R, T, _ = case(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # q_i recycling warning, as R
        for nm in ("theta", "par", "lower", "p_i", "l_i", "q_i", "m_i", "Tp"):
            v = inf.getME(m, nm)
            v = dict(v) if not isinstance(v, list) else v     # Tp with repeated names: pairs
            pairs = list(v.items()) if isinstance(v, dict) else v
            assert [k for k, _ in pairs] == T[f"getME_{nm}_names"], nm
            assert bits([x for _, x in pairs]) == bits(R[f"getME_{nm}"]), nm


def test_q_i_recycling_warns_as_R() -> None:
    m, *_ = case("multi_mixed_structs_ml")                    # 3 terms, 3 factors: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inf.getME(m, "q_i")
    m, *_ = case("multi_repeated_names_reml")                 # 3 terms, 2 factors (R warns)
    with pytest.warns(UserWarning, match="longer object length"):
        inf.getME(m, "q_i")


def test_controls() -> None:
    """Controls: the checks see the structured-covariance correlation, the
    first-sd-only rule, the theta/par name split and the formula line break."""
    m, _, _, d = case("multi_cs_hom_ml")
    from lme4python import VarCorr
    vc = VarCorr(m)
    for g in vc.groups.values():
        g.type = "us"
    assert str(inf.formatVC(vc)) != str(inf.formatVC(VarCorr(m)))
    m, _, T, d = case("multi_mixed_structs_ml")
    assert list(inf.getME(m, "theta")) != list(inf.getME(m, "par"))
    assert inf.summary(m).__str__() == r_text(d, "summary")
    one_line = cat_fill("Formula:", " ".join(s.strip() for s in T["formula"]))
    assert one_line not in r_text(d, "summary")


def test_cat_fill_wraps_as_R() -> None:
    # R 4.5.3: capture.output(cat("Formula:", c(strrep("a", n), "b"), fill = TRUE))
    #   n = 70: "Formula: aaa...a " / "b";  n = 71: "Formula: " / "aaa...a b"
    assert cat_fill("Formula:", "a" * 70, "b") == "Formula: " + "a" * 70 + " \nb\n"
    assert cat_fill("Formula:", "a" * 71, "b") == "Formula: \n" + "a" * 71 + " b\n"


def test_doublebar_call_formula_as_R() -> None:
    m, *_ = case("multi_doublebar_reml")
    assert inf.formula(m) == "Reaction ~ Days + ((1 | Subject) + (0 + Days | Subject))"
    assert inf.getME(m, "Tp") == [("beg__", 0), ("Subject", 1), ("Subject", 2)]
