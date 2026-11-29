"""Track Z2: lmList and its methods (coef, fixef, ranef, sigma, print, summary,
confint) vs genuine R lme4 2.0-6 (tests/fixtures/helpers/lmList,
tools/gen_fixture_helpers.R)."""
from __future__ import annotations

import re
import warnings
from functools import lru_cache

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import lmlist as LL
from test_helpers_vcconv import FX, bits, facts, load_dataset, same_na

CASES = {
    "ss": ("sleepstudy", "Reaction ~ Days | Subject", {}),
    "ss_w": ("ss_w", "Reaction ~ Days | Subject", {"weights": "w"}),
    "ss_off": ("sleepstudy", "Reaction ~ Days + offset(2 * Days) | Subject", {}),
    "pen": ("Penicillin", "diameter ~ 1 | plate", {}),
    "pas": ("Pastes", "strength ~ cask | batch", {}),
    "gt_rank": ("grouseticks", "TICKS ~ cHEIGHT | LOCATION", {}),
    "gt_fail": ("grouseticks", "TICKS ~ YEAR | LOCATION", {}),
    "cbpp_glm": ("cbpp", "cbind(incidence, size - incidence) ~ period | herd",
                 {"family": "binomial"}),
    "gt_glm": ("grouseticks", "TICKS ~ cHEIGHT | YEAR", {"family": "poisson"}),
}
LM = [k for k, v in CASES.items() if "family" not in v[2]]


@lru_cache(maxsize=None)
def case(name: str):
    ds, f, kw = CASES[name]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x = LL.lmList(f, load_dataset(ds), **kw)
    return x, [str(m.message) for m in w], read_fixture(FX / "lmList" / name), \
        facts(f"lmList/{name}")


def r_text(name: str, kind: str) -> str:
    """R's printed text; the call's ``data = <name>`` argument removed (DESIGN H6)
    and nlme's ``   Data: <name>`` line dropped."""
    s = (FX / "lmList" / name / f"{kind}.txt").read_text()
    s = re.sub(r",\s+data = [A-Za-z_.]+", "", s)
    return "".join(l for l in s.splitlines(True) if not l.startswith("   Data: "))


def arr(R, T, name):
    a = R[name]
    return a, [T.get(f"{name}_dimnames{k}") for k in range(1, a.ndim + 1)]


@pytest.mark.parametrize("name", LM)
def test_structure_and_warnings(name) -> None:
    x, w, R, T = case(name)
    assert w == [s.replace("\\n", "\n") for s in T["warnings"]]
    assert (x.warningMsg or "") == (T["warningMsg"] or [""])[0]
    assert list(x.fits) == T["names"]
    assert [("TRUE" if f is None else "FALSE") for f in x.fits.values()] == T["null"]
    assert [str(k) for k in x.origOrder] == T["origOrder"]
    assert x.groups.levels == T["groups_levels"] and x.groups.ordered
    assert np.array_equal(x.groups.codes, R["groups_codes"])
    assert x.pool == (T["pool"] == ["TRUE"])
    assert x.groupsForm == T["groupsForm"][0]


@pytest.mark.parametrize("name", LM)
def test_coef_fixef_ranef_sigma(name) -> None:
    x, _, R, T = case(name)
    cf = LL.coef(x)
    M, (rn, cn) = arr(R, T, "coef")
    assert cf.row_names == rn and list(cf.columns) == cn
    assert same_na(np.column_stack(list(cf.columns.values())), M)
    fe = x.fixef
    assert list(fe) == T["fixef_names"] and bits(list(fe.values())) == bits(R["fixef"])
    re_ = LL.ranef(x)
    assert re_.row_names == T["ranef_row_names"] and list(re_.columns) == T["ranef_names"]
    assert same_na(np.column_stack(list(re_.columns.values())), R["ranef"])
    assert bits(x.sigma) == bits(R["sigma"])


@pytest.mark.parametrize("name", LM)
def test_print_text(name) -> None:
    x, _, _, _ = case(name)
    assert str(x) == r_text(name, "print")


@pytest.mark.parametrize("name", LM)
def test_summary(name) -> None:
    x, _, R, T = case(name)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = LL.summary(x)
    assert [str(m.message) for m in w] == T["summary_warnings"]
    assert s.names == T["summary_names"]
    M, dn = arr(R, T, "summary_coefficients")
    assert list(s.coef_dimnames) == dn
    assert bits(s.coefficients) == bits(M), np.argwhere(s.coefficients.view(np.int64) != M.view(np.int64))[:5]
    M, dn = arr(R, T, "summary_cov_unscaled")
    assert bits(s.cov_unscaled) == bits(M)
    assert bits(s.sigma) == bits(R["summary_sigma"])
    assert bits(s.r_squared) == bits(R["summary_r_squared"])
    adj = np.array([np.nan if v is None else v for v in s.adj_r_squared if v is not None])
    assert bits(adj) == bits(R["summary_adj_r_squared"])
    assert bits(s.df) == bits(R["summary_df"])
    if "summary_fstatistic" in R:
        assert bits(s.fstatistic) == bits(R["summary_fstatistic"])
    else:
        assert s.fstatistic is None
    assert bits(s.RSE) == bits(R["summary_RSE"])
    assert bits(s.df_residual) == bits(R["summary_df_residual"])
    assert str(s) == r_text(name, "summary")


@pytest.mark.parametrize("name", LM)
def test_confint(name) -> None:
    x, _, R, T = case(name)
    for key, kw in (("confint", {}), ("confint_pool", {"pool": True}),
                    ("confint_90", {"level": 0.9})):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            if f"{key}_error" in T:
                with pytest.raises(ValueError, match=T[f"{key}_error"][0]):
                    LL.confint(x, **kw)
                continue
            ci = LL.confint(x, **kw)
        assert [str(m.message) for m in w] == T[f"{key}_warnings"], key
        M, dn = arr(R, T, key)
        assert list(ci.dimnames) == dn, key
        assert bits(ci.values) == bits(M), (key, np.argwhere(ci.values.view(np.int64) != M.view(np.int64))[:5])
        if key == "confint":
            assert str(ci) == r_text(name, "confint")
