"""Track M (WP-CMP item 2): refitML (and later refit/update) vs genuine R,
traced (every devfun call bitwise, as tests/test_lmer_sleepstudy.py), the fit,
devcomp, optinfo and printed text (tests/fixtures/compare/refitml_*/)."""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
import lme4python.inference as inf
from fixtures_io import dims_as_R_text, read_fixture
from lme4python import lmer
from lme4python.compare import refitML
from test_lmer_sleepstudy import bits, describe, first_trace_diff
from test_random_terms import load

FX = Path(__file__).parent / "fixtures" / "compare"
REFIT = sorted(p.name for p in FX.iterdir() if p.name.startswith("refitml_"))


def facts(d: Path) -> dict[str, list[str]]:
    return {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}


def r_text(d: Path, kind: str) -> str:
    lines = (d / f"{kind}.txt").read_text().splitlines(True)
    assert sum(l.startswith("   Data: ") for l in lines) == 1        # DESIGN H6
    return "".join(l for l in lines if not l.startswith("   Data: "))


def nan_bits(a) -> bytes:
    """bits with every NaN (R NA or NaN) mapped to one pattern."""
    a = np.array(a, dtype="<f8")
    a[np.isnan(a)] = np.nan
    return a.tobytes()


@lru_cache(maxsize=None)
def case(name: str):
    d = FX / name
    T = facts(d)
    m = lmer(T["formula"][0], load(T["src"][0]))
    driver.TRACE = []
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = refitML(m)
        trace = driver.TRACE
    finally:
        driver.TRACE = None
    return m, r, trace, [str(x.message) for x in w], read_fixture(d), T, d


def check_mod(m, R, T, prefix="") -> None:
    assert bits(list(m.fixef.values())) == bits(R[prefix + "fixef"])
    assert bits(m.theta) == bits(R[prefix + "theta"]) and bits(m.sigma) == bits(R[prefix + "sigma"])
    assert bits(float(inf.logLik(m))) == bits(R[prefix + "logLik"])
    assert list(m.devcomp.cmp) == T[prefix + "cmp_names"]
    assert nan_bits(list(m.devcomp.cmp.values())) == nan_bits(R[prefix + "cmp"])
    assert list(m.devcomp.dims) == T[prefix + "dims_names"]
    assert dims_as_R_text(m.devcomp.dims) == T[prefix + "dims"]
    oi = m.optinfo
    assert [oi.optimizer, str(oi.feval), str(oi.conv.opt), oi.message,
            str(oi.conv.lme4 is None).upper()] == T[prefix + "optinfo"]
    assert [f"{k}={v:g}" for k, v in oi.control.items()] == T[prefix + "optinfo_control"]   # R as.character
    assert oi.warnings == T[prefix + "optinfo_warnings"]
    assert bits(oi.val) == bits(R[prefix + "optinfo_val"])
    if prefix + "gradient" in R:
        assert bits(oi.derivs.gradient) == bits(R[prefix + "gradient"])
        assert bits(oi.derivs.Hessian) == bits(R[prefix + "Hessian"])
    else:
        assert oi.derivs is None
    assert str(inf.isREML(m)).upper() == T[prefix + "isREML"][0]


@pytest.mark.parametrize("name", REFIT)
def test_reml_fit_is_R_fit(name) -> None:
    m, _, _, _, R, T, _ = case(name)
    check_mod(m, R, T, "reml_")


@pytest.mark.parametrize("name", REFIT)
def test_refitML_trace_bitwise_equal_to_R(name) -> None:
    _, _, trace, _, R, _, _ = case(name)
    k = first_trace_diff(trace, R)
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("name", REFIT)
def test_refitML_equals_R(name) -> None:
    _, r, _, w, R, T, d = case(name)
    check_mod(r, R, T)
    assert w == T["warnings"]
    assert str(inf.summary(r)) == r_text(d, "summary")
    assert inf.print_merMod(r) == r_text(d, "print")


def test_refitML_of_ML_fit_is_identity() -> None:
    m = lmer("Reaction ~ Days + (Days | Subject)", load("acc_intercept"), REML=False)
    assert refitML(m) is m


def test_refitML_trace_control() -> None:
    """Control: starting bobyqa from theta one ulp off changes the trace."""
    m, _, _, _, R, _, _ = case("refitml_sleepstudy")
    m2 = lmer("Reaction ~ Days + (Days | Subject)", load("acc_intercept"))
    m2.pp.pp.theta[0] = np.nextafter(m2.pp.pp.theta[0], 1)
    driver.TRACE = []
    try:
        refitML(m2)
        assert first_trace_diff(driver.TRACE, R) is not None
    finally:
        driver.TRACE = None


# ---- refit(m, newresp) ------------------------------------------------------------------

REFIT2 = sorted(p.name for p in FX.iterdir() if p.name.startswith("refit_"))


@lru_cache(maxsize=None)
def case2(name: str):
    import logging
    from lme4python.compare import refit
    d = FX / name
    T, R = facts(d), read_fixture(d)
    m = lmer(T["formula"][0], load(T["src"][0]), REML=T["REML"][0] == "TRUE")
    if T["refitml"][0] == "TRUE":
        m = refitML(m)
    msgs = []
    h = logging.Handler()
    h.emit = lambda rec: msgs.append(rec.getMessage())
    logging.getLogger("lme4python").addHandler(h)
    driver.TRACE = []
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = refit(m, R["newresp"])
        trace = driver.TRACE
    finally:
        driver.TRACE = None
        logging.getLogger("lme4python").removeHandler(h)
    return m, r, trace, [str(x.message) for x in w], msgs, R, T, d


@pytest.mark.parametrize("name", REFIT2)
def test_refit_equals_R(name) -> None:
    m, r, trace, w, msgs, R, T, d = case2(name)
    check_mod(m, R, T, "orig_")
    k = first_trace_diff(trace, R)
    assert k is None, describe(trace, k, R)
    check_mod(r, R, T)
    assert w == T["warnings"] and msgs == T["messages"]
    assert r.optinfo.conv.lme4.messages == T["lme4conv"]
    assert str(inf.summary(r)) == r_text(d, "summary")
    assert inf.print_merMod(r) == r_text(d, "print")


def test_refit_control() -> None:
    """Control: a newresp changed by 1e-9 changes the trace (1 ulp of y[0] rounds away)."""
    from lme4python.compare import refit
    m, _, _, _, _, R, _, _ = case2("refit_ml")
    y = R["newresp"].copy()
    y[0] = y[0] + 1e-9
    driver.TRACE = []
    try:
        refit(m, y)
        assert first_trace_diff(driver.TRACE, R) is not None
    finally:
        driver.TRACE = None
    # R's message (checked in R 4.5.3 / lme4 2.1-0, Track M1; 2.0-6 failed later, in the
    # frame column assignment: "replacement has 179 rows, data has 180")
    with pytest.raises(ValueError, match=r"^'newresp' has 179 rows: expected 180 \(the number "
                       r"of observations used in the fit\)$"):
        refit(m, y[:-1])
