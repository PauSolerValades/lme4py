"""Track H (WP-INF): inference & summary vs genuine R calls, bitwise
(fixtures tests/fixtures/inference/<case>/, tools/gen_fixture_inference.R).
Needs `make shared` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from test_glue_sleepstudy import load_sleepstudy
from test_lmer_sleepstudy import CASES as FIT_CASES, bits
from test_shapes import load as load_shape
import lme4python.inference as inf
from lme4python import lmer

FX = Path(__file__).parent / "fixtures" / "inference"
SLEEP = "Reaction ~ Days + (Days | Subject)"
CASES = {   # case -> (formula, data loader, REML); R calls in facts.txt "call"
    "sleepstudy_ml": (SLEEP, load_sleepstudy, False),
    "sleepstudy_reml": (SLEEP, load_sleepstudy, True),
    "singular_ml": ("y ~ Days + (Days | Subject)",
                    lambda: {**load_sleepstudy(), "y": FIT_CASES["singular"][1]}, False),
    "dyestuff_reml": ("Yield ~ 1 + (1 | Batch)", lambda: load_shape("dyestuff"), True),
    "cake_reml": ("angle ~ recipe + temp + (1 | replicate)", lambda: load_shape("cake"), True),
    "intercept_ml": ("Reaction ~ Days + (1 | Subject)", load_sleepstudy, False),
}


@lru_cache(maxsize=None)
def case(name: str):
    """(fit, R arrays, R text facts: key -> list of values)."""
    formula, data, REML = CASES[name]
    m = lmer(formula, data(), REML=REML)
    d = FX / name
    T = {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}
    return m, read_fixture(d), T


def test_fits_are_R_fits() -> None:
    """Precondition of every other test: the same fit as R's, bitwise."""
    for name in CASES:
        m, R, _ = case(name)
        assert bits(list(m.fixef.values())) == bits(R["fixef"]), name
        assert bits(m.theta) == bits(R["theta"]) and bits(m.sigma) == bits(R["sigma"]), name


# ---- 1. vcov ------------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_vcov_bitwise(name) -> None:
    m, R, T = case(name)
    assert bits(m.pp.unsc()) == bits(R["unsc"])
    assert bits(inf.vcov(m)) == bits(R["vcov"])
    x, corr = inf._vcov_dpo(m, m.sigma, True)
    assert bits(x) == bits(R["vcov_x"]) and bits(corr) == bits(R["vcov_cor_x"])
    assert list(m.fixef) == T["vcov_dimnames"]


def test_vcov_control() -> None:
    """Control: sigma^2 as sigma**2 vs sigma*sigma is not what is checked; a
    1-ulp change of sigma must change the bits."""
    m, R, _ = case("sleepstudy_ml")
    assert bits(inf.vcov(m, sigm=np.nextafter(m.sigma, 1e300))) != bits(R["vcov"])


def test_vcov_options() -> None:
    m, _, _ = case("sleepstudy_ml")
    with pytest.raises(ValueError, match="Hessian is unavailable"):
        inf.vcov(m, use_hessian=True)       # R: stop(), lmer's Hessian has theta only
    with pytest.raises(NotImplementedError):
        inf.vcov(m, full=True)


# ---- 4. coef, nobs, ngrps, df.residual, logLik, AIC, BIC, extractAIC, llikAIC --

@pytest.mark.parametrize("name", CASES)
def test_coef_counts_loglik_aic(name) -> None:
    m, R, T = case(name)
    cf = inf.coef(m)
    assert list(cf) == T["coef_names"]
    for g, f in cf.items():
        assert f.row_names == T[f"coef_{g}_rownames"] and list(f.columns) == T[f"coef_{g}_colnames"]
        assert bits(np.column_stack(list(f.columns.values()))) == bits(R[f"coef_{g}"])
    assert inf.nobs(m) == int(T["nobs"][0])
    assert list(inf.ngrps(m)) == T["ngrps_names"]
    assert [str(v) for v in inf.ngrps(m).values()] == T["ngrps"]
    assert inf.df_residual(m) == int(T["df_residual"][0])
    ll = inf.logLik(m)
    assert bits(float(ll)) == bits(R["logLik"]) and isinstance(ll, float)
    assert (ll.df, ll.nobs, ll.nall) == tuple(int(T[k][0]) for k in ("logLik_df", "logLik_nobs", "logLik_nall"))
    assert bits(inf.AIC(m)) == bits(R["AIC"]) and bits(inf.BIC(m)) == bits(R["BIC"])
    if m.REML:
        with pytest.raises(NotImplementedError, match="refitML"):
            inf.extractAIC(m)
    else:
        assert bits(inf.extractAIC(m)) == bits(R["extractAIC"])
    la = inf.llikAIC(m)
    assert list(la["AICtab"]) == T["llikAIC_AICtab_names"]
    assert bits(list(la["AICtab"].values())) == bits(R["llikAIC_AICtab"])
    assert bits(float(la["logLik"])) == bits(R["logLik"])


def test_coef_control_and_multiterm() -> None:
    m, R, _ = case("sleepstudy_ml")
    f = inf.coef(m)["Subject"]
    assert bits(np.column_stack(list(f.columns.values()))[::-1]) != bits(R["coef_Subject"])
    pen = lmer("diameter ~ 1 + (1|plate) + (1|sample)", load_shape("penicillin"), REML=False)
    with pytest.raises(NotImplementedError, match="WP-RE"):
        inf.coef(pen)
    assert inf.ngrps(pen) == {"plate": 24, "sample": 6}   # R: ngrps(fm) (Penicillin)


# ---- 5. predicates -------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_predicates(name) -> None:
    m, _, T = case(name)
    got = {"isSingular": inf.isSingular(m), "isREML": inf.isREML(m), "isLMM": inf.isLMM(m),
           "isGLMM": inf.isGLMM(m), "isNLMM": inf.isNLMM(m),
           "isSingular_tol0.5": inf.isSingular(m, tol=0.5)}
    assert {k: str(v).upper() for k, v in got.items()} == {k: T[k][0] for k in got}
