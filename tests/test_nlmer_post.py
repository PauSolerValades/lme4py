"""Track N2: the nlmer post-fit surface vs genuine R lme4 2.1-0 (fixtures
tests/fixtures/nlmer_post/, tools/gen_fixture_nlmer_post.R). The fits are N1's
(test_nlmer.run, proven bitwise there); every post-fit value is compared bitwise,
names included, printed text byte-exact minus R's `Data:`/`Control:` lines (DESIGN
H6), R's warnings and error messages verbatim."""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from test_glmer_post import same_na
from test_nlmer import bits, run

import lme4python.inference as inf
from lme4python import (VarCorr, coef, confint, fitted, getME, predict, ranef, residuals)

FX = Path(__file__).parent / "fixtures" / "nlmer_post"
CASES = ["orange_Asym", "orange_Asym_xmid", "orange_nAGQ0", "orange_na_subset",
         "orange_deriv", "theoph_nm2", "theoph_nm3", "puromycin_SSmicmen"]


def tab(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    return [(l.split("\t")[0], l.split("\t", 1)[1].replace("\\n", "\n"))
            for l in path.read_text().splitlines() if l]


def rfacts(d: Path) -> dict:
    return {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}


@lru_cache(maxsize=None)
def case(name: str):
    """(fit, R arrays, R facts, R warnings [(key, msg)])."""
    m = run(name)[2]
    d = FX / name
    return m, read_fixture(d), rfacts(d), tab(d / "warnings.txt")


def r_warns(name: str, key: str) -> list[str]:
    return [w for k, w in case(name)[3] if k == key]


def caught(f):
    """(value, [warning messages]) of f()."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        v = f()
    return v, [str(x.message) for x in w]


def r_text(name: str, kind: str) -> str:
    lines = (FX / name / f"{kind}.txt").read_text().splitlines(True)
    return "".join(l for l in lines if not l.startswith(("   Data: ", "Control: ")))


# ---- fit precondition ------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_fit_is_R_fit(name):
    m, R, T, _ = case(name)
    assert list(m.fixef) == T["fixef_names"]
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"]) and bits(m.sigma) == bits(R["sigma"])


# ---- summary object + printed text -----------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_summary_object(name):
    m, R, T, _ = case(name)
    s, w = caught(lambda: inf.summary(m))
    assert w == r_warns(name, "summary")
    assert bits(s.coefficients) == bits(R["coefficients"])
    assert s.coefficients_rownames == T["coefficients_rownames"]
    assert s.coefficients_colnames == T["coefficients_colnames"]
    assert bits(s.sigma) == bits(R["summary_sigma"])
    assert bits(float(s.logLik)) == bits(R["summary_logLik"])
    assert list(s.AICtab) == T["AICtab_names"] and bits(list(s.AICtab.values())) == bits(R["AICtab"])
    assert bits(s.residuals) == bits(R["summary_residuals"])
    assert bits(s.vcov) == bits(R["summary_vcov"])
    assert bits(s.vcov_correlation) == bits(R["summary_vcov_correlation"])
    assert s.methTitle == T["summary_methTitle"][0] and s.objClass == T["summary_objClass"][0]
    assert [str(s.useScale).upper(), str(s.isLmer).upper()] == T["summary_useScale"] + T["summary_isLmer"]
    assert s.family is None and s.link is None and not T["summary_family"] and not T["summary_link"]
    assert s.fitMsgs == T["summary_fitMsgs"]
    assert [str(v) for v in s.ngrps.values()] == T["summary_ngrps"]
    assert set(T["summary_names"]) <= set(inf.SummaryMerMod.__dataclass_fields__)


@pytest.mark.parametrize("name", CASES)
def test_summary_text(name):
    m, _, _, _ = case(name)
    s, w = caught(lambda: str(inf.summary(m)))
    assert s == r_text(name, "summary")


@pytest.mark.parametrize("name", CASES)
def test_print_text(name):
    m, _, _, _ = case(name)
    s, w = caught(lambda: inf.print_merMod(m))
    assert s == r_text(name, "print") and w == r_warns(name, "print") == []


# ---- vcov: the Hessian, R's fallback warning, use.hessian = FALSE -----------------

@pytest.mark.parametrize("name", CASES)
def test_vcov(name):
    m, R, T, _ = case(name)
    v, w = caught(lambda: inf.vcov(m))
    assert bits(v) == bits(R["vcov"]) and w == r_warns(name, "vcov")
    assert T["vcov_dimnames"] == list(m.fixef)
    v, w = caught(lambda: inf.vcov(m, use_hessian=False))
    assert bits(v) == bits(R["vcov_RX"]) and w == r_warns(name, "vcov_RX")


def test_vcov_cases_cover_both_paths():
    """The fixture set has a Hessian that R uses and one it falls back from; nAGQ = 0
    (theta-only Hessian) uses RX without a warning."""
    used = [n for n in CASES if case(n)[2]["hessian_available"] == ["TRUE"] and not r_warns(n, "vcov")]
    fell = [n for n in CASES if r_warns(n, "vcov")]
    assert "puromycin_SSmicmen" in used and "orange_Asym" in fell
    assert "orange_nAGQ0" in used and case("orange_nAGQ0")[0].optinfo.derivs.Hessian.shape == (1, 1)


# ---- counts / logLik / AIC / BIC / predicates -------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_inference_scalars(name):
    m, R, T, _ = case(name)
    assert inf.nobs(m) == int(T["nobs"][0])
    assert list(inf.ngrps(m)) == T["ngrps_names"]
    assert [str(v) for v in inf.ngrps(m).values()] == T["ngrps"]
    assert inf.df_residual(m) == int(T["df_residual"][0])
    ll = inf.logLik(m)
    assert bits(float(ll)) == bits(R["logLik"]) and ll.df == int(T["logLik_df"][0])
    assert ll.nobs == int(T["logLik_nobs"][0]) and repr(ll) == T["logLik_print"][0]
    assert bits(inf.AIC(m)) == bits(R["AIC"]) and bits(inf.BIC(m)) == bits(R["BIC"])
    assert bits(m.deviance) == bits(R["deviance"])
    assert bits(inf.extractAIC(m)) == bits(R["extractAIC"])
    assert inf.methTitle(m.devcomp.dims) == T["methTitle"][0]
    got = {"isGLMM": inf.isGLMM(m), "isLMM": inf.isLMM(m), "isNLMM": inf.isNLMM(m),
           "isREML": inf.isREML(m), "isSingular": inf.isSingular(m)}
    assert {k: str(v).upper() for k, v in got.items()} == {k: T[k][0] for k in got}


# ---- accessors -------------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_varcorr(name):
    m, R, T, _ = case(name)
    vc = VarCorr(m)
    assert bits(vc.sc) == bits(float(T["VarCorr_sc"][0]))
    assert vc.useSc == (T["VarCorr_useSc"][0] == "TRUE")
    assert list(vc.groups) == T["VarCorr_names"]
    for k, v in enumerate(vc.groups.values()):
        assert bits(v.cov) == bits(R[f"varcor_{k + 1}"])
    df = vc.as_data_frame()
    assert bits(df["vcov"]) == bits(R["VarCorr_df_vcov"])
    assert bits(df["sdcor"]) == bits(R["VarCorr_df_sdcor"])


@pytest.mark.parametrize("name", CASES)
def test_residuals_fitted_predict(name):
    m, R, T, _ = case(name)
    for ty in ("deviance", "pearson", "response", "working"):
        assert bits(residuals(m, ty)) == bits(R[f"resid_{ty}"]), ty
    assert bits(residuals(m, scaled=True)) == bits(R["resid_scaled"])
    assert bits(fitted(m)) == bits(R["fitted"])
    assert bits(predict(m)) == bits(R["predict"])
    assert bits(predict(m, type="response")) == bits(R["predict_resp"])
    assert bits(predict(m, re_form=float("nan"))) == bits(R["predict_nore"])


@pytest.mark.parametrize("name", CASES)
def test_ranef_coef(name):
    m, R, T, _ = case(name)
    r = ranef(m, condVar=True)
    assert list(r) == T["ranef_names"]
    for g, f in r.items():
        M = np.column_stack([f.columns[c] for c in f.columns])
        assert bits(M) == bits(R[f"ranef_{g}"])
        assert f.row_names == T[f"ranef_{g}_rownames"]
        assert list(f.columns) == T[f"ranef_{g}_colnames"]
        pv = f.postVar
        if isinstance(pv, dict):                     # several terms on g: R's list
            for k, p in enumerate(pv.values()):
                assert bits(p) == bits(R[f"postVar_{g}_{k + 1}"])
        else:
            assert bits(np.asarray(pv)) == bits(R[f"postVar_{g}"])
    for g, f in coef(m).items():
        assert bits(np.column_stack([f.columns[c] for c in f.columns])) == bits(R[f"coef_{g}"])


@pytest.mark.parametrize("name", CASES)
def test_confint_wald(name):
    m, R, T, _ = case(name)
    ci, w = caught(lambda: confint(m, method="Wald"))
    assert same_na(ci.values, R["confint"]) and w == r_warns(name, "confint")
    assert ci.rownames == T["confint_rownames"] and ci.colnames == T["confint_colnames"]
