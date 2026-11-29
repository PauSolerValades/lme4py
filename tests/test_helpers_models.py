"""Track Z2: getData, fortify_merMod, as.data.frame(VarCorr), rstandard/rstudent
(glmer), mkVarCorr, getL, getReCovs, anyStructured on lmer and glmer fits, and
glFormula, bitwise vs genuine R (tests/fixtures/helpers/{models,glFormula})."""
from __future__ import annotations

import re
import warnings
from functools import lru_cache

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import VarCorr, glmer, lmer
from lme4python import helpers as H
from lme4python.diagnostics import rstudent
from test_helpers_vcconv import FX, bits, facts, load_dataset, same_na

FITS = {
    "ss": ("sleepstudy", lambda d: lmer("Reaction ~ Days + (Days | Subject)", d)),
    "ss_ml_diag": ("sleepstudy",
                   lambda d: lmer("Reaction ~ Days + diag(Days | Subject)", d, REML=False)),
    "pen": ("Penicillin", lambda d: lmer("diameter ~ 1 + (1 | plate) + (1 | sample)", d)),
    "pas": ("Pastes", lambda d: lmer("strength ~ 1 + (1 | batch/cask)", d)),
    "cbpp": ("cbpp", lambda d: glmer("cbind(incidence, size - incidence) ~ period + (1 | herd)",
                                     d, family="binomial")),
    "gt": ("grouseticks", lambda d: glmer("TICKS ~ YEAR + (1 | BROOD)", d, family="poisson")),
}


@lru_cache(maxsize=None)
def case(name: str):
    ds, fit = FITS[name]
    data = load_dataset(ds)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = fit(data)
    return m, data, read_fixture(FX / "models" / name), facts(f"models/{name}")


def caught(f, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f(*a, **k)
    return out, [str(x.message) for x in w]


@pytest.mark.parametrize("name", FITS)
def test_fit_equals_R(name) -> None:
    m, _, R, _ = case(name)
    assert bits(m.theta) == bits(R["theta"])
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.sigma) == bits(R["sigma"])


@pytest.mark.parametrize("name", FITS)
def test_getData_and_fortify(name) -> None:
    m, data, R, T = case(name)
    assert T["getData_identical"] == ["TRUE"]
    assert H.getData(m) is data
    fo = H.fortify_merMod(m)
    assert list(fo) == T["fortify_names"]
    for k in (".fitted", ".resid", ".scresid"):
        assert bits(fo[k]) == bits(R[f"fortify{k}"]), k
    assert fo["Subject" if "Subject" in fo else list(data)[0]] is data[
        "Subject" if "Subject" in fo else list(data)[0]]


@pytest.mark.parametrize("name", FITS)
@pytest.mark.parametrize("order", ["cov.last", "lower.tri"])
def test_as_data_frame_VarCorr(name, order) -> None:
    m, _, R, T = case(name)
    d = VarCorr(m).as_data_frame(order=order)
    for k in ("grp", "var1", "var2"):
        assert [("<NA>" if v is None else v) for v in d[k]] == T[f"vcdf_{order}_{k}"], k
    assert bits(d["vcov"]) == bits(R[f"vcdf_{order}_vcov"])
    assert bits(d["sdcor"]) == bits(R[f"vcdf_{order}_sdcor"])


@pytest.mark.parametrize("name", FITS)
def test_rstandard_rstudent(name) -> None:
    m, _, R, T = case(name)
    for ty in ("pearson", "deviance", "default"):
        if f"rstandard_{ty}_error" in T:
            with pytest.raises(TypeError, match="no applicable method for 'rstandard'"):
                H.rstandard(m) if ty == "default" else H.rstandard(m, type=ty)
            continue
        r, w = caught(H.rstandard, m) if ty == "default" else caught(H.rstandard, m, type=ty)
        assert same_na(r, R[f"rstandard_{ty}"]), ty
        if ty != "default":
            assert w == T[f"rstandard_{ty}_warnings"], (ty, w)
    if "rstudent" in R:
        r, w = caught(rstudent, m)
        assert same_na(r, R["rstudent"])
        assert w == T["rstudent_warnings"]


@pytest.mark.parametrize("name", FITS)
def test_getReCovs_anyStructured(name) -> None:
    m, _, R, T = case(name)
    rc = H.getReCovs(m)
    assert ["Covariance." + c.kind for c in rc] == T["reCovs_class"]
    assert [str(c.nc) for c in rc] == T["reCovs_nc"]
    assert bits(np.concatenate([c.par for c in rc])) == bits(R["reCovs_par"])
    assert [("NA" if c.kind == "us" else str(c.hom).upper()) for c in rc] == T["reCovs_hom"]
    assert H.anyStructured(m) == (T["anyStructured"] == ["TRUE"])


@pytest.mark.parametrize("name", FITS)
def test_mkVarCorr(name) -> None:
    m, _, R, T = case(name)
    with pytest.raises(ValueError, match=re.escape(T["mkVarCorr_nc_error"][0])):
        H.mkVarCorr(1., m.cnms, nc=[len(c) + 1 for _, c in m.cnms], theta=m.theta)
    if T["anyStructured"] == ["TRUE"]:
        return
    vc = H.mkVarCorr(m.sigma, m.cnms, theta=m.theta)
    assert list(vc.groups) == T["mkVarCorr_names"]
    assert bits(vc.sc) == bits(R["mkVarCorr_sc"])
    for k, S in enumerate(vc.groups.values(), start=1):
        assert bits(S.cov.ravel(order="F")) == bits(R[f"mkVarCorr_{k}_cov"])
        assert bits(list(S.stddev.values())) == bits(R[f"mkVarCorr_{k}_stddev"])
        assert bits(S.correlation.ravel(order="F")) == bits(R[f"mkVarCorr_{k}_correlation"])
    vc2 = H.mkVarCorr(2.5, m.cnms, theta=m.theta, relReCovs=False)
    first = next(iter(vc2.groups.values()))
    assert bits(first.cov.ravel(order="F")) == bits(R["mkVarCorr_unrel_1_cov"])


@pytest.mark.parametrize("name", FITS)
def test_getL(name) -> None:
    m, _, R, T = case(name)
    L, w = caught(H.getL, m)
    assert w == [s.replace("\\n", "\n") for s in T["getL_warnings"]]
    assert bits(L.x) == bits(R["getL_x"])
    assert np.array_equal(L.perm, R["getL_perm"])


GLF = {
    "cbpp": ("cbpp", ("cbind(incidence, size - incidence) ~ period + (1 | herd)",),
             {"family": "binomial"}),
    "gt": ("grouseticks", ("TICKS ~ YEAR + (1 | BROOD) + (1 | LOCATION)",), {"family": "poisson"}),
    "gt_gauss": ("grouseticks", ("TICKS ~ YEAR + (1 | BROOD)",), {}),
}


@pytest.mark.parametrize("name", GLF)
def test_glFormula_equals_R(name) -> None:
    ds, args, kw = GLF[name]
    lf = H.glFormula(args[0], load_dataset(ds), **kw)
    R, T = read_fixture(FX / "glFormula" / name), facts(f"glFormula/{name}")
    if "family" in T:
        assert isinstance(lf, H.GlFormula)
        assert [lf.family.family, lf.family.link] == T["family"]
    else:                                   # gaussian: R returns lFormula(), REML = TRUE
        assert not isinstance(lf, H.GlFormula) and lf.REML is True and T["REML"] == ["TRUE"]
    assert bits(lf.X.ravel(order="F")) == bits(R["X"].ravel(order="F"))
    assert lf.X_colnames == T["X_colnames"]
    assert bits(np.asarray(lf.y, float).ravel(order="F")) == bits(R["y"].ravel(order="F"))
    Zt = lf.reTrms.Zt
    assert bits(Zt.x) == bits(R["Zt"]["x"]) and np.array_equal(Zt.i, R["Zt"]["i"])
    assert np.array_equal(Zt.p, R["Zt"]["p"]) and tuple(Zt.shape) == R["Zt"]["shape"]
    assert bits(lf.reTrms.theta) == bits(R["theta"])
    assert bits(lf.reTrms.lower) == bits(R["lower"])
    assert np.array_equal(lf.reTrms.Lind, R["Lind"])
    assert [g for g, _ in lf.reTrms.cnms] == T["cnms_names"]
    assert list(lf.reTrms.flist) == T["flist_names"]


def test_glFormula_quasi_error() -> None:
    T = facts("glFormula/errors")
    with pytest.raises(ValueError, match=re.escape(T["quasi_error"][0])):
        H.glFormula("TICKS ~ YEAR + (1 | BROOD)", load_dataset("grouseticks"), family="quasipoisson")


def test_controls() -> None:
    """Controls: dropping the hat factor (rstandard), the scaling (.scresid) or the
    sigma^2 factor (mkVarCorr relReCovs) changes the bits compared above."""
    from lme4python.accessors import residuals
    m, _, R, _ = case("cbpp")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert not same_na(residuals(m, type="pearson") / m.sigma, R["rstandard_pearson"])
    m, _, R, _ = case("ss")
    assert bits(residuals(m, type="pearson")) != bits(R["fortify.scresid"])
    vc = H.mkVarCorr(m.sigma, m.cnms, theta=m.theta, relReCovs=False)
    assert bits(next(iter(vc.groups.values())).cov.ravel(order="F")) != bits(R["mkVarCorr_1_cov"])
