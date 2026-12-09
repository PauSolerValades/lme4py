"""Track P1 re-audit: predict(newdata) of GLMM fits with non-default links, Gamma and
gaussian families, and the link-inverse clamps of R's stats families, vs genuine R 2.1-0
(tests/fixtures/p1/predict/<case>/, generator tools/gen_fixture_p1.R). Bitwise."""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from test_helpers_vcconv import load_dataset

from lme4python.glmer import glmer
from lme4python.prediction import predict
from lme4python.rformula import RFactor

FX = Path(__file__).parent / "fixtures" / "p1" / "predict"
BIN = "y ~ x + (1 | g)"
CBPP = "cbind(incidence, size - incidence) ~ period + (1 | herd)"
SS = "Reaction ~ Days + (Days | Subject)"
CASES = {"bin_logit": (BIN, "binomial"), "bin_probit": (BIN, ("binomial", "probit")),
         "bin_cauchit": (BIN, ("binomial", "cauchit")), "pois_log": (BIN, "poisson"),
         "cbpp_log": (CBPP, ("binomial", "log")), "ss_gamma": (SS, "Gamma"),
         "ss_gamma_log": (SS, ("Gamma", "log")), "ss_gauss_log": (SS, ("gaussian", "log")),
         "ss_gauss_inv": (SS, ("gaussian", "inverse"))}


def facts(d: Path) -> dict:
    return {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}


def frame(R, T, pre: str) -> dict:
    out = {}
    for nm in T[pre + "_columns"]:
        lev = T.get(f"{pre}_levels_{nm}")
        out[nm] = RFactor(lev, R[f"{pre}_{nm}"].astype(np.int64)) if lev else R[f"{pre}_{nm}"]
    return out


def bits(a) -> bytes:
    return np.asarray(a, dtype="<f8").tobytes()


@lru_cache(maxsize=None)
def case(name: str):
    d = FX / name
    R, T = read_fixture(d), facts(d)
    form, fam = CASES[name]
    data = frame(R, T, "data") if "data_columns" in T else load_dataset(T["data"][0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = glmer(form, data, family=fam)
    assert bits(list(m.fixef.values())) == bits(R["fixef"]) and bits(m.theta) == bits(R["theta"])
    return m, R, T, frame(R, T, "nd")


@pytest.mark.parametrize("name", list(CASES))
def test_predict_newdata_links(name):
    m, R, T, nd = case(name)
    from lme4python.accessors import fitted
    assert bits(fitted(m)) == bits(R["fitted"])
    for ty in ("link", "response"):
        assert bits(predict(m, newdata=nd, type=ty, allow_new_levels=True)) == bits(R[f"nd_{ty}"]), ty
        assert bits(predict(m, newdata=nd, type=ty, re_form=float("nan"))) == bits(R[f"nd_nore_{ty}"]), ty
    with pytest.raises(ValueError) as e:
        predict(m, newdata=nd)
    assert str(e.value) == T["nd_newlev_error"][0]


def test_linkinv_controls():
    """The clamps decide R's bits: without them (Track Y3's version) the responses differ."""
    m, R, _, nd = case("bin_logit")
    eta = predict(m, newdata=nd, type="link", allow_new_levels=True)
    assert bits(np.exp(eta) / (1.0 + np.exp(eta))) != bits(R["nd_response"])
    m, R, _, nd = case("pois_log")
    eta = predict(m, newdata=nd, type="link", allow_new_levels=True)
    assert bits(np.exp(eta)) != bits(R["nd_response"])
    m, R, _, nd = case("bin_probit")
    from lme4python.pchisq import pnorm
    eta = predict(m, newdata=nd, type="link", allow_new_levels=True)
    assert bits([pnorm(e, True, False) for e in eta]) != bits(R["nd_response"])


def test_glmer_restart_edge_error():
    """R 2.1-0: glmerControl(restart_edge = TRUE) with nAGQ = 0 stops in optimizeGlmer."""
    from lme4python.driver import glmerControl
    d = FX.parent / "errors"
    T = facts(d)
    with pytest.raises(NotImplementedError) as e:
        glmer(CBPP, load_dataset("cbpp"), family="binomial", nAGQ=0,
              control=glmerControl(restart_edge=True))
    assert str(e.value) == T["restart_edge_error"][0]


@pytest.mark.parametrize("nm,form,fam", [
    ("cloglog", CBPP, ("binomial", "cloglog")),
    ("sqrt", "TICKS ~ YEAR + (1 | BROOD)", ("poisson", "sqrt")),
    ("invgauss", SS, "inverse.gaussian")])
def test_closure_links_fit_as_R(nm, form, fam):
    """R fits these (fixef/theta in the fixture); lme4 evaluates their link through R
    closures. Refused until Track Q1 (ESCALATION_P1 item 1, E10 = A); now the C core calls
    the ported closures (DESIGN D42) and the fit is R's, bit for bit (full traces:
    tests/test_q1_links.py)."""
    R = read_fixture(FX.parent / "errors")
    data = load_dataset({"cloglog": "cbpp", "sqrt": "grouseticks", "invgauss": "sleepstudy"}[nm])
    m = glmer(form, data, family=fam)
    assert np.asarray(list(m.fixef.values())).tobytes() == R[f"{nm}_fixef"].tobytes()
    assert np.asarray(m.theta).tobytes() == R[f"{nm}_theta"].tobytes()
