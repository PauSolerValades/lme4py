"""Track Z1: GLMM inference vs genuine R lme4 2.0-6 (tests/fixtures/glmm_inference/,
tools/gen_fixture_glmm_inference.R): refit(m, newresp), bootMer, confint(method =
"boot" / "profile"), profile() for glmer / glmer.nb fits. Needs `zig build` and
PyPI nlopt==2.11.0. Values bitwise; R's warnings/messages/errors in order.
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
from test_glmer import FIX as GLMER_FIX
from test_glmer import load_data
from test_glue_sleepstudy import load_sleepstudy
from test_lmer_sleepstudy import bits

from lme4python import getME, refit, simulate
from lme4python.glmer import glmer
from lme4python.glmernb import glmer_nb

FX = Path(__file__).parent / "fixtures" / "glmm_inference"
NB_FX = Path(__file__).parent / "fixtures" / "glmer_nb"
CBPP = "cbind(incidence, size - incidence) ~ period + (1 | herd)"


def facts(d: Path) -> dict[str, list[str]]:
    """key -> values; R's \\n escapes restored."""
    out = {}
    for line in (d / "facts.txt").read_text().splitlines():
        k, *v = line.split("\t")
        out[k] = [s.replace("\\n", "\n") for s in v]
    return out


def nan_bits(a) -> bytes:
    """Bits with every NaN (R NA or NaN) normalised (pitfall 113)."""
    a = np.array(a, dtype="<f8")
    a[np.isnan(a)] = np.nan
    return a.tobytes()


def _fit(name: str):
    cbpp = lambda: load_data(GLMER_FIX / "cbpp_binomial_nAGQ1")      # noqa: E731
    if name == "cbpp_nAGQ1":
        return glmer(CBPP, cbpp(), family="binomial")
    if name == "cbpp_nAGQ0":
        return glmer(CBPP, cbpp(), family="binomial", nAGQ=0)
    if name == "cbpp_weights":
        d = cbpp()
        return glmer("incidence / size ~ period + (1 | herd)", d, family="binomial",
                     weights=d["size"])
    if name == "grouseticks":
        return glmer("TICKS ~ YEAR + (1 | BROOD)",
                     load_data(GLMER_FIX / "grouseticks_poisson_wt"), family="poisson")
    if name == "epil_nb":
        return glmer_nb("y ~ trt + V4 + (1 | subject)", load_data(NB_FX / "epil"))
    if name == "sleep_gamma":
        return glmer("Reaction ~ Days + (Days | Subject)", load_sleepstudy(), family="Gamma")
    raise KeyError(name)


@lru_cache(maxsize=None)
def case(name: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # convergence warnings, as R's fit
        m = _fit(name)
    d = FX / name
    return m, read_fixture(d), facts(d)


def check_fit(pre: str, m, R, T) -> None:
    assert list(m.fixef) == T[pre + "fixef_names"]
    for k, v in (("fixef", list(m.fixef.values())), ("theta", m.theta),
                 ("beta", getME(m, "beta")), ("optval", m.optinfo.val),
                 ("logLik", [m.logLik]), ("deviance", [m.deviance]), ("u", getME(m, "u"))):
        assert bits(v) == bits(R[pre + k]), f"{pre}{k}: {v} vs {R[pre + k]}"
    assert [str(m.optinfo.feval)] == T[pre + "feval"]
    lc = m.optinfo.conv.lme4
    assert list(lc.messages if lc is not None else []) == T[pre + "lme4_messages"]


FITS = ["cbpp_nAGQ1", "cbpp_nAGQ0", "cbpp_weights", "grouseticks", "epil_nb"]


@pytest.mark.parametrize("name", FITS)
def test_fit_matches_r(name):
    m, R, T = case(name)
    check_fit("fit_", m, R, T)


# ---- refit(m, newresp) ----------------------------------------------------------------

@pytest.mark.parametrize("name", FITS)
def test_refit_newresp(name):
    m, R, T = case(name)
    s = simulate(m, seed=7)
    from lme4python.prediction import sim_list
    y = sim_list(s)[0][1]
    assert nan_bits(y.ravel(order="F")) == nan_bits(R["refit_sim"].ravel(order="F"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = refit(m, s)
    assert [f"W: {x.message}" for x in w] == T["refit_conditions"]
    check_fit("refit_", r, R, T)
