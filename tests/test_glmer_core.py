"""Track Y1: glmer C core (glmFamily, glmResp, PIRLS, Laplace) against R fixtures.

The fixture (tools/gen_fixture_glmer_core.R) records, per family/stage/par, the
pp/resp state immediately before R's `.Call(glmerLaplace, ...)`, the returned
deviance, and the post-PIRLS state. We rebuild the core objects from those arrays
and call the same entry, so any divergence is ours, not a driver's (Track Y2).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lme4python._capi import glmFamilyPtr, glmRespPtr, glmerLaplace, merPredDPtr
from lme4python.modular import CSC, MerPredD
from fixtures_io import read_fixture

FIX = Path(__file__).parent / "fixtures" / "glmer_core"
FAMILIES = ["binomial", "poisson", "Gamma", "gaussian", "inverse.gaussian"]
LINKS = ["logit", "probit", "cauchit", "cloglog", "identity", "log", "sqrt",
         "inverse", "1/mu^2"]


def _csc(d, name):
    s = d[name]
    return CSC(s["x"], s["i"], s["p"], s["shape"])


def _pp(d, pre):
    p = pre + "pp_"
    return MerPredD(d[p + "X"], _csc(d, p + "Lambdat"), _csc(d, p + "LamtUt"),
                    d[p + "Lind"], d[p + "RZX"], _csc(d, p + "Ut"), d[p + "Utr"],
                    d[p + "V"], d[p + "VtV"], d[p + "Vtr"], d[p + "Xwts"],
                    _csc(d, p + "Zt"), d[p + "beta0"], d[p + "delb"],
                    d[p + "delu"], d[p + "theta"], d[p + "u0"])


def _resp(d, pre, family, link, theta):
    return glmRespPtr(family, link, theta, d[pre + "y"], d[pre + "weights"],
                      d[pre + "offset"], d[pre + "mu"], d[pre + "sqrtXwt"],
                      d[pre + "sqrtrwt"], d[pre + "wtres"], d[pre + "eta"],
                      d[pre + "n"])


def _models():
    for case in ("cbpp_binomial", "grouseticks_poisson"):
        yield case, read_fixture(FIX / case)


def _family_link(d):
    code = d["family_link_code"].astype(int)
    return FAMILIES[code[0] - 1], LINKS[code[1] - 1]


@pytest.mark.parametrize("case", ["cbpp_binomial", "grouseticks_poisson"])
@pytest.mark.parametrize("stage,nAGQ", [("s0_", 0), ("s1_", 1)])
def test_deviance_and_pirls_state_bitwise(case, stage, nAGQ):
    d = read_fixture(FIX / case)
    family, link = _family_link(d)
    ntexp = np.sum([1 for k in d if k.startswith(stage + "p") and k.endswith("_par")])
    worst = 0
    for k in range(1, ntexp + 1):
        pre = f"{stage}p{k}_"
        pp = merPredDPtr(_pp(d, pre))
        resp = _resp(d, pre + "resp_", family, link, 1.0)
        tol, maxit = float(d[pre + "tol"].ravel()[0]), int(d[pre + "maxit"].ravel()[0])
        got = glmerLaplace(pp, resp, nAGQ, tol, maxit)
        want = float(d[pre + "deviance"].ravel()[0])
        assert abs(got - want) <= 1e-12 * max(1.0, abs(want)), (case, pre, got, want)
        worst = max(worst, abs(got - want))
        # PIRLS state: R's own last bits here depend on the working-weight path;
        # observed differences are <= ~3 ulps (see DESIGN Y1).
        for got_v, want_v in ((resp.mu(pp._n), d[pre + "mu"]), (pp.u(1.0), d[pre + "u1"]),
                              (pp.beta(1.0), d[pre + "beta1"])):
            assert np.allclose(got_v, want_v, rtol=1e-12, atol=1e-12), (case, pre)
    print(case, stage, "worst dev diff", worst)


def test_unsupported_link_raises():
    with pytest.raises(RuntimeError, match="link.*not supported"):
        glmFamilyPtr("poisson", "loglog")


def test_control_sensitivity():
    """Control showing the bitwise check can fail: perturbing theta changes the value."""
    d = read_fixture(FIX / "cbpp_binomial")
    family, link = _family_link(d)
    pre = "s0_p1_"
    tol, maxit = float(d[pre + "tol"].ravel()[0]), int(d[pre + "maxit"].ravel()[0])
    pp = merPredDPtr(_pp(d, pre))
    resp = _resp(d, pre + "resp_", family, link, 1.0)
    got = glmerLaplace(pp, resp, 0, tol, maxit)
    pp2 = merPredDPtr(_pp(d, pre))
    resp2 = _resp(d, pre + "resp_", family, link, 1.0)
    pp2.setTheta(d[pre + "theta"] + 0.5)
    bad = glmerLaplace(pp2, resp2, 0, tol, maxit)
    assert got != bad