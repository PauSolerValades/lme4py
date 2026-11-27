"""Python -> ctypes -> C core, from the raw CSV (needs `make shared`).

Replays R's mkLmerDevfun C-side sequence exactly (lme4 2.0-6 R/AllClass.R
initializePtr, R/modular.R:704 one devfun(theta0)) and requires EVERY
construction buffer to equal R's init_* fixture bit for bit, then the deviance
at theta_t0 / theta_hat and fixef to equal R's (0 ulps).
"""
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from test_fixture_contract import load_fixture
from test_glue_sleepstudy import load_sleepstudy
from lme4python import CSC, lFormula, mkLmerConstruction
from lme4python._capi import lmer_Deviance, lmerRespPtr, merPredDPtr

FX = read_fixture(Path(__file__).parent / "fixtures" / "sleepstudy_ml")
FORMULA = "Reaction ~ Days + (Days|Subject)"


def build():
    pp, resp = mkLmerConstruction(lFormula(FORMULA, load_sleepstudy(), REML=False))
    ppp, rpp = merPredDPtr(pp), lmerRespPtr(resp)
    ppp.initializePtr()
    rpp.initializePtr()
    return pp, resp, ppp, rpp


def same(a, b) -> bool:
    """Bitwise equality (catches -0.0 vs 0.0 too), dtype and shape included."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_construction_state_bitwise_equal_to_R() -> None:
    pp, resp, ppp, rpp = build()
    lmer_Deviance(ppp, rpp, pp.theta.copy())   # mkLmerDevfun: devfun(mkPar(pp$theta))
    diffs = []
    for obj, pre in ((pp, "init_pp_"), (resp, "init_resp_")):
        for field, v in vars(obj).items():
            want = FX[pre + field]
            if isinstance(v, CSC):
                ok = all(same(getattr(v, k), want[k]) for k in "xip") and v.shape == want["shape"]
            else:
                ok = same(v, want)
            if not ok:
                diffs.append(pre + field)
    assert diffs == [], f"differ from R: {diffs}"


@pytest.mark.parametrize("tag", ["t0", "hat"])
def test_deviance_ldL2_bitwise(tag) -> None:
    pp, resp, ppp, rpp = build()
    if tag == "hat":                            # R's order: t0 first, then hat
        lmer_Deviance(ppp, rpp, FX["theta_t0"])
    assert same(lmer_Deviance(ppp, rpp, FX["theta_" + tag]), FX["deviance_" + tag][0])
    assert same(ppp.ldL2(), FX["ldL2_" + tag][0])


def test_fixef_bitwise_after_theta_hat() -> None:
    pp, resp, ppp, rpp = build()
    lmer_Deviance(ppp, rpp, FX["theta_hat"])
    fixef = load_fixture()["quantities"]["fixef"]
    assert same(ppp.beta(1.0), np.array([fixef["(Intercept)"], fixef["Days"]]))


def test_errors_are_raised_with_R_message() -> None:
    pp, resp, ppp, rpp = build()
    with pytest.raises(ValueError, match="theta size mismatch"):
        lmer_Deviance(ppp, rpp, [1.0, 0.0])


def test_no_silent_copy_of_mapped_buffers() -> None:
    pp, resp = mkLmerConstruction(lFormula(FORMULA, load_sleepstudy(), REML=False))
    pp.X = np.ascontiguousarray(pp.X)           # row-major: core would read it scrambled
    with pytest.raises(TypeError, match="column-major"):
        merPredDPtr(pp)
