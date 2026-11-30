"""lmer() with R's default REML=True vs a genuine R REML lmer()
(tests/fixtures/sleepstudy_reml, written by tools/gen_fixture_reml.R).
Needs `zig build` and PyPI nlopt==2.11.0. Notes: docs/tracks/TRACK_D_NOTES.md.
"""
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from fixtures_io import dims_as_R
from test_glue_sleepstudy import load_sleepstudy
from test_lmer_sleepstudy import FORMULA, _load, bits, describe, first_trace_diff
from lme4python import REMLcrit, devCrit, lFormula, lmer, mkLmerConstruction

D = Path(__file__).parent / "fixtures" / "sleepstudy_reml"
R, RTXT = _load(D)
RS, RSTXT = _load(D / "singular")
CASES = {"sleepstudy": (FORMULA, None, R, RTXT, 43),
         "singular": ("y ~ Days + (Days|Subject)", RS["y"], RS, RSTXT, 52)}
CMP_NAMES = ["ldL2", "ldRX2", "wrss", "ussq", "pwrss", "drsum", "REML", "dev", "sigmaML", "sigmaREML"]
DIMS_NAMES = ["N", "n", "p", "nmp", "q", "nth", "useSc", "reTrms", "spFe", "REML", "GLMM", "NLMM", "npar",
              "dispProfile", "maxPhiIter", "qEff"]   # lme4 2.1-0


def fit_traced(formula=FORMULA, y=None, **kw):
    """lmer(formula, data, **kw) (default REML), recording every devfun call."""
    data = dict(load_sleepstudy())
    if y is not None:
        data["y"] = y
    driver.TRACE = []
    try:
        return lmer(formula, data, **kw), driver.TRACE
    finally:
        driver.TRACE = None


def deviance_quiet(m):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        return m.deviance, [str(x.message) for x in w]


def assert_cmp_bitwise(cmp: dict, want: np.ndarray) -> None:
    """devcomp$cmp: same names/order; R NA <-> nan at the same places, else same bits."""
    assert list(cmp) == CMP_NAMES
    got = np.array(list(cmp.values()))
    assert np.array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    assert bits(got[ok]) == bits(want[ok])


@pytest.mark.parametrize("case", CASES)
def test_reml_devfun_trace_bitwise_equal_to_R(case) -> None:
    formula, y, R, _, _ = CASES[case]
    m, trace = fit_traced(formula, y)
    k = first_trace_diff(trace, R)
    print(f"{case}: calls ours {len(trace)}, R {len(R['trace_deviance'])}")
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("case", CASES)
def test_reml_optinfo_as_R(case) -> None:
    formula, y, R, RTXT, feval = CASES[case]
    m, _ = fit_traced(formula, y)
    oi = m.optinfo
    assert oi.feval == int(R["optinfo_feval"][0]) == feval
    assert oi.conv.opt == int(R["optinfo_conv_opt"][0])
    assert oi.message == RTXT["optinfo_message"]
    assert len(oi.warnings) == int(RTXT["optinfo_warnings_count"])
    assert " | ".join(f"messages={x}" for x in oi.conv.lme4.messages) == RTXT["optinfo_conv_lme4"]
    assert bits(oi.val) == bits(R["optinfo_val"])
    if "optinfo_derivs_gradient" in R:
        assert bits(oi.derivs.gradient) == bits(R["optinfo_derivs_gradient"])
        assert bits(oi.derivs.Hessian) == bits(R["optinfo_derivs_Hessian"])
    else:
        assert oi.derivs is None


@pytest.mark.parametrize("case", CASES)
def test_reml_fit_bitwise_vs_R(case) -> None:
    formula, y, R, RTXT, _ = CASES[case]
    m, _ = fit_traced(formula, y)
    assert m.REML is True and RTXT["isREML"] == "TRUE"
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"])
    assert bits(m.sigma) == bits(R["sigma"])                       # sigmaREML
    assert bits(REMLcrit(m)) == bits(R["REMLcrit"])
    assert bits(m.logLik) == bits(R["logLik"])                     # -REMLcrit/2
    assert bits(m.devcomp.cmp["ldRX2"]) == bits(R["ldRX2"])
    assert_cmp_bitwise(m.devcomp.cmp, R["devcomp_cmp"])
    assert list(m.devcomp.dims) == DIMS_NAMES
    assert dims_as_R(m.devcomp.dims) == R["devcomp_dims"].tolist()


@pytest.mark.parametrize("case", CASES)
def test_reml_accessors_as_R(case) -> None:
    """deviance(m) warns and gives the REML criterion; deviance/logLik(REML=FALSE)."""
    formula, y, R, RTXT, _ = CASES[case]
    m, _ = fit_traced(formula, y)
    dev, warns = deviance_quiet(m)
    assert bits(dev) == bits(R["deviance"])
    assert warns == [RTXT["deviance_warning"]]
    assert bits(devCrit(m, REML=False)) == bits(R["deviance_REML_FALSE"])
    assert bits(-devCrit(m, REML=False) / 2) == bits(R["logLik_REML_FALSE"])
    assert bits(devCrit(m, REML=True)) == bits(R["REMLcrit"])


@pytest.mark.parametrize("case", CASES)
def test_ml_fit_REML_criteria_as_R(case) -> None:
    """The same model by ML: REMLcrit / logLik(REML=TRUE) (devCrit's ML->REML
    branch), deviance (no warning), devcomp$cmp."""
    formula, y, R, _, _ = CASES[case]
    m, _ = fit_traced(formula, y, REML=False)
    assert m.REML is False
    assert bits(REMLcrit(m)) == bits(R["ML_REMLcrit"])
    assert bits(-devCrit(m, REML=True) / 2) == bits(R["ML_logLik_REML_TRUE"])
    dev, warns = deviance_quiet(m)
    assert bits(dev) == bits(R["ML_deviance"]) and warns == []
    assert_cmp_bitwise(m.devcomp.cmp, R["ML_devcomp_cmp"])


def test_construction_REML_is_p() -> None:
    """mkLmerDevfun: REMLpass <- if (REML) p else 0L; R's resp$REML is `2 integer`."""
    _, resp = mkLmerConstruction(lFormula(FORMULA, load_sleepstudy()))
    assert resp.REML.dtype == np.int32 and resp.REML.tolist() == [2]
    assert RTXT["resp_REML"] == "2 integer"
    _, resp = mkLmerConstruction(lFormula(FORMULA, load_sleepstudy(), REML=False))
    assert resp.REML.tolist() == [0]


@pytest.mark.parametrize("reml", [0, 1])
def test_control_wrong_REML_to_core_breaks_trace(reml, monkeypatch) -> None:
    """Control: the core given REML=0 (ML criterion) or 1 (wrong p) instead of
    p=2 differs from R at the very first devfun call. With REML=0 the whole
    trace is R's ML trace (sleepstudy_ml_opt): the flag alone selects the path."""
    orig = driver.mkLmerConstruction

    def patched(lf):
        pp, resp = orig(lf)
        resp.REML[0] = reml                  # what lmerRespPtr.initializePtr passes to setREML
        return pp, resp

    monkeypatch.setattr(driver, "mkLmerConstruction", patched)
    m, trace = fit_traced()
    assert first_trace_diff(trace, R) == 0, describe(trace, 0, R)
    if reml == 0:
        assert first_trace_diff(trace) is None          # == R's ML trace, bitwise
