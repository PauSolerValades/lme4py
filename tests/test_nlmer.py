"""Track N1: nlmer() vs genuine R lme4 2.1-0 (tests/fixtures/nlmer, written by
tools/gen_fixture_nlmer.R; DESIGN D39). Bitwise: the selfStart models' value and
gradient on a grid, every devfun call of each fit, the fit, R's errors."""
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import nlmodels

FIX = Path(__file__).parent / "fixtures" / "nlmer"


def bits(v) -> bytes:
    return np.ascontiguousarray(v, dtype="<f8").tobytes()


def facts(d: Path) -> dict:
    return {ln.split("\t")[0]: ln.split("\t")[1:] for ln in (d / "facts.txt").read_text().splitlines()}


# ---- selfStart models: value and gradient on R's grid ---------------------------------

MODELS = sorted(nlmodels.SELF_START)


@pytest.fixture(scope="module")
def grid():
    return read_fixture(FIX / "models"), facts(FIX / "models")


def test_ten_models():
    assert len(MODELS) == 10


@pytest.mark.parametrize("name", MODELS)
def test_model_grid_bitwise(grid, name):
    R, F = grid
    ss = nlmodels.SELF_START[name]
    assert list(ss.formals) == F[f"{name}_formals"]
    assert list(ss.pnames) == F[f"{name}_pnames"] == F[name]
    value, gradient = ss.fn(*[R[f"{name}_{a}"] for a in ss.formals])
    assert bits(value) == bits(R[f"{name}_value"])
    assert bits(gradient.ravel(order="F")) == bits(R[f"{name}_gradient"].ravel(order="F"))


def test_model_grid_control(grid):
    """Control: numpy's exp (not libm, pitfall 115) changes R's SSlogis bits somewhere."""
    R, _ = grid
    a = [R[f"SSlogis_{k}"] for k in ("input", "Asym", "xmid", "scal")]
    orig = nlmodels.r_exp
    try:
        nlmodels.r_exp = np.exp
        value, gradient = nlmodels.SSlogis(*a)
    finally:
        nlmodels.r_exp = orig
    assert bits(value) != bits(R["SSlogis_value"]) or \
        bits(gradient.ravel(order="F")) != bits(R["SSlogis_gradient"].ravel(order="F"))


# ---- nlmer fits: every devfun call, the fit ---------------------------------------------

import math                                                      # noqa: E402

import lme4python.driver as driver                               # noqa: E402
from lme4python import isNLMM                                    # noqa: E402
from lme4python.nlmer import nlmer, nlmerControl                 # noqa: E402
from lme4python.rformula import RFactor                          # noqa: E402

O_START = {"Asym": 200.0, "xmid": 725.0, "scal": 350.0}
TH_START = {"lKe": -2.5, "lKa": 0.5, "lCl": -3.0}
TOL8 = {"control": ("tolPwrss", 1e-8)}


def _r_logist(params, data):
    """R's deriv(~ Asym/(1 + exp(-(input - xmid)/scal)), c("Asym", "xmid", "scal"),
    function(input, Asym, xmid, scal) {}), written out in Python (libm exp per element)."""
    Asym, xmid, scal = params["Asym"], params["xmid"], params["scal"]
    e1 = data["age"] - xmid                           # .expr1 <- input - xmid
    e4 = nlmodels.r_exp(-e1 / scal)                   # .expr4 <- exp(-.expr1/scal)
    e5 = 1 + e4
    e11 = e5 * e5                                     # .expr5^2 (R_POW: x * x)
    value = Asym / e5
    grad = np.column_stack([1 / e5, -(Asym * (e4 * (1 / scal)) / e11),
                            -(Asym * (e4 * (e1 / (scal * scal))) / e11)])
    return value, grad


# case -> (start, extra nlmer() keyword arguments)
CASES = {
    "orange_Asym": (O_START, {}),
    "orange_Asym_xmid": (O_START, {}),
    "orange_nAGQ0": (O_START, {"nAGQ": 0}),
    "orange_bobyqa": (O_START, {"control": ("optimizer", "bobyqa")}),
    "orange_startlist": ({"nlpars": O_START}, {}),
    "orange_deriv": (O_START, {"models": {"logist": _r_logist}}),
    "theoph_nm2": (TH_START, TOL8),
    "theoph_nm3": (TH_START, {}),
    "theoph_nm4": (TH_START, TOL8),
    "theoph_nm5": (TH_START, TOL8),
    "theoph_conv_nm2": (TH_START, {}),
    "loblolly_SSasymp": ({"Asym": 103.0, "R0": -8.5, "lrc": -3.3}, {}),
    "puromycin_SSmicmen": ({"Vm": 200.0, "K": 0.05}, {}),
    "co2_SSasympOff": ({"Asym": 32.0, "lrc": -4.6, "c0": 43.0}, {}),
    "co2_SSasympOrig": ({"Asym": 32.0, "lrc": -4.6}, {}),
    "indometh_SSbiexp": ({"A1": 2.8, "lrc1": 0.8, "A2": 0.6, "lrc2": -1.3}, {}),
    "dnase_SSfpl": ({"A": -0.0079, "B": 2.37, "xmid": 1.5, "scal": 1.04}, {}),
    "chickweight_SSlogis": ({"Asym": 937.0, "xmid": 35.0, "scal": 11.0}, {}),
}
SLOW = {"co2_SSasympOff", "dnase_SSfpl"}     # > 10000 devfun calls each


def load_data(d: Path) -> dict:
    arrays = read_fixture(d)
    levels = {}
    for line in (d / "data_levels.txt").read_text().splitlines():
        if line:
            f = line.split("\t")
            levels[f[0]] = (f[1] == "TRUE", f[2:])
    data = {}
    for k, v in arrays.items():
        if k.startswith("data_") and k.endswith("_code"):
            ordered, lev = levels[k[5:-5]]
            data[k[5:-5]] = RFactor(list(lev), v.astype(np.int64), ordered)
        elif k.startswith("data_"):
            data[k[5:]] = v
    return data


def run(case, **over):
    start, kw = CASES[case]
    kw = {**kw, **over}
    if "control" in kw and isinstance(kw["control"], tuple):
        kw["control"] = nlmerControl(**dict([kw["control"]]))
    d = FIX / case
    F = facts(d)
    driver.TRACE = []
    import warnings
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = nlmer(F["formula"][0], load_data(d), start=start, **kw)
        return read_fixture(d), F, m, driver.TRACE, [str(x.message) for x in w]
    finally:
        driver.TRACE = None


_CACHE: dict = {}


def run_cached(case):
    if case not in _CACHE:
        _CACHE[case] = run(case)
    return _CACHE[case]


# R's generator phase codes: 0=init 1=opt1 2=opt2 3=deriv 4=reset
def phase_code(phase: str, stage: int) -> int:
    return {"init": 0, "derivs": 3, "reset": 4}.get(phase, 1 if stage == 0 else 2)


def first_trace_diff(trace, R):
    off = np.cumsum(np.r_[0, R["trace_npar"]])
    for k, (ph, par, dev, stage) in enumerate(trace):
        if k >= R["trace_deviance"].size:
            return k, "extra call"
        if (phase_code(ph, stage) != R["trace_phase"][k]
                or bits(par) != bits(R["trace_par"][off[k]:off[k + 1]])
                or bits(dev) != bits(R["trace_deviance"][k])):
            return k, (ph, stage, par, dev)
    if len(trace) != R["trace_deviance"].size:
        return len(trace), "missing calls"
    return None


def _params(case):
    return [pytest.param(c, marks=pytest.mark.slow) if c in SLOW else c for c in CASES]


@pytest.mark.parametrize("case", _params(CASES))
def test_trace_bitwise(case):
    R, F, m, trace, _ = run_cached(case)
    assert first_trace_diff(trace, R) is None


@pytest.mark.parametrize("case", _params(CASES))
def test_fit_bitwise(case):
    R, F, m, trace, warns = run_cached(case)
    assert list(m.fixef) == F["fixef_names"]
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.beta) == bits(R["beta"])
    assert bits(m.theta) == bits(R["theta"])
    assert bits(m.u) == bits(R["u"])
    assert bits(m.b) == bits(R["b"])
    assert bits(m.sigma) == bits(R["sigma"])
    assert bits(m.logLik) == bits(R["logLik"])
    assert bits(m.deviance) == bits(R["deviance"])
    cmp, dims = m.devcomp.cmp, m.devcomp.dims
    assert list(cmp) == F["cmp_names"] and list(dims) == F["dims_names"]
    assert np.array_equal(np.array(list(cmp.values())), R["devcomp_cmp"], equal_nan=True)
    assert bits([v if v == v else math.nan for v in cmp.values()]) == \
        bits(np.where(np.isnan(R["devcomp_cmp"]), math.nan, R["devcomp_cmp"]))
    assert np.array_equal(np.array(list(dims.values()), float), R["devcomp_dims"], equal_nan=True)
    assert m.resp.pnames == F["resp_pnames"]
    assert bits(m.resp.mu) == bits(R["resp_mu"])
    assert bits(m.resp.ptr().wrss()) == bits(R["resp_wrss"])
    oi = m.optinfo
    assert oi.feval == R["optinfo_feval"][0]
    assert bits(oi.val) == bits(R["optinfo_val"])
    assert oi.conv.opt == R["optinfo_conv_opt"][0]
    assert oi.message == F["optinfo_message"][0]
    assert [w for w in oi.warnings] == [w for w in F["optinfo_warnings"] if w]
    if "optinfo_gradient" in R:
        assert bits(oi.derivs.gradient) == bits(R["optinfo_gradient"])
        assert bits(oi.derivs.Hessian.ravel(order="F")) == bits(R["optinfo_Hessian"].ravel(order="F"))
    else:
        assert oi.derivs is None
    assert warns == [w for w in F["warnings"] if w]
    assert isNLMM(m) and F["isNLMM"] == ["TRUE"]
