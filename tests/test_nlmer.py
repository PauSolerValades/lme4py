"""Track N1: nlmer() vs genuine R lme4 2.1-0 (tests/fixtures/nlmer, written by
tools/gen_fixture_nlmer.R; DESIGN D39). Bitwise: the selfStart models' value and
gradient on a grid, every devfun call of each fit, the fit, R's errors."""
from pathlib import Path

import numpy as np

from blas_tolerance import IS_SCIPY, TOL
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
from lme4python.nlmm import nlmer, nlmerControl                 # noqa: E402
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
    "orange_na_subset": (O_START, {"subset": "age > 118"}),      # + an NA response row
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


def _same_dev(a, b) -> bool:
    """Deviance equality: bitwise on the dev build; on a scipy-openblas wheel the
    devfun's deviance may move by <= 2.84e-14 (measured over 13,439 calls, while
    every `par` stayed bitwise): DESIGN E6, option A (tests/blas_tolerance.py)."""
    if IS_SCIPY:
        return abs(float(a) - float(b)) <= TOL["trace_dev"][1]
    return bits(a) == bits(b)


def first_trace_diff(trace, R):
    off = np.cumsum(np.r_[0, R["trace_npar"]])
    for k, (ph, par, dev, stage) in enumerate(trace):
        if k >= R["trace_deviance"].size:
            return k, "extra call"
        if (phase_code(ph, stage) != R["trace_phase"][k]
                or bits(par) != bits(R["trace_par"][off[k]:off[k + 1]])
                or not _same_dev(dev, R["trace_deviance"][k])):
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


# ---- construction state (R: the stage-1 devfun before its first call) ------------------

PP_ARRAYS = ("X", "RZX", "V", "VtV", "Utr", "Vtr", "Xwts", "beta0", "delb", "delu", "theta",
             "u0")
RESP_ARRAYS = ("y", "weights", "offset", "mu", "sqrtXwt", "sqrtrwt", "wtres", "gam")


@pytest.mark.parametrize("case", ["orange_Asym", "orange_Asym_xmid", "theoph_nm3",
                                  "indometh_SSbiexp", "dnase_SSfpl", "orange_deriv"])
def test_construction_bitwise(case):
    start, kw = CASES[case]
    d = FIX / case
    R = read_fixture(d)
    kw = {k: v for k, v in kw.items() if k not in ("nAGQ", "control")}
    devfun = nlmer(facts(d)["formula"][0], load_data(d), start=start, nAGQ=0,
                   devFunOnly=True, **kw)
    pp, resp = devfun.rho.pp, devfun.rho.resp
    for f in PP_ARRAYS:
        assert bits(getattr(pp, f).ravel(order="F")) == bits(R["init_pp_" + f].ravel(order="F")), f
    assert bits(pp.Lind.astype(float)) == bits(R["init_pp_Lind"].astype(float))
    for f in ("Lambdat", "LamtUt", "Ut", "Zt"):
        a, r = getattr(pp, f), R["init_pp_" + f]
        assert a.shape == r["shape"], f
        assert np.array_equal(a.i, r["i"]) and np.array_equal(a.p, r["p"]), f
        assert bits(a.x) == bits(r["x"]), f
    for f in RESP_ARRAYS:
        assert bits(getattr(resp, f)) == bits(R["init_resp_" + f]), f
    assert pp.Xwts is resp.sqrtXwt            # one R vector (merPredD$new's as.numeric)


# ---- controls: each mechanism can fail ---------------------------------------------------

def test_control_perturbed_start():
    """One ulp in a start value changes R's path (from call 2: the first two PRSS
    solutions do not keep that bit)."""
    R = read_fixture(FIX / "orange_Asym")
    start = dict(O_START, Asym=np.nextafter(200.0, 300.0))
    d = FIX / "orange_Asym"
    driver.TRACE = []
    try:
        nlmer(facts(d)["formula"][0], load_data(d), start=start)
        trace = driver.TRACE
    finally:
        driver.TRACE = None
    assert first_trace_diff(trace, R) is not None


def test_control_wrong_model():
    """A model one rounding away from R's (1/scal^2 as 1/scal/scal) diverges."""
    def logist2(params, data):
        v, g = _r_logist(params, data)
        e1 = data["age"] - params["xmid"]
        e4 = nlmodels.r_exp(-e1 / params["scal"])
        e5 = 1 + e4
        g[:, 2] = -(params["Asym"] * (e4 * (e1 / params["scal"] / params["scal"])) / (e5 * e5))
        return v, g
    R, F, m, trace, _ = run("orange_deriv", models={"logist": logist2})
    assert first_trace_diff(trace, R) is not None


def test_control_nAGQ():
    """nAGQ = 0 instead of R's 1: the same first stage, then other calls."""
    R, F, m, trace, _ = run("orange_Asym", nAGQ=0)
    k, _ = first_trace_diff(trace, R)
    assert k > 0


def test_control_u0_alias(monkeypatch):
    """R's rho$u0 is pp$u0 itself (the core updates it in place): a copy changes R's path."""
    import lme4python.nlmm as nl
    orig = nl.mkdevfun_nl

    def copied(rho, nAGQ, maxit=300):
        rho.u0 = np.array(rho.u0)
        return orig(rho, nAGQ, maxit)
    monkeypatch.setattr(nl, "mkdevfun_nl", copied)
    R, F, m, trace, _ = run("orange_Asym")
    assert first_trace_diff(trace, R) is not None


# ---- callback errors surface as the model's Python exception ------------------------------

class _Boom(Exception):
    pass


@pytest.mark.parametrize("when", [1, 2, 40])
def test_callback_error_propagates(when):
    """An exception in the model (at its 1st call: in nlformula; 2nd: nls_Create's
    updateMu; 40th: inside nlmerLaplace's PRSS loop) reaches the caller unchanged; the
    core is left usable (a second fit works)."""
    calls = {"n": 0}

    def bad(params, data):
        calls["n"] += 1
        if calls["n"] == when:
            raise _Boom(f"model failed at call {when}")
        return _r_logist(params, data)
    with pytest.raises(_Boom, match=f"call {when}"):
        run("orange_deriv", models={"logist": bad})
    R, F, m, trace, _ = run_cached("orange_deriv")
    assert first_trace_diff(trace, R) is None


def test_callback_bad_shapes():
    def short(params, data):
        v, g = _r_logist(params, data)
        return v[:-1], g
    with pytest.raises(ValueError, match="length\\(val\\) == n is not TRUE"):
        run("orange_deriv", models={"logist": short})
    calls = {"n": 0}

    def short_later(params, data):      # R's C++ check: "dimension mismatch"
        calls["n"] += 1
        v, g = _r_logist(params, data)
        return (v[:-1], g) if calls["n"] > 1 else (v, g)
    with pytest.raises(ValueError, match="^dimension mismatch$"):
        run("orange_deriv", models={"logist": short_later})


def test_capi_callback_status():
    """C API level: a nonzero callback status fails the call with LME4_ERR_RUNTIME."""
    import ctypes as C
    from lme4python import _capi
    n = 3
    arr = lambda k, v=0.0: np.full(k, v)
    y, w, mu, sr, wt = arr(n, 1.0), arr(n, 1.0), arr(n), arr(n, 1.0), arr(n, 1.0)
    off, gam, sx = arr(n), arr(n), arr(n)
    cb = _capi._NLMOD(lambda env, lp, nn, npar, mu_, g: 7)
    h = C.c_void_p()
    st = _capi._lib.lme4_nls_Create(*[_capi._dv(a, "a") for a in (y, w, off, mu, sx, sr, wt, gam)],
                                    cb, None, 1, C.byref(h))
    assert st == 0
    out = C.c_double()
    st = _capi._lib.lme4_nls_updateMu(h, gam.ctypes.data_as(_capi._P), n, C.byref(out))
    assert st == -2 and _capi._lib.lme4_last_error() == b"nonlinear model evaluation failed"
    _capi._lib.lme4_nlsResp_free(h)


# ---- R's errors ----------------------------------------------------------------------------

ERRORS = dict(ln.split("\t", 1) for ln in (FIX / "errors" / "errors.txt").read_text().splitlines())
F1 = "circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree"
F2 = "circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym + xmid | Tree"


def _orange():
    return load_data(FIX / "orange_Asym")


@pytest.mark.parametrize("tag,formula,kw,exc", [
    ("no_start", F1, {}, ValueError),
    ("offset_length_n", F1, {"start": O_START, "offset": np.full(35, 0.1)}, ValueError),
    ("unnamed_start", F1, {"start": [200.0, 725.0, 350.0]}, ValueError),
    ("start_list_no_nlpars", F1, {"start": {"foo": O_START}}, ValueError),
    ("start_extra_par", F1, {"start": {**O_START, "foo": 1.0}}, ValueError),
    ("start_length2", F1, {"start": {"nlpars": {"Asym": [1.0, 2.0], "xmid": 725.0,
                                                 "scal": 350.0}}}, ValueError),
    ("one_in_meform", "circumference ~ SSlogis(age, Asym, xmid, scal) ~ 1 + Asym | Tree",
     {"start": O_START}, ValueError),
    ("no_gradient", "circumference ~ SSlogis(age, Asym, xmid, 2 * scal) ~ Asym | Tree",
     {"start": O_START}, ValueError),
])
def test_R_errors(tag, formula, kw, exc):
    with pytest.raises(exc) as e:
        nlmer(formula, _orange(), **kw)
    assert str(e.value) == ERRORS[tag]


@pytest.mark.parametrize("tag,formula,kw,exc", [
    ("nAGQ2", F1, {"nAGQ": 2}, NotImplementedError),
    ("nAGQ2_vector", F2, {"nAGQ": 2}, ValueError),
    # prior weights: R's C++ PRSS step halving fails (runtime_error -> RuntimeError)
    ("weights_step_factor", F1, {"weights": np.resize([1.0, 2.0, 0.5], 35)}, RuntimeError)])
def test_R_errors_traced(tag, formula, kw, exc):
    """R's errors after devfun calls (nAGQ > 1: R runs the whole first stage first; the
    weights case fails inside the core): the same calls, then R's message."""
    R = read_fixture(FIX / "errors" / tag)
    driver.TRACE = []
    try:
        with pytest.raises(exc) as e:
            nlmer(formula, load_data(FIX / "errors" / tag), start=O_START, **kw)
        trace = driver.TRACE
    finally:
        driver.TRACE = None
    assert str(e.value) == ERRORS[tag]
    assert first_trace_diff(trace, R) is None
    assert len(trace) > 1 if tag.startswith("nAGQ") else len(trace) == 0   # fails in call 1


def test_nlmerControl_defaults():
    c = nlmerControl()
    assert c.optimizer == ("Nelder_Mead", "Nelder_Mead") and c.tolPwrss == 1e-10 and c.optCtrl == {}
    assert nlmerControl("bobyqa").optimizer == ("bobyqa", "bobyqa")
    assert nlmerControl(["bobyqa", "Nelder_Mead"]).optimizer == ("bobyqa", "Nelder_Mead")
    with pytest.raises(ValueError, match=r"^is.list\(optCtrl\) is not TRUE$"):
        nlmerControl(optCtrl=[1])


def test_verbose4_text(capfd):
    """verbose = 4: the core's PRSS lines (R: Rprintf; here printf on fd 1), byte-equal."""
    want = (FIX / "verbose" / "orange_nAGQ0_verbose4.txt").read_text()
    capfd.readouterr()
    nlmer(F1, _orange(), start=O_START, nAGQ=0, verbose=4)
    assert capfd.readouterr().out == want
