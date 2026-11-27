"""lmer() end to end vs a genuine R lmer() (tests/fixtures/sleepstudy_ml_opt,
written by tools/gen_fixture_opt_sleepstudy.R). Needs `make shared` and
PyPI nlopt==2.11.0.
"""
import math
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from fixtures_io import read_fixture
from test_fixture_contract import TOL, check_all, load_fixture
from test_glue_sleepstudy import load_sleepstudy
from lme4python import lmer, lmerControl

D = Path(__file__).parent / "fixtures" / "sleepstudy_ml_opt"
FORMULA = "Reaction ~ Days + (Days|Subject)"


def _load(d: Path):
    return read_fixture(d), dict(line.split("\t", 1) for line in (d / "optinfo.txt").read_text().splitlines())


R, RTXT = _load(D)
# "singular": theta[3] ends on its bound -> restart_edge branch runs, deriv12 skipped
# (fixture README; same generator).
RS, RSTXT = _load(D / "singular")
CASES = {"sleepstudy": (FORMULA, None, R, RTXT, 53),
         "singular": ("y ~ Days + (Days|Subject)", RS["y"], RS, RSTXT, 50)}


def fit_traced(formula=FORMULA, y=None, **kw):
    data = dict(load_sleepstudy())
    if y is not None:
        data["y"] = y
    driver.TRACE = []
    try:
        m = lmer(formula, data, REML=False, **kw)
        return m, driver.TRACE
    finally:
        driver.TRACE = None


def bits(v) -> bytes:
    return np.asarray(v, dtype="<f8").tobytes()


def first_trace_diff(trace, R=R):
    """Index of the first call differing from R's (phase, theta, deviance bits), else None."""
    n = len(R["trace_deviance"])
    for k in range(max(n, len(trace))):
        if k >= n or k >= len(trace):
            return k
        phase, theta, dev = trace[k]
        if (driver.PHASES[phase] != R["trace_phase"][k] or bits(theta) != bits(R["trace_theta"][:, k])
                or bits(dev) != bits(R["trace_deviance"][k])):
            return k
    return None


def ulps(a: float, b: float) -> int:
    ia, ib = (int(np.array(x, "<f8").view("<i8")) for x in (a, b))
    return abs(ia - ib)


def describe(trace, k, R=R) -> str:
    def row(src, i):
        if i >= len(src[0]):
            return "<none>"
        return f"phase={src[0][i]} theta={src[1][i]} dev={src[2][i]!r}"
    ours = ([driver.PHASES[p] for p, _, _ in trace], [list(t) for _, t, _ in trace],
            [d for _, _, d in trace])
    r = (list(R["trace_phase"]), [list(R["trace_theta"][:, i]) for i in range(R["trace_theta"].shape[1])],
         list(R["trace_deviance"]))
    return f"first differing devfun call #{k}: ours {row(ours, k)} | R {row(r, k)}"


@pytest.mark.parametrize("case", CASES)
def test_devfun_trace_bitwise_equal_to_R(case) -> None:
    formula, y, R, _, _ = CASES[case]
    m, trace = fit_traced(formula, y)
    k = first_trace_diff(trace, R)
    print(f"{case}: calls ours {len(trace)}, R {len(R['trace_deviance'])}; phases "
          f"{sorted(set(p for p, _, _ in trace))}")
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("case", CASES)
def test_feval_and_convergence_as_R(case) -> None:
    formula, y, R, RTXT, feval = CASES[case]
    m, _ = fit_traced(formula, y)
    oi = m.optinfo
    assert int(R["optinfo_feval"][0]) == feval
    assert oi.feval == int(R["optinfo_feval"][0])
    assert oi.conv.opt == int(R["optinfo_conv_opt"][0])
    assert oi.message == RTXT["optinfo_message"]
    assert oi.optimizer == RTXT["optinfo_optimizer"]
    assert len(oi.warnings) == int(RTXT["optinfo_warnings_count"])
    want = RTXT["optinfo_conv_lme4"]
    assert oi.conv.lme4 is not None and oi.conv.lme4.code is None
    assert " | ".join(f"messages={x}" for x in oi.conv.lme4.messages) == want
    assert bits(oi.val) == bits(R["optinfo_val"])
    if "optinfo_derivs_gradient" in R:
        assert bits(oi.derivs.gradient) == bits(R["optinfo_derivs_gradient"])
        assert bits(oi.derivs.Hessian) == bits(R["optinfo_derivs_Hessian"])
    else:
        assert oi.derivs is None


def test_lmermod_vs_yaml_fixture_within_tolerance() -> None:
    m, _ = fit_traced()
    q = load_fixture()["quantities"]
    got = {"fixef": m.fixef, "theta": list(m.theta), "sigma": m.sigma, "logLik": m.logLik}
    pairs = [(f"fixef[{k}]", m.fixef[k], v) for k, v in q["fixef"].items()]
    pairs += [(f"theta[{i}]", g, w) for i, (g, w) in enumerate(zip(m.theta, q["theta"]))]
    pairs += [("sigma", m.sigma, q["sigma"]), ("logLik", m.logLik, q["logLik"])]
    for name, g, w in pairs:
        print(f"{name}: {ulps(g, w)} ulps")
    assert check_all(got) == [], TOL
    assert all(ulps(g, w) == 0 for _, g, w in pairs)     # target met: identical to R


@pytest.mark.parametrize("case", CASES)
def test_lmermod_bitwise_vs_R_fit(case) -> None:
    formula, y, R, _, _ = CASES[case]
    m, _ = fit_traced(formula, y)
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"])
    assert bits(m.sigma) == bits(R["sigma"][0])
    assert bits(m.logLik) == bits(R["logLik"][0])
    assert bits(m.deviance) == bits(R["deviance"][0])


def test_REML_default_is_REML() -> None:
    """R's default REML=TRUE (Track D; fit vs R in tests/test_lmer_reml.py)."""
    m = lmer(FORMULA, load_sleepstudy())
    assert m.REML is True
    assert bits(m.theta) == bits(lmer(FORMULA, load_sleepstudy(), REML=True).theta)


def test_nlopt_options_as_R() -> None:
    """The options nloptr hands to NLopt (src/nloptr.c getOptions) == R's."""
    lme4_ctrl = {"print_level": 0.0, "algorithm": "NLOPT_LN_BOBYQA", "xtol_abs": 1e-8,
                 "ftol_abs": 1e-8, "maxeval": 1e5}          # optwrap + nloptwrap defaults
    ours = driver.nloptr_add_default_options(lme4_ctrl, np.zeros(3))
    for k in ("algorithm", "stopval", "ftol_rel", "ftol_abs", "xtol_rel", "xtol_abs", "maxeval",
              "maxtime", "population", "vector_storage", "ranseed", "print_level"):
        want = RTXT[f"nloptr_opt_{k}"]
        got = ours[k]
        if k == "algorithm":
            assert got == want
        else:
            assert float(np.ravel(got)[0]) == float(want), k


@pytest.mark.parametrize("optCtrl", [{"xtol_rel": 0.0}, {"xtol_rel": 1e-4 * (1 + 2**-52)},
                                     {"ftol_abs": 1e-6}])
def test_control_changed_option_breaks_trace(optCtrl) -> None:
    """Control: the trace test detects a changed optimizer option. xtol_rel=0 is
    what we would pass if we missed nloptr's default xtol_rel=1e-4; 1e-4 one ulp
    up already changes call #32 (BOBYQA's rhoend depends on xtol_rel).
    Not usable as controls (no effect here, notes): ftol_abs 1e-9, xtol_abs 1e-7/1e-9."""
    m, trace = fit_traced(control=lmerControl(optCtrl=optCtrl))
    k = first_trace_diff(trace)
    print(optCtrl, describe(trace, k) if k is not None else "no difference")
    assert k is not None
