"""lmer() driver branches vs genuine R lmer() runs (Track G).

Fixtures: tests/fixtures/branches/<case>/ from tools/gen_fixture_branches.R
(README there). Per case: every devfun call (phase, theta, deviance) bitwise,
the fit bitwise, R's warnings/messages in order with R's text, or R's error.
"""
import logging
import warnings
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from test_glue_sleepstudy import load_sleepstudy
from test_lmer_sleepstudy import bits, describe, first_trace_diff
import lme4python.driver as driver
from lme4python import lmer, lmerControl
from lme4python.driver import _makeCC

D = Path(__file__).parent / "fixtures" / "branches"
FORMULA = "y ~ Days + (Days|Subject)"


def grad_cc(action, relTol=None):           # R: lmerControl(check.conv.grad = "<action>")
    return _makeCC(action, 2e-3, relTol=relTol)


# Python equivalent of each case's R lmerControl() (R source in facts.txt "control")
CONTROLS = {
    "check_boundary": lmerControl(),
    "check_boundary_reject": lmerControl(boundary_tol=0.3),
    "restart_edge": lmerControl(),
    "use_last_params": lmerControl(use_last_params=True),
    "hess_relTol": lmerControl(check_conv_grad=grad_cc("warning", relTol=1e-3),
                               check_conv_hess=_makeCC("warning", 0.05)),
    "hess_singular": lmerControl(check_conv_hess=_makeCC("warning", 100)),
    "hess_negative": lmerControl(optCtrl={"maxeval": 5}),
    "maxeval40": lmerControl(optCtrl={"maxeval": 40}),
    "grad_stop": lmerControl(check_conv_grad=grad_cc("stop"), optCtrl={"maxeval": 40}),
    "grad_message": lmerControl(check_conv_grad=grad_cc("message"), optCtrl={"maxeval": 40}),
    "roundoff": lmerControl(optCtrl={"xtol_rel": 0, "ftol_abs": 0, "xtol_abs": 0}),
}


# Python type of R's stop() per error case (DESIGN C4: check level "stop" ->
# RuntimeError; an invalid control value -> ValueError)
ERRORS = {"grad_stop": RuntimeError, "grad_message": ValueError}


def load(case):
    d = D / case
    facts = dict(line.split("\t", 1) for line in (d / "facts.txt").read_text().splitlines())
    facts = {k: v.replace("\\n", "\n") for k, v in facts.items()}
    return read_fixture(d), facts


def r_conditions(facts):
    return [tuple(facts[f"condition_{k}"].split("\t", 1))
            for k in range(1, int(facts["conditions_count"]) + 1)]


class _Recorder(logging.Handler):
    def __init__(self, out):
        super().__init__()
        self.out = out

    def emit(self, record):
        self.out.append(("message", record.getMessage()))


def run(case, control=None, y=None):
    """lmer() traced; returns (fit or exception, trace, [(type, text)] in order)."""
    R, _ = load(case)
    data = dict(load_sleepstudy())
    data["y"] = R["y"] if y is None else y
    conds = []
    rec = _Recorder(conds)
    driver.log.addHandler(rec)
    driver.TRACE = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = lambda m, *a, **k: conds.append(("warning", str(m)))
            try:
                out = lmer(FORMULA, data, REML=False, control=control or CONTROLS[case])
            except Exception as e:      # R's stop() -> compared with the fixture's error
                out = e
        return out, driver.TRACE, conds
    finally:
        driver.TRACE = None
        driver.log.removeHandler(rec)


def lme4conv_as_R(c):
    """Our Lme4Conv/None in the fixture's text form."""
    if c is None:
        return {"lme4conv": "NULL", "lme4conv_code": "NULL", "lme4conv_messages_count": "0"}
    out = {"lme4conv": "list",
           "lme4conv_code": "NULL" if c.code is None else " ".join(str(int(v)) for v in np.ravel(c.code)),
           "lme4conv_messages_count": str(len(c.messages))}
    out.update({f"lme4conv_message_{k}": m for k, m in enumerate(c.messages, 1)})
    return out


@pytest.mark.parametrize("case", CONTROLS)
def test_branch_as_R(case) -> None:
    R, facts = load(case)
    m, trace, conds = run(case)
    k = first_trace_diff(trace, R)
    assert k is None, describe(trace, k, R)
    assert conds == r_conditions(facts)
    if "error" in facts:
        assert type(m) is ERRORS[case] and str(m) == facts["error"]
        return
    assert not isinstance(m, Exception), repr(m)
    oi = m.optinfo
    assert oi.feval == int(R["optinfo_feval"][0])
    assert oi.conv.opt == int(R["optinfo_conv_opt"][0])
    assert oi.message == facts["optinfo_message"]
    assert len(oi.warnings) == int(facts["optinfo_warnings_count"])
    assert bits(oi.val) == bits(R["optinfo_val"])
    if "optinfo_derivs_gradient" in R:
        assert bits(oi.derivs.gradient) == bits(R["optinfo_derivs_gradient"])
        assert bits(oi.derivs.Hessian) == bits(R["optinfo_derivs_Hessian"])
    else:
        assert oi.derivs is None
    want = {k: v for k, v in facts.items() if k.startswith("lme4conv")}
    assert lme4conv_as_R(oi.conv.lme4) == want
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"])
    assert bits(m.sigma) == bits(R["sigma"][0])
    assert bits(m.logLik) == bits(R["logLik"][0])
    assert bits(m.deviance) == bits(R["deviance"][0])


def test_nloptr_objective_error_propagates_as_R() -> None:
    """R: an error in eval_f unwinds out of nloptr (fixture nloptr_error). Before
    Track G's fix the C7 shortcut swallowed it (NLopt status -5 = FORCED_STOP,
    set by PyPI nlopt when the callback raises) and returned the best x."""
    facts = dict(line.split("\t", 1) for line in (D / "nloptr_error" / "facts.txt").read_text().splitlines())
    n = [0]

    def f(x):
        n[0] += 1
        if n[0] > 10:
            raise RuntimeError("boom")           # R: stop("boom")
        return float(np.sum(x**2))

    with pytest.raises(RuntimeError) as e:
        driver.nloptr([1.0, 2.0], f, opts={"algorithm": "NLOPT_LN_BOBYQA", "xtol_rel": 1e-8})
    assert str(e.value) == facts["error"]
    assert n[0] == int(facts["eval_count"])
