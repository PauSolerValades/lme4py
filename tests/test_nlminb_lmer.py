"""Track S: lmer(control=lmerControl(optimizer="nlminbwrap")) vs genuine, traced R
lmer() calls (tests/fixtures/nlminb/lmer_<case>/, tools/gen_fixture_nlminb.R part 2):
every devfun call bitwise, fit, devcomp, optinfo (feval NA, conv, message, control,
warnings, derivs), conditions in order, console output — Track P's checks
(tests/test_optimizers.py ``run``/``mismatches``) on this fixture directory."""
from pathlib import Path

import pytest

import lme4python.nlminb as N
import test_optimizers as TO
from blas_tolerance import IS_SCIPY, eq
from fixtures_io import read_fixture
from lme4python import lmerControl

# measured to differ in the devfun trace/final point on installed wheels
SCIPY_TOL_CASES = {"lmer_crossed_slope_ml"}

FXL = Path(__file__).parent / "fixtures" / "nlminb"
NB = "nlminbwrap"
CASES = {
    "lmer_sleepstudy_ml": dict(control=lmerControl(optimizer=NB)),
    "lmer_sleepstudy_reml": dict(control=lmerControl(optimizer=NB)),
    "lmer_penicillin_reml": dict(control=lmerControl(optimizer=NB)),
    "lmer_crossed_slope_ml": dict(control=lmerControl(optimizer=NB)),
    "lmer_singular_ml": dict(control=lmerControl(optimizer=NB)),
    "lmer_intercept_bound_reml": dict(control=lmerControl(optimizer=NB)),
    "lmer_intercept_bound_start": dict(control=lmerControl(optimizer=NB), start=1),
    "lmer_maxfun": dict(control=lmerControl(optimizer=NB, optCtrl={"maxfun": 10})),
    "lmer_optctrl": dict(control=lmerControl(optimizer=NB, optCtrl={
        "rel.tol": 1e-12, "iter.max": 300, "eval.max": 500})),
    "lmer_unknown_ctrl": dict(control=lmerControl(optimizer=NB, optCtrl={"xtol_rel": 1e-6})),
    "lmer_verbose": dict(control=lmerControl(optimizer=NB), verbose=1),
    "lmer_trace": dict(control=lmerControl(optimizer=NB, optCtrl={"trace": 1})),
}


@pytest.fixture
def here(monkeypatch):
    monkeypatch.setattr(TO, "FX", FXL)
    monkeypatch.setattr(TO, "CASES", CASES)


def test_cases_cover_fixtures() -> None:
    assert sorted(CASES) == sorted(p.name for p in FXL.iterdir() if p.name.startswith("lmer_"))


@pytest.mark.parametrize("case", sorted(CASES))
def test_lmer_nlminbwrap_equals_R(case, here) -> None:
    m, trace, conds = TO.run(case)
    print(f"{case}: calls ours {len(trace)}")
    if IS_SCIPY and case in SCIPY_TOL_CASES:
        # a 1-ulp devfun difference moves the nlminb step: the devfun trace cannot
        # match (DESIGN E6 option A); compare the final optimum (theta = par,
        # logLik = objective) instead.
        d = FXL / case
        T, R = TO.facts(d), read_fixture(d)
        assert eq(m.theta, R["theta"], "theta", True)
        assert eq(m.logLik, R["logLik"], "logLik", True)
        assert m.optinfo.conv.opt == int(T["conv_opt"][0])
        assert m.optinfo.message == T["message"][0]
        assert conds == T["conditions"]
        return
    assert TO.mismatches(case, m, trace, conds) == []


# Controls: a changed mechanism must make the comparison fail (each was run).
CONTROLS = {
    "optimizer choice": ("lmer_sleepstudy_ml", dict(control=lmerControl(optimizer="bobyqa"))),
    "maxfun reaches eval.max": ("lmer_maxfun", dict(control=lmerControl(
        optimizer=NB, optCtrl={"maxfun": 11}))),
    "rel.tol reaches PORT": ("lmer_optctrl", dict(control=lmerControl(optimizer=NB, optCtrl={
        "rel.tol": 1e-6, "iter.max": 300, "eval.max": 500}))),
    "trace reaches ditsum": ("lmer_trace", dict(control=lmerControl(optimizer=NB, optCtrl={"trace": 2}))),
    "verbose warning": ("lmer_verbose", dict(control=lmerControl(optimizer=NB), verbose=0)),
}


@pytest.mark.parametrize("name", CONTROLS)
def test_control_changed_mechanism_is_detected(name, here) -> None:
    case, kw = CONTROLS[name]
    bad = TO.mismatches(case, *TO.run(case, **kw))
    print(name, bad[:1])
    assert bad
    if name != "verbose warning":       # the option reached the optimizer: another path
        assert bad[0].startswith(("trace", "verbose output"))


def test_control_uninitialised_nred_in_lmer(here, monkeypatch) -> None:
    """The (1 | Subject) fit from start = 1 reaches theta = 0 with no free variable:
    R's convergence message comes from DD7DGB's uninitialised NRED (DESIGN S3);
    with NaN instead of a positive subnormal the message differs."""
    monkeypatch.setattr(N, "_NRED_UNSET", float("nan"))
    bad = TO.mismatches("lmer_intercept_bound_start", *TO.run("lmer_intercept_bound_start"))
    print(bad)
    assert any(b.startswith("message") for b in bad)
