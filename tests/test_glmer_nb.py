"""Track Y4: glmer.nb() vs genuine R lme4 2.0-6 / MASS 7.3-65 (fixtures
tests/fixtures/glmer_nb/, tools/gen_fixture_glmer_nb.R). Needs `zig build` and
PyPI nlopt==2.11.0. Everything is compared bitwise (0 ulps)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from test_lmer_sleepstudy import bits

from lme4python import glmernb

FX = Path(__file__).parent / "fixtures" / "glmer_nb"


# ---- nmath digamma / trigamma ------------------------------------------------------

def test_digamma_trigamma_bitwise() -> None:
    R = read_fixture(FX / "nmath")
    x = [float(v) for v in R["x"]]
    assert bits([glmernb.digamma(v) for v in x]) == bits(R["digamma"])
    assert bits([glmernb.trigamma(v) for v in x]) == bits(R["trigamma"])


def test_digamma_control_can_fail() -> None:
    """Control: the same asymptotic series without the backward recurrence's
    PR#13714 summation order (forward instead of backward) is not R's bits."""
    R = read_fixture(FX / "nmath")
    x = [float(v) for v in R["x"]]
    orig = glmernb._dpsifn1

    def forward(xx, n):     # digamma via 1/x + 1/(x+1) + ... in the other order
        if n != 0 or not (0 < xx < 8):
            return orig(xx, n)
        k = int(8 - xx) + 1
        return orig(xx + k, n) + sum(1.0 / (xx + i) for i in range(k))
    glmernb._dpsifn1 = forward
    try:
        assert bits([glmernb.digamma(v) for v in x]) != bits(R["digamma"])
    finally:
        glmernb._dpsifn1 = orig


# ---- glmer.nb fits: theta iterations and every devfun call ------------------------

import warnings
from contextlib import contextmanager
from functools import lru_cache

import lme4python.driver as driver
from test_glmer import load_data
from lme4python import getME
from lme4python.driver import glmerControl
from lme4python.glmernb import glmer_nb

GT = "TICKS ~ YEAR + scale(HEIGHT) + (1 | BROOD)"
EP = "y ~ trt + V4 + (1 | subject)"
CASES = {
    "grouseticks": (GT, {}),
    "grouseticks_initCtrl": (GT, {"initCtrl": {"theta": 2}}),
    "epil": (EP, {}),
    "epil_nbcontrol": (EP, {"nb_control": glmerControl(optimizer="bobyqa")}),
}
PHASE = {"optimizer": 1, "derivs": 3, "reset": 4, "check_boundary": 5}


def facts(d: Path) -> dict:
    return {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}


@contextmanager
def recording():
    """driver.TRACE plus the refitNB thetas/devs and est_theta values, as the R
    generator's traces (refitNB entry/exit, est_theta exit)."""
    rec = {"nb_theta": [], "nb_dev": [], "est": []}
    orig_refit, orig_est = glmernb.refitNB, glmernb.est_theta

    def refitNB(m, theta, control=None):
        rec["nb_theta"].append(theta)
        out = orig_refit(m, theta, control)
        rec["nb_dev"].append(-2 * out.logLik)
        return out

    def est_theta(*a, **k):
        v = orig_est(*a, **k)
        rec["est"].append(v)
        return v
    glmernb.refitNB, glmernb.est_theta = refitNB, est_theta
    driver.TRACE = []
    try:
        yield rec
    finally:
        rec["trace"] = driver.TRACE
        driver.TRACE = None
        glmernb.refitNB, glmernb.est_theta = orig_refit, orig_est


def run_case(name: str, **extra):
    formula, kw = CASES[name]
    d = FX / name
    with recording() as rec, warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = glmer_nb(formula, load_data(d), **{**kw, **extra})
    rec["warnings"] = [str(x.message) for x in w]
    return m, rec


@lru_cache(maxsize=None)
def case(name: str):
    m, rec = run_case(name)
    d = FX / name
    return m, rec, read_fixture(d), facts(d)


def trace_arrays(trace):
    return (np.array([t[2] for t in trace]),
            np.concatenate([t[1] for t in trace]) if trace else np.zeros(0),
            np.array([len(t[1]) for t in trace]),
            np.array([PHASE[t[0]] for t in trace]))


@pytest.mark.parametrize("name", CASES)
def test_devfun_trace_bitwise(name) -> None:
    _, rec, R, _ = case(name)
    dev, par, npar, ph = trace_arrays(rec["trace"])
    assert len(dev) == len(R["trace_deviance"]), name
    assert bits(dev) == bits(R["trace_deviance"])
    assert bits(par) == bits(R["trace_par"]) and np.array_equal(npar, R["trace_npar"])
    assert np.array_equal(ph, R["trace_phase"])


@pytest.mark.parametrize("name", CASES)
def test_theta_iterations_bitwise(name) -> None:
    m, rec, R, T = case(name)
    assert bits(rec["nb_theta"]) == bits(R["nb_theta"])
    assert bits(rec["nb_dev"]) == bits(R["nb_dev"])
    assert bits([float(e) for e in rec["est"]]) == bits(R["est_theta"])
    assert bits([e.SE for e in rec["est"]]) == bits(R["est_theta_SE"])
    assert [str(m.nevals)] == T["nevals"]
    assert bits(m.call["family"].theta) == bits(float(T["call_family_theta"][0]))


@pytest.mark.parametrize("name", CASES)
def test_fit_bitwise(name) -> None:
    m, rec, R, T = case(name)
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"]) and bits(m.beta) == bits(R["beta"])
    assert bits(getME(m, "glmer.nb.theta")) == bits(R["glmer_nb_theta"])
    assert bits(m.logLik) == bits(R["logLik"]) and bits(m.sigma) == bits(R["sigma"])
    assert bits(m.deviance) == bits(R["deviance"])
    assert bits(getME(m, "u")) == bits(R["u"])
    assert bits(m.optinfo.val) == bits(R["optinfo_val"])
    assert [m.optinfo.optimizer] == T["optimizer"]
    assert [str(m.optinfo.feval)] == T["optinfo_feval"]
    assert [m.optinfo.message] == T["optinfo_message"]
    assert [m.family.family, m.family.link] == T["family"]
    assert rec["warnings"] == T["warnings"]


# ---- post-fit (Track Y3 surface) on the NB fits --------------------------------------

import lme4python.inference as inf
from lme4python import AIC, BIC, VarCorr, fitted, predict, ranef, residuals, simulate

POST = ("grouseticks", "epil")


def r_text(name: str, kind: str) -> str:
    """R's capture.output text minus the Data line (DESIGN H6/Q3, as Y3)."""
    lines = (FX / name / f"{kind}.txt").read_text().splitlines(True)
    return "".join(l for l in lines if not l.startswith("   Data: "))


@pytest.mark.parametrize("name", POST)
def test_summary_print_text(name) -> None:
    m = case(name)[0]
    assert str(inf.summary(m)) == r_text(name, "summary")
    assert inf.print_merMod(m) == r_text(name, "print")
    assert " Family: Negative Binomial(" in r_text(name, "summary")


@pytest.mark.parametrize("name", POST)
def test_summary_object_and_accessors(name) -> None:
    m, _, R, T = case(name)
    s = inf.summary(m)
    assert bits(s.coefficients) == bits(R["coefficients"]) and bits(s.vcov) == bits(R["vcov"])
    assert list(s.AICtab) == T["AICtab_names"] and bits(list(s.AICtab.values())) == bits(R["AICtab"])
    assert bits(AIC(m)) == bits(R["AIC"]) and bits(BIC(m)) == bits(R["BIC"])
    assert [str(inf.df_residual(m))] == T["df_residual"]
    assert [str(inf.npar(m))] == T["logLik_df"]           # npar.merMod: +1 for NB theta
    for ty in ("deviance", "pearson", "response", "working"):
        assert bits(residuals(m, ty)) == bits(R[f"resid_{ty}"]), ty
    assert bits(fitted(m)) == bits(R["fitted"])
    assert bits(predict(m, type="link")) == bits(R["predict_link"])
    assert bits(predict(m, type="response")) == bits(R["predict_resp"])
    for g, v in VarCorr(m).groups.items():
        assert bits(v.cov) == bits(R[f"varcor_{g}"])
    r = ranef(m, condVar=True)
    for g in r:
        f = r[g]
        assert bits(np.column_stack([f.columns[c] for c in f.columns])) == bits(R[f"ranef_{g}"])
        assert bits(np.asarray(f.postVar)) == bits(R[f"postVar_{g}"])


@pytest.mark.parametrize("name", POST)
def test_simulate_rnbinom_bitwise(name) -> None:
    m, _, R, _ = case(name)
    s2 = simulate(m, nsim=2, seed=101)
    assert list(s2.columns) == ["sim_1", "sim_2"]
    for k, v in s2.columns.items():
        assert bits(v) == bits(R[f"sim_{k}"])
    su = simulate(m, nsim=1, seed=7, use_u=True)
    assert bits(su.columns["sim_1"]) == bits(R["simu_sim_1"])


def test_verbose_text(capsys) -> None:
    """glmer.nb(verbose = TRUE): theta.ml's messages, then glmer.nb's and
    optTheta's cat() lines, byte-exact (R: messages and stdout in order)."""
    m, _ = run_case("grouseticks", verbose=True)
    assert bits(list(m.fixef.values())) == bits(case("grouseticks")[2]["fixef"])
    out = capsys.readouterr()
    assert out.err + out.out == (FX / "grouseticks" / "verbose.txt").read_text()


# ---- controls: each mechanism, broken on purpose, must miss R ------------------------

def test_nb_family_name() -> None:
    from lme4python.glmer import negative_binomial
    R, T = read_fixture(FX / "nmath"), facts(FX / "nmath")
    th = [float(t) for t in R["nb_family_theta"]]
    assert [negative_binomial(t).family for t in th] == T["nb_family_name"]
    # control: Python's round()/str is not R's format(round(theta, 4))
    assert [f"Negative Binomial({round(t, 4)})" for t in th] != T["nb_family_name"]


def _poisson_fit(name):
    from lme4python.glmer import glmer
    return glmer(CASES[name][0], load_data(FX / name), family="poisson")


def test_control_theta_ml_log_and_sum() -> None:
    """theta.ml: its log one ulp off changes epil's estimate; numpy's pairwise sum (not
    R's long double loop) changes its SE. (Track M1: under lme4 2.1-0's poisson start
    fit, numpy's SIMD log equals libm on every theta.ml input of epil, so the original
    `_vlog = np.log` control no longer moved a bit; libm stays R's, pitfall 115.)"""
    R = read_fixture(FX / "epil")
    g0 = _poisson_fit("epil")
    th = glmernb.est_theta(g0, limit=20, eps=1e-4)
    assert bits(float(th)) == bits(R["est_theta"]) and bits(th.SE) == bits(R["est_theta_SE"])
    orig_log, orig_sum = glmernb._vlog, glmernb._r_sum
    try:
        glmernb._vlog = lambda x: orig_log(x) * (1 + 2.0 ** -52)
        assert bits(float(glmernb.est_theta(g0, limit=20, eps=1e-4))) != bits(R["est_theta"])
        glmernb._vlog = orig_log
        glmernb._r_sum = lambda x: float(np.sum(np.asarray(x)))
        assert bits(glmernb.est_theta(g0, limit=20, eps=1e-4).SE) != bits(R["est_theta_SE"])
    finally:
        glmernb._vlog, glmernb._r_sum = orig_log, orig_sum


def test_control_optimize_final_call() -> None:
    """R's optimize() evaluates f(val) once more after Brent: without it the
    refit sequence is one short and the final fit is another one."""
    R = read_fixture(FX / "epil_nbcontrol")
    orig = glmernb.optimize

    def no_final(f, interval, tol):
        lo, up = float(min(interval)), float(max(interval))
        return {"minimum": glmernb.Brent_fmin(lo, up, lambda x: glmernb._fcn1(f, x), tol)}
    glmernb.optimize = no_final
    try:
        with recording() as rec, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(AssertionError, match="all.equal"):   # optTheta's stopifnot
                glmer_nb(EP, load_data(FX / "epil_nbcontrol"), **CASES["epil_nbcontrol"][1])
    finally:
        glmernb.optimize = orig
    assert bits(rec["nb_theta"]) == bits(R["nb_theta"][:-1])      # one refit short


def test_control_nb_control_optimizer() -> None:
    """nb.control reaches refit(): its last optimizer (bobyqa) replaces the fit's
    Nelder_Mead from the first refit on. Same model, other trace; both match R."""
    _, rec_nm, R_nm, _ = case("epil")
    _, rec_bq, R_bq, _ = case("epil_nbcontrol")
    assert bits(R_nm["trace_deviance"]) != bits(R_bq["trace_deviance"])
    assert bits(trace_arrays(rec_bq["trace"])[0]) == bits(R_bq["trace_deviance"])
    assert bits(trace_arrays(rec_nm["trace"])[0]) == bits(R_nm["trace_deviance"])


def test_control_initCtrl_theta_is_not_a_start() -> None:
    """R's initCtrl$theta does not skip the poisson fit + theta.ml: it re-enters
    glmer.nb. Starting from glmer(negative.binomial(2)) instead (what the help
    page suggests) is a different trace."""
    from lme4python.glmer import glmer, negative_binomial
    import math
    R = read_fixture(FX / "grouseticks_initCtrl")
    with recording() as rec, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g1 = glmer(GT, load_data(FX / "grouseticks_initCtrl"), family=negative_binomial(2.0))
        glmernb.optTheta(g1, interval=(math.log(2) - 3, math.log(2) + 3), tol=5e-5)
    assert len(rec["trace"]) != R["trace_deviance"].size


def test_control_factory_keeps_only_last_warnings() -> None:
    """Every bobyqa refit warns; optTheta's factory() re-issues only the last
    fit's warning once (R: one warning)."""
    m, rec, _, T = case("epil_nbcontrol")
    assert T["warnings"] == ["unused control arguments ignored"] == rec["warnings"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        glmernb.refitNB(m, 7.0, control=CASES["epil_nbcontrol"][1]["nb_control"])
    assert [str(x.message) for x in w] == ["unused control arguments ignored"]


def test_control_simulate_family() -> None:
    """simulate() draws rnbinom(mu, size = theta); the poisson draw from the same
    means is not R's."""
    from lme4python import rrng
    m, _, R, _ = case("epil")
    orig = rrng.rnbinom
    rrng.rnbinom = lambda n, size, mu: rrng.rpois(n, mu)
    try:
        s = simulate(m, nsim=2, seed=101)
    finally:
        rrng.rnbinom = orig
    assert bits(s.columns["sim_1"]) != bits(R["sim_sim_1"])


def test_predict_newdata_response_libm_exp() -> None:
    """predict(newdata, type = "response") goes through make.link("log")$linkinv:
    R's exp is libm's. numpy's SIMD exp differs in the last bit on ~5% of inputs
    (control: 11 of epil's 236 rows)."""
    m, _, R, _ = case("epil")
    d = load_data(FX / "epil")
    assert bits(predict(m, newdata=d, type="link")) == bits(R["predict_nd_link"])
    assert bits(predict(m, newdata=d, type="response")) == bits(R["predict_nd_resp"])
    eta = np.asarray(predict(m, newdata=d, type="link"))
    assert bits(np.maximum(np.exp(eta), 2.220446049250313e-16)) != bits(R["predict_nd_resp"])
