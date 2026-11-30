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
    if name == "cbpp_nAGQ2":
        return glmer(CBPP, cbpp(), family="binomial", nAGQ=2)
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


FITS = ["cbpp_nAGQ1", "cbpp_nAGQ0", "cbpp_nAGQ2", "cbpp_weights", "grouseticks", "epil_nb"]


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


# ---- conditions in R's order: "W: <warning>", "M: <message>\n" --------------------------

class _Conds(logging.Handler):
    def __init__(self, out):
        super().__init__()
        self.out = out

    def emit(self, record):
        self.out.append("M: " + record.getMessage() + "\n")


def run_conds(f):
    """(value, conditions, error message): f() with lme4python's logger messages and
    warnings recorded in one list, in the order they happen (as R's handlers)."""
    out: list[str] = []
    lg = logging.getLogger("lme4python")
    old = lg.handlers[:]
    lg.handlers = [_Conds(out)]
    val = err = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = lambda msg, *a, **k: out.append(f"W: {msg}")
            try:
                val = f()
            except NotImplementedError:
                raise
            except Exception as e:
                err = str(e)
    finally:
        lg.handlers = old
    return val, out, err


def check_capt(pre: str, T, conds, err) -> None:
    assert conds == T[pre + "_conditions"]
    assert ([err] if err is not None else []) == T[pre + "_error"]


def check_ci(ci, R, T, nm) -> None:
    assert ci.rownames == T[nm + "_rownames"]
    assert ci.colnames == T[nm + "_colnames"]
    assert nan_bits(ci.values.ravel(order="F")) == nan_bits(R[nm].ravel(order="F")), \
        f"{nm}: {ci.values} vs {R[nm]}"


# ---- bootMer ----------------------------------------------------------------------------

def FUN0(x):
    """R: c(fixef(x), getME(x, "theta"))."""
    return {**x.fixef, **getME(x, "theta")}


BOOTS = {   # (case, prefix) -> bootMer arguments
    ("cbpp_nAGQ1", "boot"): dict(nsim=20, seed=101),
    ("cbpp_nAGQ1", "bootu"): dict(nsim=5, seed=102, use_u=True),
    ("grouseticks", "boot"): dict(nsim=20, seed=101),
    ("cbpp_nAGQ0", "boot"): dict(nsim=10, seed=101),
    ("cbpp_nAGQ2", "boot"): dict(nsim=3, seed=101),
    ("cbpp_weights", "boot"): dict(nsim=5, seed=101, use_u=True),
    ("epil_nb", "boot"): dict(nsim=5, seed=101),
}


@lru_cache(maxsize=None)
def boot(name: str, pre: str):
    from lme4python.bootmer import bootMer
    m, R, T = case(name)
    return run_conds(lambda: bootMer(m, FUN0, **BOOTS[name, pre]))


@pytest.mark.parametrize("name,pre", BOOTS)
def test_bootmer(name, pre):
    m, R, T = case(name)
    bb, conds, err = boot(name, pre)
    check_capt(pre, T, conds, err)
    assert bb.R == int(T[pre + "_nsim"][0])
    assert bb.names == T[pre + "_names"]
    assert nan_bits(bb.t0) == nan_bits(R[pre + "_t0"])
    assert nan_bits(bb.t.ravel(order="F")) == nan_bits(R[pre + "_t"].ravel(order="F"))
    assert np.array_equal(bb.seed, R[pre + "_seed"])
    assert [float(v) for v in T[pre + "_mle_beta"]] == bb.mle["beta"].tolist()
    assert [float(v) for v in T[pre + "_mle_theta"]] == bb.mle["theta"].tolist()
    assert "sigma" not in bb.mle                     # R: only for isLMM(x)
    for ty in ("message", "warning", "error"):
        tab = bb.boot_all_msgs[ty]
        assert list(tab) == T[f"{pre}_msgs_{ty}"]
        assert [str(v) for v in tab.values()] == T[f"{pre}_counts_{ty}"]


@pytest.mark.parametrize("name,pre", BOOTS)
def test_confint_bootmer(name, pre):
    from lme4python.bootmer import confint_bootMer
    m, R, T = case(name)
    bb, _, _ = boot(name, pre)
    for ty in ("perc", "norm", "basic"):
        nm = f"{pre}_ci_{ty}"
        ci, conds, err = run_conds(lambda: confint_bootMer(bb, type=ty))
        assert err is None and conds == T[nm + "_conditions"]
        check_ci(ci, R, T, nm)


# ---- R's rpois (mu >= 10) and var(), which bootMer's replicates and CIs go through --------

def _rpois_diffs() -> int:
    from lme4python import rrng
    R = read_fixture(FX / "rng_var")
    rrng.set_seed(11)
    return int(np.sum(rrng.rpois(len(R["rpois_mu"]), R["rpois_mu"]) != R["rpois"]))


def test_rpois_bitwise():
    assert _rpois_diffs() == 0


def test_rpois_control(monkeypatch):
    """Control: Step Q with u = 0 (the pre-Z1 port) leaves R's path."""
    from lme4python import rrng
    orig = rrng._rpois_step_f

    def step_f(s, mu, pois, kflag, E, u, fact, coef):
        return orig(s, mu, pois, kflag, E, 0.0 if kflag == 0 else u, fact, coef)
    monkeypatch.setattr(rrng, "_rpois_step_f", step_f)
    assert _rpois_diffs() > 0


def _var_diffs(var) -> int:
    R = read_fixture(FX / "rng_var")
    ends = np.cumsum(R["var_n"])
    xs = np.split(R["var_x"], ends[:-1])
    return sum(bits([var(x)]) != bits([v]) for x, v in zip(xs, R["var"]))


def test_var_bitwise():
    from lme4python.driver import _r_var
    assert _var_diffs(_r_var) == 0


def test_var_control():
    """Control: deviations from the mean in double (the pre-Z1 port) differ somewhere."""
    from lme4python.driver import _LD, _r_mean

    def var_double(x):
        xm = np.float64(_r_mean(x))             # same two-pass mean
        s = _LD(0)
        for v in x:
            d = v - xm
            s += _LD(d) * d
        return float(s / (len(x) - 1))
    assert _var_diffs(var_double) > 0


# ---- confint(m, method = "boot") -------------------------------------------------------

CI_BOOT = [("cbpp_nAGQ1", t) for t in ("perc", "basic", "norm")] + \
    [("grouseticks", t) for t in ("perc", "basic", "norm")] + [("cbpp_nAGQ0", "perc")]


@pytest.mark.parametrize("name,ty", CI_BOOT)
def test_confint_method_boot(name, ty):
    """confint(m, method = "boot", nsim = 10, seed = 202, boot.type): R's bootFun for a
    GLMM (no sigma: hasNoScale), message + boot.ci warnings in R's order."""
    from lme4python import confint
    m, R, T = case(name)
    pre = f"ci_boot_{ty}"
    ci, conds, err = run_conds(lambda: confint(m, method="boot", nsim=10, seed=202, boot_type=ty))
    check_capt(pre, T, conds, err)
    check_ci(ci, R, T, pre)


# ---- profile() / confint(method = "profile") ----------------------------------------------

PROFS = {   # (case, prefix) -> profile arguments
    ("cbpp_nAGQ1", "prof"): {},
    ("cbpp_nAGQ1", "prof_beta"): dict(which="beta_", alphamax=0.05, maxpts=8),
    ("cbpp_nAGQ1", "prof_theta"): dict(which="theta_", delta=0.3),
    ("cbpp_nAGQ1", "prof_names"): dict(which=["period3", ".sig01"]),
    ("grouseticks", "prof"): {},
    ("cbpp_nAGQ2", "prof"): dict(which=[".sig01", "period4"]),
    ("epil_nb", "prof"): dict(which="theta_"),
}


@lru_cache(maxsize=None)
def prof(name: str, pre: str):
    from lme4python import profile
    m, R, T = case(name)
    return run_conds(lambda: profile(m, **PROFS[name, pre]))


def check_profile(pr, R, T, pre) -> None:
    cols = T[pre + "_colnames"]
    assert list(pr.columns) == cols
    got = np.column_stack([pr.columns[c] for c in cols])
    assert got.shape == R[pre].shape, (got.shape, R[pre].shape)
    k = np.where(~np.all(got.view(np.int64) == R[pre].view(np.int64), axis=1))[0]
    assert k.size == 0, f"{pre}: first differing row {k[0]}: {got[k[0]]} vs {R[pre][k[0]]}"
    assert pr.par == T[pre + "_par"]
    assert nan_bits(pr.lower) == nan_bits([float(v) for v in T[pre + "_lower"]])
    assert nan_bits(pr.upper) == nan_bits([float(v) for v in T[pre + "_upper"]])
    assert list(pr.forward) == T[pre + "_spline_names"]


@pytest.mark.parametrize("name,pre", PROFS)
def test_profile_table(name, pre):
    from lme4python import confint_profile
    m, R, T = case(name)
    pr, conds, err = prof(name, pre)
    check_capt(pre, T, conds, err)
    check_profile(pr, R, T, pre)
    check_ci(confint_profile(pr), R, T, pre + "_ci")


CI_PROF = [("cbpp_nAGQ1", "ci_prof_m", {}), ("cbpp_nAGQ1", "ci_prof_parm", dict(parm="beta_", level=0.9)),
           ("grouseticks", "ci_prof_m", {})]


@pytest.mark.parametrize("name,pre,kw", CI_PROF)
def test_confint_method_profile(name, pre, kw):
    from lme4python import confint
    m, R, T = case(name)
    ci, conds, err = run_conds(lambda: confint(m, **kw))
    check_capt(pre, T, conds, err)
    check_ci(ci, R, T, pre)


ERRS = [("cbpp_nAGQ0", "prof", "profile"), ("cbpp_nAGQ0", "ci_prof_m", "confint"),
        ("sleep_gamma", "prof", "profile")]


@pytest.mark.parametrize("name,pre,fn", ERRS)
def test_profile_errors(name, pre, fn, capfd):
    """R's errors: nAGQ = 0 -- devfun2 calls the theta-only devfun with (theta, beta)
    (C++ prints "(5!=1)", then "theta size mismatch"); a GLMM with a scale parameter."""
    import lme4python
    m, R, T = case(name)
    capfd.readouterr()
    _, conds, err = run_conds(lambda: getattr(lme4python, fn)(m))
    out = capfd.readouterr().out
    check_capt(pre, T, conds, err)
    assert out.splitlines() == T[pre + "_output"]


@pytest.mark.parametrize("name", ["cbpp_nAGQ1", "cbpp_nAGQ0"])
def test_getME_devfun(name):
    """getME(m, "devfun") for a GLMM: R's fresh mkGlmerDevfun (PIRLS from mustart at the
    fitted theta; nAGQ = 0: theta only), two consecutive calls (state carries over)."""
    m, R, T = case(name)
    d = getME(m, "devfun")
    par = np.asarray(m.optinfo.val, dtype=np.float64)
    assert bits(par) == bits(R["devfun_par"])
    assert bits([d(par), d(1.1 * par)]) == bits(R["devfun_val"])


# ---- controls: each mechanism's check can fail ----------------------------------------------

def test_control_refit_two_column():
    """Control: the binomial matrix response as plain proportions (weights 1) is not R's refit."""
    m, R, T = case("cbpp_nAGQ1")
    y = R["refit_sim"]
    r = refit(m, y[:, 0] / (y[:, 0] + y[:, 1]))
    assert bits(r.theta) != bits(R["refit_theta"])


def test_control_bootmer_call_control():
    """Control: bootMer passing glmerControl() (what glmer stored in m.call before Z1) makes
    refit take the fit's optimizer control: the nAGQ = 0 replicates leave R's."""
    from lme4python.bootmer import bootMer
    from lme4python.driver import glmerControl
    m, R, T = case("cbpp_nAGQ0")
    m2 = __import__("copy").copy(m)
    m2.call = {**m.call, "control": glmerControl()}
    bb, _, _ = run_conds(lambda: bootMer(m2, FUN0, nsim=10, seed=101))
    assert bits(bb.t.ravel(order="F")) != bits(R["boot_t"].ravel(order="F"))


def test_control_confint_norm_var(monkeypatch):
    """Control: boot.ci's var() with double deviations gives another 'norm' interval."""
    from lme4python import bootmer
    from lme4python.bootmer import confint_bootMer
    from lme4python.driver import _LD, _r_mean

    def var_double(x):
        xm = np.float64(_r_mean(x))
        s = _LD(0)
        for v in x:
            d = v - xm
            s += _LD(d) * d
        return float(s / (len(x) - 1))
    m, R, T = case("epil_nb")
    bb, _, _ = boot("epil_nb", "boot")
    monkeypatch.setattr(bootmer, "_r_var", var_double)
    ci = confint_bootMer(bb, type="norm")
    assert nan_bits(ci.values.ravel(order="F")) != nan_bits(R["boot_ci_norm"].ravel(order="F"))


def test_control_profile_devfun_start(monkeypatch):
    """Control: a devfun2 whose PIRLS starts at the initial theta (not the fit's, as R's
    getME(m, "devfun")) gives another profile."""
    import dataclasses
    from lme4python import profile, profiling
    from lme4python.driver import glmerControl
    from lme4python.glmer import mkGlmerDevfun

    def devfun_theta0(mm):
        ctrl = dataclasses.replace(glmerControl(), tol_pwrss=mm.devcomp.cmp["tolPwrss"])
        return mkGlmerDevfun(mm.lf, mm.family, int(mm.devcomp.dims["nAGQ"]), ctrl)
    m, R, T = case("cbpp_nAGQ1")
    monkeypatch.setattr(profiling, "glmer_devfun", devfun_theta0)
    pr = profile(m, which="theta_", delta=0.3)
    got = np.column_stack([pr.columns[c] for c in T["prof_theta_colnames"]])
    assert got.shape != R["prof_theta"].shape or bits(got) != bits(R["prof_theta"])


@lru_cache(maxsize=None)
def _theta_prof():
    from lme4python import profile
    return profile(case("cbpp_nAGQ1")[0], which="theta_")


@pytest.mark.parametrize("tr", ["var", "log"])
def test_variance_log_prof(tr):
    """varianceProf / logProf of a GLMM profile (theta_): table, splines' names, confint."""
    from lme4python import confint_profile, logProf, varianceProf
    m, R, T = case("cbpp_nAGQ1")
    pr = _theta_prof()
    q, conds, err = run_conds(lambda: (varianceProf if tr == "var" else logProf)(pr))
    pre = f"{tr}_prof"
    check_capt(pre, T, conds, err)
    check_profile(q, R, T, pre)
    check_ci(confint_profile(q), R, T, pre + "_ci")
