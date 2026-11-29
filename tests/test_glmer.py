"""Track Y2: glmer() end to end vs genuine R lme4 2.0-6 glmer() fits
(tests/fixtures/glmer_opt, written by tools/gen_fixture_glmer.R). Needs
`zig build` and PyPI nlopt==2.11.0.

The fixture records every devfun call (phase, par, deviance) of the genuine R
fit plus the construction arrays and final quantities. The raw data columns are
also dumped (numeric as f8, factors as 0-based codes + data_levels.txt), so the
test calls the real glmer(formula, data) rather than re-building core objects.
"""
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from fixtures_io import read_fixture
from lme4python import getME
from lme4python.glmer import GHrule, glmer
from lme4python.rformula import RFactor

FIX = Path(__file__).parent / "fixtures" / "glmer_opt"

CASES = {
    "cbpp_binomial_nAGQ0": ("cbind(incidence, size - incidence) ~ period + (1 | herd)",
                            dict(family="binomial", nAGQ=0), ()),
    "cbpp_binomial_nAGQ1": ("cbind(incidence, size - incidence) ~ period + (1 | herd)",
                            dict(family="binomial", nAGQ=1), ()),
    "cbpp_binomial_nAGQ2": ("cbind(incidence, size - incidence) ~ period + (1 | herd)",
                            dict(family="binomial", nAGQ=2), ()),
    "grouseticks_poisson_wt": ("TICKS ~ YEAR + (1 | BROOD)",
                               dict(family="poisson", nAGQ=1),
                               ("offset", "weights")),
}


def load_data(d: Path) -> dict:
    arrays = read_fixture(d)
    levels = {line.split("\t")[0]: line.split("\t")[1:]
              for line in (d / "data_levels.txt").read_text().splitlines()}
    data = {}
    for k, v in arrays.items():
        if not k.startswith("data_"):
            continue
        if k.endswith("_code"):
            name = k[5:-5]
            data[name] = RFactor(list(levels[name]), v.astype(np.int64))
        else:
            data[k[5:]] = v
    return data


def run(case):
    formula, kw, extra = CASES[case]
    d = FIX / case
    data = load_data(d)
    if "offset" in extra:
        kw["offset"] = np.log(data["HEIGHT"])
    if "weights" in extra:
        kw["weights"] = data["wts"]
    driver.TRACE = []
    try:
        m = glmer(formula, data, **kw)
        return read_fixture(d), m, driver.TRACE
    finally:
        driver.TRACE = None


def bits(v) -> bytes:
    return np.asarray(v, dtype="<f8").tobytes()


# R's generator phase codes (tools/gen_fixture_glmer.R): 0=pre 1=opt1 2=opt2
# 3=deriv 4=reset 5=bound. Our inner phase names carry the stage in the trace's
# nAGQ field: "optimizer" is opt1 for the nAGQ=0 stage and opt2 otherwise.
PHASE_CODE = {"derivs": 3, "reset": 4}


def phase_code(phase, nagq) -> int:
    return PHASE_CODE.get(phase, 1 if nagq == 0 else 2)


def first_trace_diff(trace, R):
    """Index of the first call differing from R's (phase, par, deviance bits),
    else None. R stores the per-call par lengths (trace_npar), since a plain
    matrix would recycle."""
    rpar, rlen, dev, ph = R["trace_par"], R["trace_npar"], R["trace_deviance"], R["trace_phase"]
    off = 0
    for k in range(max(len(trace), len(rlen))):
        if k >= len(trace) or k >= len(rlen):
            return k
        want = rpar[off:off + int(rlen[k])]
        off += int(rlen[k])
        phase, par, val, nagq = trace[k]
        if (phase_code(phase, nagq) != int(ph[k]) or bits(par) != bits(want)
                or bits(val) != bits(dev[k])):
            return k
    return None


def describe(trace, k, R) -> str:
    if trace is None or k >= len(trace):
        return f"first differing devfun call #{k}: ours <none>"
    rlen = R["trace_npar"]
    phase, par, val, nagq = trace[k]
    return (f"first differing devfun call #{k}: ours phase={phase_code(phase, nagq)} "
            f"par={par} dev={val!r} | R phase={int(R['trace_phase'][k])} "
            f"npar={int(rlen[k])} dev={R['trace_deviance'][k]!r}")


@pytest.mark.parametrize("case", CASES)
def test_devfun_trace_bitwise_equal_to_R(case) -> None:
    R, m, trace = run(case)
    k = first_trace_diff(trace, R)
    print(f"{case}: calls ours {len(trace)}, R {len(R['trace_deviance'])}")
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("case", CASES)
def test_lmermod_bitwise_vs_R_fit(case) -> None:
    R, m, _ = run(case)
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"])
    assert bits(getME(m, "beta")) == bits(R["beta"])
    assert bits(m.pp.u(1.0)) == bits(R["u"])
    assert bits([m.logLik]) == bits(R["logLik"])
    assert bits([m.deviance]) == bits(R["deviance"])
    assert bits([m.sigma]) == bits(R["sigma"])
    assert bits([m.resp.resDev()]) == bits(R["resDev"])
    assert int(m.devcomp.dims["nAGQ"]) == int(R["nAGQ"].ravel()[0])
    assert m.devcomp.dims["GLMM"] == 1
    assert m.devcomp.dims["useSc"] == (0 if R["family_link_code"][0] in (1, 2) else 1)


@pytest.mark.parametrize("case", CASES)
def test_optinfo_as_R(case) -> None:
    R, m, _ = run(case)
    assert m.optinfo.feval == int(R["optinfo_feval"].ravel()[0])
    assert bits(m.optinfo.val) == bits(R["optinfo_val"])
    facts = dict(line.split("\t", 1)
                 for line in (FIX / case / "facts.txt").read_text().splitlines())
    assert m.optinfo.optimizer == facts["optimizer2"]
    assert m.optinfo.message == facts["optinfo_message"]


@pytest.mark.parametrize("case", CASES)
def test_family_link_as_R(case) -> None:
    R, m, _ = run(case)
    fam = m.family
    if case.startswith("grouseticks"):
        assert (fam.family, fam.link) == ("poisson", "log")
    else:
        assert (fam.family, fam.link) == ("binomial", "logit")


def test_ghrule_orders_1_to_20_match_fixture() -> None:
    """GHrule(ord) is R's GQdk/GQN nodes, weights and log-density normalizer."""
    d = read_fixture(Path(__file__).parent / "fixtures" / "glmer_ghrule")
    for o in range(1, 21):
        a = GHrule(o)
        assert bits(a[:, 0]) == bits(d[f"gq{o}_z"])
        assert bits(a[:, 1]) == bits(d[f"gq{o}_w"])
        assert bits(a[:, 2]) == bits(d[f"gq{o}_ldnorm"])


def test_unsupported_family_and_link_raise() -> None:
    data = load_data(FIX / "cbpp_binomial_nAGQ1")
    formula = CASES["cbpp_binomial_nAGQ1"][0]
    with pytest.raises(NotImplementedError, match="family 'foo' not supported"):
        glmer(formula, data, family="foo", nAGQ=1)
    with pytest.raises(ValueError, match="invalid link 'probit' for family 'poisson'"):
        glmer(formula, data, family=["poisson", "probit"], nAGQ=1)
    with pytest.raises(ValueError, match="quasi"):
        glmer(formula, data, family="quasi", nAGQ=1)


def test_gaussian_redirects_to_lmer() -> None:
    formula = "TICKS ~ YEAR + (1 | BROOD)"
    data = load_data(FIX / "grouseticks_poisson_wt")
    data["TICKS"] = data["TICKS"].astype(float)
    with pytest.warns(UserWarning, match="shortcut to lmer"):
        m = glmer(formula, data, family="gaussian", nAGQ=1)
    assert m.GLMM is False
    assert m.REML is True


def test_gaussian_matches_lmer_bitwise() -> None:
    """family=gaussian (identity) is R's shortcut to lmer(); no glmer fit runs."""
    from lme4python import lmer
    from test_glue_sleepstudy import load_sleepstudy
    data = dict(load_sleepstudy())
    formula = "Reaction ~ Days + (Days|Subject)"
    with pytest.warns(UserWarning, match="shortcut to lmer"):
        g = glmer(formula, data, family="gaussian", nAGQ=1)
    l = lmer(formula, data)
    assert bits(list(g.fixef.values())) == bits(list(l.fixef.values()))
    assert bits(g.theta) == bits(l.theta)
    assert bits([g.logLik]) == bits([l.logLik])


def test_control_sensitivity() -> None:
    """Control: perturbing the response changes every quantity, so the bitwise
    test can fail (cf. test_lmer_sleepstudy's control tests)."""
    R, m, _ = run("cbpp_binomial_nAGQ1")
    formula, kw, extra = CASES["cbpp_binomial_nAGQ1"]
    data = load_data(FIX / "cbpp_binomial_nAGQ1")
    data["incidence"] = data["incidence"] + 1
    m2 = glmer(formula, data, **kw)
    assert bits(list(m2.fixef.values())) != bits(R["fixef"])


def test_wrong_optimizer_breaks_trace() -> None:
    """Control: the stage-1 optimizer is part of the recorded call sequence."""
    from lme4python import glmerControl
    R = read_fixture(FIX / "cbpp_binomial_nAGQ1")
    data = load_data(FIX / "cbpp_binomial_nAGQ1")
    driver.TRACE = []
    try:
        glmer(CASES["cbpp_binomial_nAGQ1"][0], data, family="binomial", nAGQ=1,
              control=glmerControl(optimizer=("Nelder_Mead", "Nelder_Mead")))
        trace = driver.TRACE
    finally:
        driver.TRACE = None
    assert first_trace_diff(trace, R) is not None


def test_wrong_nAGQ_breaks_trace() -> None:
    """Control: the nAGQ=0 trace is not the nAGQ=1 trace."""
    R = read_fixture(FIX / "cbpp_binomial_nAGQ1")
    data = load_data(FIX / "cbpp_binomial_nAGQ1")
    driver.TRACE = []
    try:
        glmer(CASES["cbpp_binomial_nAGQ1"][0], data, family="binomial", nAGQ=0)
        trace = driver.TRACE
    finally:
        driver.TRACE = None
    assert first_trace_diff(trace, R) is not None