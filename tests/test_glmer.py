"""Track Y2: glmer() end to end vs genuine R lme4 2.0-6 glmer() fits
(tests/fixtures/glmer_opt, written by tools/gen_fixture_glmer.R). Needs
`zig build` and PyPI nlopt==2.11.0.

The fixture records every devfun call (phase, par, deviance) of the genuine R
fit plus the construction arrays and final quantities. The raw data columns are
also dumped (numeric as f8, factors as 0-based codes + data_levels.txt), so the
test calls the real glmer(formula, data) rather than re-building core objects.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from fixtures_io import read_fixture
from lme4python import getME, vcov
from lme4python.glmer import GHrule, glmer
from lme4python.rformula import RFactor

FIX = Path(__file__).parent / "fixtures" / "glmer_opt"

_SS = "Reaction ~ Days + (Days | Subject)"
_SS1 = "Reaction ~ Days + (1 | Subject)"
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
    # lme4 2.1-0 (Track M1): free-dispersion families, glmerControl's dispersion options
    "sleepstudy_gamma_moment": (_SS, dict(family="Gamma", nAGQ=1), ()),
    "sleepstudy_gamma_oldbuggy": (_SS, dict(family="Gamma", nAGQ=1,
                                             control=("disp_method", "old/buggy")), ()),
    "sleepstudy_gamma_nodof": (_SS, dict(family="Gamma", nAGQ=1,
                                          control=("disp_dof_correction", False)), ()),
    "sleepstudy_gamma_maxphi2": (_SS, dict(family="Gamma", nAGQ=1,
                                            control=("maxPhiIter", 2)), ()),
    "sleepstudy_gamma_nAGQ5": (_SS1, dict(family="Gamma", nAGQ=5), ()),
    "sleepstudy_gaussian_log": (_SS1, dict(family=["gaussian", "log"], nAGQ=1), ()),
    "sleepstudy_invgauss_log": (_SS1, dict(family=["inverse.gaussian", "log"], nAGQ=1), ()),
    # 11 parameters: glmerControl's check.conv.nparmax is 20 (lmerControl's 10)
    "grouseticks_npar11": ("TICKS ~ YEAR * (cHEIGHT + I(cHEIGHT^2)) + (1 | BROOD) + (1 | LOCATION)",
                           dict(family="poisson", nAGQ=1), ()),
    # lme4 2.1-0: ar1() at zero variance -> rho NA + warning (stage 1 only; and final)
    "ar1_zero_stage1": ("yb ~ t + ar1(0 + ft | g, hom = TRUE)", dict(family="binomial", nAGQ=1), ()),
    "ar1_zero_final": ("yb ~ t + ar1(0 + ft | g, hom = TRUE)", dict(family="binomial", nAGQ=1), ()),
    "cs_zero_grouseticks": ("TICKS ~ YEAR + cs(1 + cHEIGHT | BROOD)", dict(family="poisson", nAGQ=1), ()),
    # vcov from the Hessian: drops getParLength (2) rows, not length(theta) (7)
    "cbpp_cs_hom": ("cbind(incidence, size - incidence) ~ period + cs(0 + period | herd, hom = TRUE)",
                    dict(family="binomial", nAGQ=1), ()),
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
    kw = dict(kw)
    if "control" in kw:
        kw["control"] = driver.glmerControl(**dict([kw["control"]]))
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


@lru_cache(maxsize=None)
def run_cached(case):
    """run(case) once per session (the Gamma fits take seconds), with its warnings; the
    controls call run() directly (they monkeypatch)."""
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        R, m, trace = run(case)
    return R, m, trace, w


def bits(v) -> bytes:
    return np.asarray(v, dtype="<f8").tobytes()


# R's generator phase codes (tools/gen_fixture_glmer.R): 0=pre 1=opt1 2=opt2
# 3=deriv 4=reset 5=bound. Our inner phase names carry the stage in the trace's
# nAGQ field: "optimizer" is opt1 for the nAGQ=0 stage and opt2 otherwise.
PHASE_CODE = {"derivs": 3, "reset": 4, "check_boundary": 5}   # 5: first hit by Track M1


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
    R, m, trace, _ = run_cached(case)
    k = first_trace_diff(trace, R)
    print(f"{case}: calls ours {len(trace)}, R {len(R['trace_deviance'])}")
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("case", CASES)
def test_lmermod_bitwise_vs_R_fit(case) -> None:
    R, m, _, _ = run_cached(case)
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
    # lme4 2.1-0: dims (+ dispProfile, maxPhiIter, qEff; integer, NA), resp$phi(), vcov
    facts = dict(line.split("\t", 1) for line in (FIX / case / "facts.txt").read_text().splitlines())
    assert list(m.devcomp.dims) == facts["devcomp_dims_names"].split("\t")
    na = lambda v: [None if x != x else float(x) for x in v]   # R's NA_real_ vs our nan
    assert na(m.devcomp.dims.values()) == na(R["devcomp_dims"])
    assert bits([m.resp.ptr.phi()]) == bits(R["phi"])
    assert bits(vcov(m).ravel(order="F")) == bits(R["vcov"].ravel(order="F"))


@pytest.mark.parametrize("case", CASES)
def test_optinfo_as_R(case) -> None:
    R, m, _, _ = run_cached(case)
    assert m.optinfo.feval == int(R["optinfo_feval"].ravel()[0])
    assert bits(m.optinfo.val) == bits(R["optinfo_val"])
    facts = dict(line.split("\t", 1)
                 for line in (FIX / case / "facts.txt").read_text().splitlines())
    assert m.optinfo.optimizer == facts["optimizer2"]
    assert m.optinfo.message == facts["optinfo_message"]


@pytest.mark.parametrize("case", CASES)
def test_family_link_as_R(case) -> None:
    R, m, _, _ = run_cached(case)
    fam = m.family
    if case.startswith("grouseticks"):   # (npar11: no prior weights or offset)
        assert (fam.family, fam.link) == ("poisson", "log")
    elif case.startswith(("sleepstudy", "ar1", "cs_", "cbpp_cs")):
        assert (fam.family, fam.link) == tuple(
            line.split("\t")[1] for line in (FIX / case / "facts.txt").read_text().splitlines()[:2])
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

def test_control_gamma_dispersion_settings(monkeypatch) -> None:
    """Controls (Track M1): the moment case's trace moves with disp_method="old/buggy",
    with qEff one below R's rank (36), and with maxPhiIter 99 (the loop's cap matters)."""
    import sys
    G = sys.modules["lme4python.glmer"]       # the function glmer shadows it (pitfall 22)
    case = "sleepstudy_gamma_moment"
    formula, kw, _ = CASES[case]
    d = FIX / case
    R, data = read_fixture(d), load_data(d)

    def trace_diff(**over):
        driver.TRACE = []
        try:
            glmer(formula, data, **{**kw, **over})
            return first_trace_diff(driver.TRACE, R)
        finally:
            driver.TRACE = None
    assert trace_diff() is None
    assert trace_diff(control=driver.glmerControl(disp_method="old/buggy")) == 0
    assert trace_diff(control=driver.glmerControl(maxPhiIter=99)) is not None
    orig = G.computeQEff
    monkeypatch.setattr(G, "computeQEff", lambda *a: orig(*a) - 1)
    assert trace_diff() == 0


def test_glmerControl_options_as_R() -> None:
    """lme4 2.1-0 glmerControl(): defaults and R's errors (glmer_opt/glmerControl.txt)."""
    F = dict(line.split("\t", 1) for line in (FIX / "glmerControl.txt").read_text().splitlines())
    c = driver.glmerControl()
    assert c.disp_method == F["default_disp_method"]
    assert f"{c.maxPhiIter}\tinteger" == F["default_maxPhiIter"] and type(c.maxPhiIter) is int
    assert str(c.disp_dof_correction).upper() == F["default_disp_dof_correction"]
    assert c.check_conv_nparmax == float(F["default_check.conv.nparmax"])
    for kw, key in ((dict(disp_method="x"), "error_disp_method"),
                    (dict(maxPhiIter=0), "error_maxPhiIter_0"),
                    (dict(maxPhiIter=[1, 2]), "error_maxPhiIter_len2"),
                    (dict(disp_dof_correction=None), "error_dof_NA")):
        with pytest.raises(ValueError) as e:
            driver.glmerControl(**kw)
        assert str(e.value) == F[key]


@pytest.mark.parametrize("case", CASES)
def test_warnings_as_R(case) -> None:
    """The fit's R warnings, in order (facts `warnings`; R joins a checkConv list with ;)."""
    *_, w = run_cached(case)
    F = dict(line.split("\t", 1) for line in (FIX / case / "facts.txt").read_text().splitlines())
    want = [x.replace("\\n", "\n") for x in F["warnings"].split("\t") if x]
    got = [str(x.message) for x in w if x.category is UserWarning]
    assert ";".join(got) == ";".join(want)


def test_control_ar1_zero_2_0_6_error(monkeypatch) -> None:
    """Control: 2.0-6's fallback (an error at zero variance) stops the ar1_zero_stage1 fit;
    2.0-6's updateStart (stage 2 from mkPar(theta): rho NA) starts stage 2 at rho = NA (fails)."""
    import sys
    import lme4python.modular as modular
    G = sys.modules["lme4python.glmer"]
    orig = modular._rhoFallback

    def fallback_2_0_6(L, ar1=False):
        d, rho = orig(L, ar1)
        if rho != rho:
            raise ValueError("'rho' is not identifiable as there is no pair of nonzero "
                             "standard deviations")
        return d, rho
    monkeypatch.setattr(modular, "_rhoFallback", fallback_2_0_6)
    with pytest.raises(ValueError, match="'rho' is not identifiable"):
        run("ar1_zero_stage1")
    monkeypatch.setattr(modular, "_rhoFallback", orig)
    monkeypatch.setattr(G, "_updateStart", lambda start, par: None)
    with pytest.raises(ValueError, match=r"^all\(x0 >= lower\) is not TRUE$"):
        run("ar1_zero_stage1")                    # stage 2 would start at rho = NA


def test_control_vcov_getParLength(monkeypatch) -> None:
    """Control: 2.0-6's length(theta) (7 > nrow(Hessian) = 6) drops the Hessian: R 2.1-0's
    vcov of cbpp_cs_hom (getParLength = 2) is not reproduced."""
    from lme4python import inference
    R, m, _, _ = run_cached("cbpp_cs_hom")
    assert bits(vcov(m).ravel(order="F")) == bits(R["vcov"].ravel(order="F"))
    monkeypatch.setattr(inference, "_npar", lambda mm: len(mm.theta))
    assert bits(vcov(m).ravel(order="F")) != bits(R["vcov"].ravel(order="F"))
