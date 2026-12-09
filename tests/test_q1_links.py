"""Track Q1 (DESIGN D42, E10 = A): glmer links lme4 evaluates through R closures
(cloglog's linkfun; sqrt and 1/mu^2 entirely) now run through the C core's family
callbacks, with the closures ported from R 4.5.3 (`glmer.LINK_CLOSURES`,
`glmer.DIST_CLOSURES`).

Evidence:
- the closures on dense grids vs R's own closures, in Python and through the C entry
  points (tests/fixtures/q1/links, tools/gen_fixture_q1_links.R);
- genuine R glmer() fits (tests/fixtures/q1/<case>, tools/gen_fixture_q1.R): every devfun
  call, the fit, summary/print text, R's warnings, PIRLS step-halving counts; R's errors.
"""
from __future__ import annotations

import hashlib
import logging
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
import lme4python.inference as inf
from fixtures_io import read_fixture
from lme4python import fitted, getME, ranef, residuals, vcov
from lme4python._capi import glmFamilyPtr
from lme4python.glmer import glmer
from test_glmer import describe, first_trace_diff, load_data

G = sys.modules["lme4python.glmer"]       # `lme4python.glmer` is the function (pitfall 22)

FX = Path(__file__).parent / "fixtures" / "q1"
LINKS = {"cloglog": "cloglog", "sqrt": "sqrt", "invsq": "1/mu^2"}
FAMS = {"binomial": "binomial", "poisson": "poisson", "invgauss": "inverse.gaussian"}
CBPP = "cbind(incidence, size - incidence) ~ period + (1 | herd)"


def bits(v) -> bytes:
    return np.asarray(v, dtype="<f8").tobytes()


def ndiff(got, want) -> int:
    """Number of entries whose bits differ (NaN payloads included)."""
    g, w = np.asarray(got, "<f8"), np.asarray(want, "<f8")
    assert g.shape == w.shape
    return int((g.view("<u8") != w.view("<u8")).sum())


@lru_cache(maxsize=None)
def grid():
    return read_fixture(FX / "links")


# ---- 1. the five closures on grids (acceptance 2) ---------------------------------------

@pytest.mark.parametrize("stem", LINKS)
@pytest.mark.parametrize("op,arg", [("linkfun", "mu"), ("linkinv", "eta"), ("mu_eta", "eta")])
def test_link_closure_grid_bitwise(stem, op, arg) -> None:
    R = grid()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")          # R's "NaNs produced" off-domain (muffled in R too)
        got = G.LINK_CLOSURES[LINKS[stem]][op](R[f"{stem}_{arg}"])
    assert ndiff(got, R[f"{stem}_{op}"]) == 0
    assert {str(x.message) for x in w} <= {"NaNs produced"}     # no numpy warnings (pitfall 79)


@pytest.mark.parametrize("stem", FAMS)
def test_dist_closure_grid_bitwise(stem) -> None:
    R, D = grid(), G.DIST_CLOSURES[FAMS[stem]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ndiff(D["variance"](R[f"{stem}_mu"]), R[f"{stem}_variance"]) == 0
    assert ndiff(D["dev_resids"](R[f"{stem}_y"], R[f"{stem}_dmu"], R[f"{stem}_wt"]),
                 R[f"{stem}_dev_resids"]) == 0


@pytest.mark.parametrize("stem", LINKS)
def test_link_callbacks_through_C_bitwise(stem) -> None:
    """The core's glmFamily_link/linkInv/muEta reach the callbacks (sqrt, 1/mu^2: all three;
    cloglog: linkfun only -- its linkinv/mu.eta are lme4's C++ class, as in R)."""
    R = grid()
    fam = {"cloglog": "binomial", "sqrt": "poisson", "invsq": "inverse.gaussian"}[stem]
    f = glmFamilyPtr(fam, LINKS[stem])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ndiff(f.linkFun(R[f"{stem}_mu"]), R[f"{stem}_linkfun"]) == 0
        if stem != "cloglog":
            assert ndiff(f.linkInv(R[f"{stem}_eta"]), R[f"{stem}_linkinv"]) == 0
            assert ndiff(f.muEta(R[f"{stem}_eta"]), R[f"{stem}_mu_eta"]) == 0


@pytest.mark.parametrize("stem", FAMS)
def test_dist_callbacks_through_C_bitwise(stem) -> None:
    """variance / dev.resids callbacks: a family with no C++ class (R: any family list)
    reaches them; the native families keep their C++ methods."""
    R, D = grid(), G.DIST_CLOSURES[FAMS[stem]]
    f = glmFamilyPtr("user", "sqrt", closures={**D, **G.LINK_CLOSURES["sqrt"]})
    assert ndiff(f.variance(R[f"{stem}_mu"]), R[f"{stem}_variance"]) == 0
    assert ndiff(f.devResid(R[f"{stem}_y"], R[f"{stem}_dmu"], R[f"{stem}_wt"]),
                 R[f"{stem}_dev_resids"]) == 0


def test_grid_control_catches_variants() -> None:
    """Control: algebraically equal forms R does not use differ from R on the grid."""
    R = grid()
    e, mu = R["invsq_eta"], R["invgauss_mu"]
    with np.errstate(all="ignore"):
        assert ndiff(-1 / (2 * (e * np.sqrt(e))), R["invsq_mu_eta"]) > 0      # eta^1.5 = pow
        assert ndiff(mu * mu * mu, R["invgauss_variance"]) > 0               # mu^3 = pow
        m = R["cloglog_mu"]
        assert ndiff(np.log(-np.log1p(-m)), R["cloglog_linkfun"]) > 0        # R: log(-log(1 - mu))


def test_family_without_cxx_class_has_no_aic() -> None:
    """A family with no C++ class gets variance/dev.resids callbacks but no aic/dispersion
    one (DESIGN D43): the core refuses aic instead of crashing; no closures at all, or a
    link with no class and no closure, are refused at construction (as before Q1)."""
    import ctypes as C
    from lme4python import _capi
    f = glmFamilyPtr("user", "sqrt", closures={**G.DIST_CLOSURES["poisson"],
                                               **G.LINK_CLOSURES["sqrt"]})
    x = np.array([1.0, 2.0])
    out = C.c_double()
    st = _capi._lib.lme4_glmFamily_aic(f.h, *[x.ctypes.data_as(_capi._P)] * 4, 2,
                                             C.c_double(1.0), C.byref(out))
    assert st == -1 and _capi._lib.lme4_last_error() == b"family not supported"   # -1: E11, caller's family
    with pytest.raises(ValueError, match="family 'user' not supported"):
        glmFamilyPtr("user", "log")
    with pytest.raises(ValueError, match="link 'sqrt' not supported"):
        glmFamilyPtr("user", "sqrt", closures=G.DIST_CLOSURES["poisson"])


# ---- 2. genuine R fits (acceptance 1) -----------------------------------------------------

CASES = {   # case -> (formula, glmer kwargs, extra: offset/weights from the data)
    "cbpp_cloglog_nAGQ0": (CBPP, dict(family=("binomial", "cloglog"), nAGQ=0), ()),
    "cbpp_cloglog_nAGQ1": (CBPP, dict(family=("binomial", "cloglog"), nAGQ=1), ()),
    "cbpp_cloglog_nAGQ2": (CBPP, dict(family=("binomial", "cloglog"), nAGQ=2), ()),
    "grouseticks_sqrt_wt": ("TICKS ~ YEAR + (1 | BROOD)", dict(family=("poisson", "sqrt")),
                            ("offset", "weights")),
    "sleepstudy_invgauss": ("Reaction ~ Days + (Days | Subject)",
                            dict(family="inverse.gaussian"), ()),
    "sleepstudy_cloglog_halving": ("hi ~ Days + (Days | Subject)",
                                   dict(family=("binomial", "cloglog")), ()),
    "cbpp_sqrt_halving": ("incidence ~ period + (1 | herd) + offset(log(size))",
                          dict(family=("poisson", "sqrt")), ()),
    "cake_invgauss_halving": ("angle ~ temp + recipe + (1 | replicate)",
                              dict(family="inverse.gaussian"), ()),
}
ERRORS = {
    "cbpp_cloglog_offset_error": ("cbind(incidence, size - incidence) ~ period + (1 | herd)"
                                  " + offset(log(size))", dict(family=("binomial", "cloglog"))),
    "dyestuff_invgauss_error": ("Yield ~ 1 + (1 | Batch)", dict(family="inverse.gaussian")),
}


def facts(case) -> dict:
    return {l.split("\t")[0]: l.split("\t")[1:]
            for l in (FX / case / "facts.txt").read_text().splitlines()}


def fit(case, verbose=0):
    """glmer(...) on the case's data: (R arrays, model, devfun trace, warnings, messages)."""
    formula, kw, extra = CASES[case]
    kw = dict(kw)
    data = load_data(FX / case)
    if "offset" in extra:
        kw["offset"] = np.log(data["HEIGHT"])
    if "weights" in extra:
        kw["weights"] = data["wts"]
    msgs = []
    h = logging.Handler()
    h.emit = lambda r: msgs.append(r.getMessage())
    driver.log.addHandler(h)
    driver.TRACE = []
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = glmer(formula, data, verbose=verbose, **kw)
        return read_fixture(FX / case), m, driver.TRACE, [str(x.message) for x in w], msgs
    finally:
        driver.TRACE = None
        driver.log.removeHandler(h)


@lru_cache(maxsize=None)
def fit_cached(case):
    return fit(case)


@pytest.mark.parametrize("case", CASES)
def test_devfun_trace_bitwise_equal_to_R(case) -> None:
    R, m, trace, _, _ = fit_cached(case)
    k = first_trace_diff(trace, R)
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("case", CASES)
def test_fit_bitwise_vs_R(case) -> None:
    R, m, _, _, _ = fit_cached(case)
    T = facts(case)
    assert (m.family.family, m.family.link) == (T["family"][0], T["link"][0])
    for got, key in [(list(m.fixef.values()), "fixef"), (m.theta, "theta"),
                     (getME(m, "beta"), "beta"), (m.pp.u(1.0), "u"), (getME(m, "mu"), "mu"),
                     ([m.logLik], "logLik"), ([m.deviance], "deviance"), ([m.sigma], "sigma"),
                     ([m.resp.resDev()], "resDev"), ([m.resp.ptr.aic()], "aic"),
                     ([m.resp.ptr.phi()], "phi"), ([m.devcomp.cmp["pwrss"]], "pwrss"),
                     (vcov(m).ravel(order="F"), "vcov")]:
        assert bits(got) == bits(R[key].ravel(order="F")), key
    assert int(m.devcomp.dims["nAGQ"]) == int(R["nAGQ"].ravel()[0])
    assert list(m.devcomp.dims) == T["devcomp_dims_names"]
    na = lambda v: [None if x != x else float(x) for x in v]     # noqa: E731 R's NA vs nan
    assert na(m.devcomp.dims.values()) == na(R["devcomp_dims"])
    assert m.optinfo.feval == int(R["optinfo_feval"].ravel()[0])
    assert bits(m.optinfo.val) == bits(R["optinfo_val"])
    assert (m.optinfo.optimizer, m.optinfo.message) == (T["optimizer2"][0], T["optinfo_message"][0])


@pytest.mark.parametrize("case", CASES)
def test_postfit_bitwise_vs_R(case) -> None:
    R, m, _, _, _ = fit_cached(case)
    assert bits([inf.AIC(m)]) == bits(R["AIC"])
    assert bits(fitted(m)) == bits(R["fitted"])
    for t in ("deviance", "pearson", "response"):
        assert bits(residuals(m, type=t)) == bits(R[f"residuals_{t}"]), t
    re = np.concatenate([np.concatenate(list(f.columns.values())) for f in ranef(m).values()])
    assert bits(re) == bits(R["ranef"])        # R: unlist(ranef(m)), column by column


def r_text(case, kind) -> str:
    """R's capture.output text minus Data/Weights/Offset lines (DESIGN H6/Q3)."""
    lines = (FX / case / f"{kind}.txt").read_text().splitlines(True)
    return "".join(l for l in lines if not l.startswith(("   Data: ", "Weights:", " Offset:")))


@pytest.mark.parametrize("case", CASES)
def test_summary_and_print_text_as_R(case) -> None:
    _, m, _, _, _ = fit_cached(case)
    assert str(inf.summary(m)) == r_text(case, "summary")
    assert inf.print_merMod(m) == r_text(case, "print")


@pytest.mark.parametrize("case", CASES)
def test_warnings_and_messages_as_R(case) -> None:
    _, _, _, w, msgs = fit_cached(case)
    T = facts(case)
    assert w == [s.replace("\\n", "\n") for s in T["warnings"] if s], w[:5]
    assert [s.rstrip("\n") for s in msgs] == [s.replace("\\n", "\n").rstrip("\n")
                                              for s in T["messages"] if s]


@pytest.mark.parametrize("case", CASES)
def test_verbose3_text_and_step_halvings_as_R(case, capfd) -> None:
    """verbose = 3: the optimizer's lines and the core's PIRLS lines (R: Rcpp::Rcout), the
    whole text byte-equal to R's (md5); PIRLS step-halved as often as in R."""
    T = facts(case)
    capfd.readouterr()
    fit(case, verbose=3)
    out = capfd.readouterr().out
    n = out.count("Entering step halving loop")
    assert n == int(T["halvings"][0]) and (n > 0) == case.endswith("_halving")
    assert out.count("\n") == int(T["verbose3_lines"][0])
    assert hashlib.md5(out.encode()).hexdigest() == T["verbose3_md5"][0]


def test_retryable_pirls_failure_still_retries(capfd) -> None:
    """DESIGN E11: lme4's PIRLS failures are std::runtime_errors, which profilePhi catches and
    retries (at the last good phi; a second failure gives the devfun value 1e10). cake /
    inverse.gaussian: R retries 18 PIRLS runs, 9 devfun calls return 1e10, and the fit
    succeeds; ours does the same, with R's devfun trace."""
    T = facts("cake_invgauss_halving")
    capfd.readouterr()
    R, m, trace, _, _ = fit("cake_invgauss_halving", verbose=3)
    lines = capfd.readouterr().out.splitlines()
    retried = sum(lines[i + 1] == "*** pwrssUpdate step 0" for i, l in enumerate(lines[:-1])
                  if l == "pwrssUpdate: Entering step halving loop")
    assert retried == int(T["pirls_retried"][0]) == 18
    assert sum(v == 1e10 for _, _, v, _ in trace) == int((R["trace_deviance"] == 1e10).sum()) == 9
    assert first_trace_diff(trace, R) is None
    assert bits(list(m.fixef.values())) == bits(R["fixef"])


@pytest.mark.parametrize("case", ERRORS)
def test_R_errors(case) -> None:
    """R's error, R's text, and the documented Python class (DESIGN E11). Dyestuff /
    inverse.gaussian: lme4's Rcpp::stop("Downdated VtV ...") inside profilePhi is not a
    std::runtime_error, so it is not retried: the fit stops (it used to go on to NaN)."""
    formula, kw = ERRORS[case]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # R gives no warning before the error
        with pytest.raises(Exception) as e:
            glmer(formula, load_data(FX / case), **kw)
    assert type(e.value) is RuntimeError
    assert str(e.value) == facts(case)["error"][0]


# ---- 3. controls (acceptance 3, 4) ----------------------------------------------------

def test_control_perturbed_mu_eta_breaks_trace(monkeypatch) -> None:
    """One ulp more in sqrt's mu.eta: the devfun trace must differ from R's."""
    sq = dict(G.LINK_CLOSURES["sqrt"])
    sq["mu_eta"] = lambda eta: np.nextafter(2 * eta, np.inf)
    monkeypatch.setitem(G.LINK_CLOSURES, "sqrt", sq)
    R, m, trace, _, _ = fit("grouseticks_sqrt_wt")
    assert first_trace_diff(trace, R) is not None


def test_control_perturbed_cloglog_linkfun_breaks_trace(monkeypatch) -> None:
    """cloglog's only closure is linkfun (PIRLS start): one ulp there moves the fit."""
    cl = dict(G.LINK_CLOSURES["cloglog"])
    f0 = cl["linkfun"]
    cl["linkfun"] = lambda mu: np.nextafter(f0(mu), np.inf)
    monkeypatch.setitem(G.LINK_CLOSURES, "cloglog", cl)
    R, m, trace, _, _ = fit("cbpp_cloglog_nAGQ1")
    assert first_trace_diff(trace, R) is not None


def test_control_no_nan_path_breaks_cake(monkeypatch) -> None:
    """1/mu^2's linkinv without R's NaN for eta < 0 (cake's step-halvings go there): the
    devfun trace or R's 160 "NaNs produced" warnings no longer match."""
    iv = dict(G.LINK_CLOSURES["1/mu^2"])
    iv["linkinv"] = lambda eta: 1 / np.sqrt(np.abs(eta))
    monkeypatch.setitem(G.LINK_CLOSURES, "1/mu^2", iv)
    R, m, trace, w, _ = fit("cake_invgauss_halving")
    assert first_trace_diff(trace, R) is not None or w != facts("cake_invgauss_halving")["warnings"]


def test_link_without_closure_raises_R_message() -> None:
    """R: binomial(link = "foo") -> make.link's error; the C core is never reached."""
    with pytest.raises(ValueError) as e:
        glmer(CBPP, load_data(FX / "cbpp_cloglog_nAGQ1"), family=("binomial", "foo"))
    assert str(e.value) == "\u2018foo\u2019 link not recognised"


@pytest.mark.parametrize("op", ["linkinv", "mu_eta"])
def test_callback_error_surfaces_and_process_survives(monkeypatch, op) -> None:
    """A closure's exception crosses the C core as a status and is re-raised with its own
    type and message (DESIGN N1-5); the next fit works."""
    sq = dict(G.LINK_CLOSURES["sqrt"])

    class Boom(Exception):
        pass

    def bad(eta):
        raise Boom(f"boom in {op}")
    sq[op] = bad
    monkeypatch.setitem(G.LINK_CLOSURES, "sqrt", sq)
    with pytest.raises(Boom, match=f"boom in {op}"):
        fit("grouseticks_sqrt_wt")
    monkeypatch.undo()
    R, m, trace, _, _ = fit("grouseticks_sqrt_wt")
    assert first_trace_diff(trace, R) is None


def test_callback_error_inside_profilePhi_is_not_swallowed(monkeypatch) -> None:
    """R: an error in a family closure longjmps past profilePhi's catch (std::runtime_error&)
    and stops glmer. The core's closure error is not a runtime_error, so the same holds: a
    mu.eta failing on its 40th call (inside the initial glmerLaplace's phi loop) stops the fit."""
    iv = dict(G.LINK_CLOSURES["1/mu^2"])
    f0, calls = iv["mu_eta"], []

    def flaky(eta):
        calls.append(1)
        if len(calls) == 40:
            raise ArithmeticError("closure failed on call 40")
        return f0(eta)
    iv["mu_eta"] = flaky
    monkeypatch.setitem(G.LINK_CLOSURES, "1/mu^2", iv)
    with pytest.raises(ArithmeticError, match="call 40"):
        fit("sleepstudy_invgauss")
    assert len(calls) == 40                       # nothing ran after the failure


def test_callback_bad_shape_is_an_error() -> None:
    f = glmFamilyPtr("poisson", "sqrt", closures={"linkfun": lambda mu: mu[:-1]})
    with pytest.raises(ValueError, match="shape"):
        f.linkFun(np.array([1.0, 4.0]))


# ---- 4. DESIGN E11: lme4's error classes at the C boundary ----------------------------------

def _core_objects():
    """A merPredD + glmResp from R's state (tests/fixtures/glmer_core, cbpp binomial)."""
    from test_glmer_core import FIX as CORE, _pp, _resp
    from lme4python._capi import merPredDPtr
    d = read_fixture(CORE / "cbpp_binomial")
    return merPredDPtr(_pp(d, "s0_p1_")), _resp(d, "s0_p1_resp_", "binomial", "logit", 1.0)


def test_status_classes_at_the_C_boundary() -> None:
    """guard(): std::invalid_argument -> LME4_ERR_ARGUMENT (-1) -> ValueError; any other
    std::exception (runtime_error, RcppStopped, RError) -> LME4_ERR_RUNTIME (-2) ->
    RuntimeError. One C entry per class, called directly."""
    import ctypes as C
    from lme4python import _capi
    lib, P = _capi._lib, _capi._P
    pp, resp = _core_objects()
    out = C.c_double()

    def status(st, code, msg, cls):
        assert (st, lib.lme4_last_error().decode()) == (code, msg)
        with pytest.raises(cls) as e:
            _capi._check(st)
        assert type(e.value) is cls and str(e.value) == msg

    # upstream throw std::invalid_argument (glmFamily.cpp:510, respModule.cpp:70)
    f = glmFamilyPtr("binomial", "logit")
    status(lib.lme4_glmFamily_theta(f.h, C.byref(out)), -1,
           "theta accessor applies only to negative binomial", ValueError)
    x = np.zeros(3)
    status(lib.lme4_glm_setOffset(resp.h, x.ctypes.data_as(P), 3), -1,
           "setOffset: Size mismatch", ValueError)
    # upstream throw std::runtime_error (external.cpp:385; retryable in profilePhi)
    status(lib.lme4_pwrssUpdate(pp.h, resp.h, 0, 1e-7, 0, 0), -2,
           "pwrssUpdate did not converge in (maxit) iterations", RuntimeError)
    # upstream Rcpp::stop (predModule.cpp:321) -> RcppStopped: zero weights, VtV = 0
    w = np.zeros(pp._n)
    assert lib.lme4_merPredDupdateXwts(pp.h, w.ctypes.data_as(P), w.size) == 0
    status(lib.lme4_merPredDupdateDecomp(pp.h, None, 0, 0), -2,
           "Downdated VtV is not positive definite", RuntimeError)
    # an R-level error (R closure missing / failing) -> RError
    g = glmFamilyPtr("poisson", "sqrt", closures={"linkinv": lambda eta: eta})
    mu = np.ones(2)
    status(lib.lme4_glmFamily_link(g.h, mu.ctypes.data_as(P), 2, mu.ctypes.data_as(P)), -1,
           "link not supported", ValueError)
