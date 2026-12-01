"""Track N2: the nlmer post-fit surface vs genuine R lme4 2.1-0 (fixtures
tests/fixtures/nlmer_post/, tools/gen_fixture_nlmer_post.R). The fits are N1's
(test_nlmer.run, proven bitwise there); every post-fit value is compared bitwise,
names included, printed text byte-exact minus R's `Data:`/`Control:` lines (DESIGN
H6), R's warnings and error messages verbatim."""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from test_glmer_post import same_na
from test_nlmer import bits, run

import lme4python.inference as inf
from lme4python import (VarCorr, coef, confint, fitted, getME, predict, ranef, residuals)

FX = Path(__file__).parent / "fixtures" / "nlmer_post"
CASES = ["orange_Asym", "orange_Asym_xmid", "orange_nAGQ0", "orange_na_subset",
         "orange_deriv", "theoph_nm2", "theoph_nm3", "puromycin_SSmicmen"]


def tab(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    return [(l.split("\t")[0], l.split("\t", 1)[1].replace("\\n", "\n"))
            for l in path.read_text().splitlines() if l]


def rfacts(d: Path) -> dict:
    return {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}


@lru_cache(maxsize=None)
def case(name: str):
    """(fit, R arrays, R facts, R warnings [(key, msg)])."""
    m = run(name)[2]
    d = FX / name
    return m, read_fixture(d), rfacts(d), tab(d / "warnings.txt")


def r_warns(name: str, key: str) -> list[str]:
    return [w for k, w in case(name)[3] if k == key]


def caught(f):
    """(value, [warning messages]) of f()."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        v = f()
    return v, [str(x.message) for x in w]


def r_text(name: str, kind: str) -> str:
    lines = (FX / name / f"{kind}.txt").read_text().splitlines(True)
    return "".join(l for l in lines if not l.startswith(("   Data: ", "Control: ")))


# ---- fit precondition ------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_fit_is_R_fit(name):
    m, R, T, _ = case(name)
    assert list(m.fixef) == T["fixef_names"]
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"]) and bits(m.sigma) == bits(R["sigma"])


# ---- summary object + printed text -----------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_summary_object(name):
    m, R, T, _ = case(name)
    s, w = caught(lambda: inf.summary(m))
    assert w == r_warns(name, "summary")
    assert bits(s.coefficients) == bits(R["coefficients"])
    assert s.coefficients_rownames == T["coefficients_rownames"]
    assert s.coefficients_colnames == T["coefficients_colnames"]
    assert bits(s.sigma) == bits(R["summary_sigma"])
    assert bits(float(s.logLik)) == bits(R["summary_logLik"])
    assert list(s.AICtab) == T["AICtab_names"] and bits(list(s.AICtab.values())) == bits(R["AICtab"])
    assert bits(s.residuals) == bits(R["summary_residuals"])
    assert bits(s.vcov) == bits(R["summary_vcov"])
    assert bits(s.vcov_correlation) == bits(R["summary_vcov_correlation"])
    assert s.methTitle == T["summary_methTitle"][0] and s.objClass == T["summary_objClass"][0]
    assert [str(s.useScale).upper(), str(s.isLmer).upper()] == T["summary_useScale"] + T["summary_isLmer"]
    assert s.family is None and s.link is None and not T["summary_family"] and not T["summary_link"]
    assert s.fitMsgs == T["summary_fitMsgs"]
    assert [str(v) for v in s.ngrps.values()] == T["summary_ngrps"]
    assert set(T["summary_names"]) <= set(inf.SummaryMerMod.__dataclass_fields__)


@pytest.mark.parametrize("name", CASES)
def test_summary_text(name):
    m, _, _, _ = case(name)
    s, w = caught(lambda: str(inf.summary(m)))
    assert s == r_text(name, "summary")


@pytest.mark.parametrize("name", CASES)
def test_print_text(name):
    m, _, _, _ = case(name)
    s, w = caught(lambda: inf.print_merMod(m))
    assert s == r_text(name, "print") and w == r_warns(name, "print") == []


# ---- vcov: the Hessian, R's fallback warning, use.hessian = FALSE -----------------

@pytest.mark.parametrize("name", CASES)
def test_vcov(name):
    m, R, T, _ = case(name)
    v, w = caught(lambda: inf.vcov(m))
    assert bits(v) == bits(R["vcov"]) and w == r_warns(name, "vcov")
    assert T["vcov_dimnames"] == list(m.fixef)
    v, w = caught(lambda: inf.vcov(m, use_hessian=False))
    assert bits(v) == bits(R["vcov_RX"]) and w == r_warns(name, "vcov_RX")


def test_vcov_cases_cover_both_paths():
    """The fixture set has a Hessian that R uses and one it falls back from; nAGQ = 0
    (theta-only Hessian) uses RX without a warning."""
    used = [n for n in CASES if case(n)[2]["hessian_available"] == ["TRUE"] and not r_warns(n, "vcov")]
    fell = [n for n in CASES if r_warns(n, "vcov")]
    assert "puromycin_SSmicmen" in used and "orange_Asym" in fell
    assert "orange_nAGQ0" in used and case("orange_nAGQ0")[0].optinfo.derivs.Hessian.shape == (1, 1)


# ---- counts / logLik / AIC / BIC / predicates -------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_inference_scalars(name):
    m, R, T, _ = case(name)
    assert inf.nobs(m) == int(T["nobs"][0])
    assert list(inf.ngrps(m)) == T["ngrps_names"]
    assert [str(v) for v in inf.ngrps(m).values()] == T["ngrps"]
    assert inf.df_residual(m) == int(T["df_residual"][0])
    ll = inf.logLik(m)
    assert bits(float(ll)) == bits(R["logLik"]) and ll.df == int(T["logLik_df"][0])
    assert ll.nobs == int(T["logLik_nobs"][0]) and repr(ll) == T["logLik_print"][0]
    assert bits(inf.AIC(m)) == bits(R["AIC"]) and bits(inf.BIC(m)) == bits(R["BIC"])
    assert bits(m.deviance) == bits(R["deviance"])
    assert bits(inf.extractAIC(m)) == bits(R["extractAIC"])
    assert inf.methTitle(m.devcomp.dims) == T["methTitle"][0]
    got = {"isGLMM": inf.isGLMM(m), "isLMM": inf.isLMM(m), "isNLMM": inf.isNLMM(m),
           "isREML": inf.isREML(m), "isSingular": inf.isSingular(m)}
    assert {k: str(v).upper() for k, v in got.items()} == {k: T[k][0] for k in got}


# ---- accessors -------------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_varcorr(name):
    m, R, T, _ = case(name)
    vc = VarCorr(m)
    assert bits(vc.sc) == bits(float(T["VarCorr_sc"][0]))
    assert vc.useSc == (T["VarCorr_useSc"][0] == "TRUE")
    assert list(vc.groups) == T["VarCorr_names"]
    for k, v in enumerate(vc.groups.values()):
        assert bits(v.cov) == bits(R[f"varcor_{k + 1}"])
    assert str(inf.formatVC(vc, digits=5)) == (FX / name / "VarCorr.txt").read_text()  # print(VarCorr(m))
    df = vc.as_data_frame()
    assert bits(df["vcov"]) == bits(R["VarCorr_df_vcov"])
    assert bits(df["sdcor"]) == bits(R["VarCorr_df_sdcor"])


@pytest.mark.parametrize("name", CASES)
def test_residuals_fitted_predict(name):
    m, R, T, _ = case(name)
    for ty in ("deviance", "pearson", "response", "working"):
        assert bits(residuals(m, ty)) == bits(R[f"resid_{ty}"]), ty
    assert bits(residuals(m, scaled=True)) == bits(R["resid_scaled"])
    assert bits(fitted(m)) == bits(R["fitted"])
    assert bits(predict(m)) == bits(R["predict"])
    assert bits(predict(m, type="response")) == bits(R["predict_resp"])
    assert bits(predict(m, re_form=float("nan"))) == bits(R["predict_nore"])


@pytest.mark.parametrize("name", CASES)
def test_ranef_coef(name):
    m, R, T, _ = case(name)
    r = ranef(m, condVar=True)
    assert list(r) == T["ranef_names"]
    for g, f in r.items():
        M = np.column_stack([f.columns[c] for c in f.columns])
        assert bits(M) == bits(R[f"ranef_{g}"])
        assert f.row_names == T[f"ranef_{g}_rownames"]
        assert list(f.columns) == T[f"ranef_{g}_colnames"]
        pv = f.postVar
        if isinstance(pv, dict):                     # several terms on g: R's list
            for k, p in enumerate(pv.values()):
                assert bits(p) == bits(R[f"postVar_{g}_{k + 1}"])
        else:
            assert bits(np.asarray(pv)) == bits(R[f"postVar_{g}"])
    for g, f in coef(m).items():
        assert bits(np.column_stack([f.columns[c] for c in f.columns])) == bits(R[f"coef_{g}"])


@pytest.mark.parametrize("name", CASES)
def test_confint_wald(name):
    m, R, T, _ = case(name)
    ci, w = caught(lambda: confint(m, method="Wald"))
    assert same_na(ci.values, R["confint"]) and w == r_warns(name, "confint")
    assert ci.rownames == T["confint_rownames"] and ci.colnames == T["confint_colnames"]


# ---- getME: every name R lists ------------------------------------------------------

GETME = ["X", "Z", "Zt", "Ztlist", "mmList", "y", "mu", "u", "b", "Gp", "Tp", "L", "Lambda",
         "Lambdat", "Lind", "Tlist", "A", "RX", "RZX", "sigma", "flist", "fixef", "beta",
         "theta", "ST", "par", "REML", "is_REML", "n_rtrms", "n_rfacs", "N", "n", "p", "q",
         "npar", "p_i", "l_i", "q_i", "k", "m_i", "m", "cnms", "devcomp", "offset", "lower",
         "devfun", "devarg", "glmer.nb.theta"]
NOT_NUMERIC = {"L", "flist", "cnms", "devcomp", "devfun"}     # compared elsewhere / by class


def same_value(py, r) -> bool:
    from lme4python.modular import CSC
    if isinstance(r, dict):                          # dgCMatrix slots
        return (isinstance(py, CSC) and tuple(py.shape) == r["shape"] and bits(py.x) == bits(r["x"])
                and np.array_equal(py.i, r["i"]) and np.array_equal(py.p, r["p"]))
    if isinstance(py, dict):
        py = list(py.values())
    elif isinstance(py, list) and py and isinstance(py[0], tuple):
        py = [v for _, v in py]
    a, b = np.asarray(py, dtype=float).ravel(order="F"), np.ravel(r, order="F")
    if a.size == b.size == 1 and np.isnan(a[0]) and np.isnan(b[0]):
        return True                                  # R's NA_real_ is Python's NaN (glmer.nb.theta)
    return bits(a) == bits(b)


def test_getME_names_are_R_names():
    T = case("orange_Asym")[2]
    assert [k[6:-6] for k in T if k.startswith("getME_") and k.endswith(("_class", "_error"))] \
        == [n.replace(".", "_") for n in GETME]


@pytest.mark.parametrize("name", CASES)
def test_getME(name):
    m, R, T, _ = case(name)
    for nm in GETME:
        key = "getME_" + nm.replace(".", "_")
        if f"{key}_error" in T:
            with pytest.raises(Exception) as e:
                getME(m, nm)
            assert str(e.value) == T[f"{key}_error"][0], nm
            continue
        v = getME(m, nm)
        if nm in NOT_NUMERIC:
            continue
        if nm in ("Ztlist", "Tlist", "ST"):
            items = list(v.items()) if isinstance(v, dict) else list(v)
            assert [k for k, _ in items] == T[f"{key}_names"], nm
            for k, (_, x) in enumerate(items):
                assert same_value(x, R[f"{key}_{k + 1}"]), (nm, k)
            continue
        assert same_value(v, R[key]), nm
        if f"{key}_names" in T:
            names = list(v) if isinstance(v, dict) else [k for k, _ in v]
            assert names == T[f"{key}_names"], nm


def test_getME_devfun_call_error():
    """getME(m, "devfun") returns; calling it fails as R's (its environment lacks dpars)."""
    m = case("orange_Asym")[0]
    f = getME(m, "devfun")
    with pytest.raises(NotImplementedError) as e:
        f([1.0, 192.0, 728.0, 348.0])
    assert str(e.value) == dict(tab(FX / "errors" / "errors.txt"))["getME_devfun_call"]


# ---- anova between nlmer fits --------------------------------------------------------

def test_anova():
    from lme4python import anova
    from lme4python.nlmm import nlmer
    from test_nlmer import O_START
    m1 = case("orange_Asym")[0]
    data = m1.call["data"]
    fit = lambda f, **kw: nlmer(f, data, start=O_START, **kw)       # noqa: E731
    m2 = fit("circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym + xmid | Tree")
    m0 = fit("circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree", nAGQ=0)
    R, T = read_fixture(FX / "anova"), rfacts(FX / "anova")
    lines = lambda f: "".join(l for l in (FX / "anova" / f).read_text().splitlines(True)  # noqa: E731
                              if not l.startswith("Data: "))
    a = anova(m1, m2, model_names=["m1", "m2"])
    assert list(a.columns) == T["anova_colnames"] and a.row_names == T["anova_rownames"]
    assert a.heading == T["anova_heading"][1:]                    # minus "Data: Orange" (H6)
    assert same_na(np.column_stack(list(a.columns.values())), R["anova"])
    assert str(a) == lines("anova.txt")
    a0 = anova(m0, m1, model_names=["m0", "m1"])
    assert same_na(np.column_stack(list(a0.columns.values())), R["anova_nAGQ0"])
    assert str(a0) == lines("anova_nAGQ0.txt")


def test_anova_single_error():
    m = case("orange_Asym")[0]
    from lme4python import anova
    with pytest.raises(ValueError) as e:
        caught(lambda: anova(m))
    E = dict(tab(FX / "anova" / "errors.txt"))
    assert str(e.value) == E["anova_single"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            anova(m)
    assert [str(x.message) for x in w] == [v for _, v in tab(FX / "anova" / "warnings.txt")]


# ---- R's errors for what lme4 2.1-0 cannot do after an nlmer fit (D39 3) ---------------

def _error_calls():
    import lme4python as L
    m1, m0 = case("orange_Asym")[0], case("orange_nAGQ0")[0]
    data = m1.call["data"]
    nie, ve = NotImplementedError, ValueError
    return {
        "predict_newdata": (nie, lambda: predict(m1, newdata=data)),
        "simulate": (nie, lambda: L.simulate(m1)),
        "profile": (nie, lambda: L.profile(m1)),
        "confint_profile": (nie, lambda: confint(m1)),
        "confint_boot": (nie, lambda: confint(m1, method="boot", nsim=2)),
        "bootMer": (nie, lambda: L.bootMer(m1, lambda x: np.array(list(x.fixef.values())), nsim=2)),
        "refit": (nie, lambda: L.refit(m1)),
        "residuals_partial": (nie, lambda: residuals(m1, "partial")),
        "REMLcrit": (ve, lambda: L.REMLcrit(m1)),
        "hatvalues": (nie, lambda: L.hatvalues(m1)),
        "cooks_distance": (nie, lambda: L.cooks_distance(m1)),
        "influence": (ve, lambda: L.influence(m1)),
        "getME_ALL": (nie, lambda: getME(m1, "ALL")),
        "vcov_use_hessian_nAGQ0": (ve, lambda: inf.vcov(m0, use_hessian=True)),
    }


def test_error_keys_are_R_keys():
    assert set(_error_calls()) | {"getME_devfun_call"} == {k for k, _ in tab(FX / "errors" / "errors.txt")}


@pytest.mark.parametrize("key",
                         [k for k, _ in tab(FX / "errors" / "errors.txt") if k != "getME_devfun_call"])
def test_R_errors(key):
    exc, f = _error_calls()[key]
    E = dict(tab(FX / "errors" / "errors.txt"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with pytest.raises(exc) as e:
            f()
    assert str(e.value) == E[key]
    assert [str(x.message) for x in w] == [v for k, v in tab(FX / "errors" / "warnings.txt") if k == key]


def test_predict_newdata_no_re():
    """R 2.1-0: predict(<nlmer>, newdata, re.form = NA) is an n x p matrix of beta rows."""
    m, R = case("orange_Asym")[0], read_fixture(FX / "errors")
    nd = {k: (v.__class__(v.levels, v.codes[[0, 8, 19]], v.ordered) if hasattr(v, "codes") else v[[0, 8, 19]])
          for k, v in m.call["data"].items()}
    assert bits(predict(m, newdata=nd, re_form=float("nan"))) == bits(R["predict_newdata_nore"])


# ---- Z2 helpers on an nlmer fit ---------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_helpers(name):
    from lme4python import anyStructured, fortify_merMod, getData, getReCovs, rstandard
    m, R, T, _ = case(name)
    if "fortify_error" in T:
        with pytest.raises(ValueError) as e:
            fortify_merMod(m)
        assert str(e.value) == T["fortify_error"][0]
    else:
        fo = fortify_merMod(m)
        for k in (".fitted", ".resid", ".scresid"):
            assert bits(fo[k]) == bits(R[f"fortify{k}"]), k
    with pytest.raises(TypeError) as e:
        rstandard(m)
    assert str(e.value) == dict(tab(FX / name / "errors.txt"))["rstandard"]
    assert str(anyStructured(m)).upper() == T["anyStructured"][0]
    assert getData(m) is m.call["data"] and len(getReCovs(m)) == len(m.cnms)


# ---- plot data (D34/D36) on an nlmer fit: tests/fixtures/plots/nlmer_orange ---------------

def test_plot_data():
    from lme4python import plots
    from test_plots import _list_diffs, _rexp, diffs, fixture, r_plot
    c, m = "nlmer_orange", case("orange_Asym")[0]       # the same fit (R's `(Asym | Tree)`)
    R, T = fixture(c)
    assert bits(list(m.fixef.values())) == bits(R["fixef"]) and bits(m.theta) == bits(R["theta"])
    assert diffs(plots.plot_merMod_data(m), r_plot(c, "plot")) == []
    assert diffs(plots.plot_merMod_data(m, id=0.05), r_plot(c, "plot_id")) == []
    lab = [f"o{i}" for i in range(1, len(m.mu) + 1)]
    assert diffs(plots.plot_merMod_data(m, id=0.2, idLabels=lab), r_plot(c, "plot_idlab")) == []
    assert diffs(plots.qqmath_merMod_data(m), r_plot(c, "qq")) == []
    assert diffs(plots.qqmath_merMod_data(m, id=0.05), r_plot(c, "qq_id")) == []
    re = ranef(m)
    assert _list_diffs(plots.dotplot_ranef_data(re), c, "dot") == []
    assert _list_diffs(plots.dotplot_ranef_data(re, level=0.8, main=False), c, "dot_lev") == []
    assert _list_diffs(plots.dotplot_ranef_data(re, transf=_rexp), c, "dot_exp") == []
    assert _list_diffs(plots.qqmath_ranef_data(re), c, "qqre") == []
    assert _list_diffs(plots.qqmath_ranef_data(ranef(m, condVar=False)), c, "qqre_nocv") == []
    assert _list_diffs(plots.plot_ranef_data(re), c, "plotre") == []
    cf = coef(m)
    assert _list_diffs(plots.dotplot_coef_data(cf), c, "dotcoef") == []
    with pytest.raises(ValueError) as e:                 # R fails: one varying column
        plots.plot_coef_data(cf)
    assert str(e.value) == T["plotcoef_error"][0]


# ---- controls: each mechanism above, undone, fails against R ------------------------------

def test_control_ranef_needs_b1():
    """R's ranef reads pp$b(1); the fit's b(0) (= getME "b") differs (nlmer's delu != 0)."""
    m, R, _, _ = case("orange_Asym")
    assert bits(m.b) != bits(R["ranef_Tree"].ravel())
    assert bits(m.pp.b(1.0)) == bits(R["ranef_Tree"].ravel())


def test_control_getME_u_is_u0():
    """getME(m, "u") is R's object@u = pp$u(0); the live pp$u(1) differs."""
    m, R, _, _ = case("orange_Asym")
    assert bits(m.pp.u(1.0)) != bits(R["getME_u"]) and bits(m.pp.u(0.0)) == bits(R["getME_u"])


def test_control_vcov_fallback():
    """Taking the non-positive-definite Hessian estimate instead of falling back fails."""
    m, R, _, _ = case("orange_Asym")
    Vh = inf._calc_vcov_hess(m.optinfo.derivs.Hessian, inf._npar(m))
    assert np.linalg.eigvalsh(Vh).min() <= 0 and bits(Vh) != bits(R["vcov"])


def test_control_summary_warns_twice():
    """R's summary calls vcov twice; one call gives one warning, R records two."""
    m, _, _, _ = case("orange_Asym")
    _, w = caught(lambda: inf._vcov_merMod(m, m.sigma, True, None))
    assert len(w) == 1 and len(r_warns("orange_Asym", "summary")) == 2


def test_control_correlation_slot():
    """R's corMatrix @x (both triangles computed) is not its symmetrised as.matrix()."""
    m, R, _, _ = case("orange_Asym_xmid")
    c = caught(lambda: inf.summary(m))[0].vcov_correlation
    assert bits(np.triu(c) + np.triu(c, 1).T) != bits(R["summary_vcov_correlation"])


def test_control_class_in_text():
    m, _, _, _ = case("orange_Asym")
    assert inf.print_merMod(m).replace("'nlmerMod'", "'lmerMod'") != r_text("orange_Asym", "print")


def test_update():
    """update(m, control = nlmerControl(tolPwrss = 1e-8)): R's refit from the stored call."""
    from lme4python import update
    from lme4python.nlmm import nlmerControl
    m = case("orange_Asym")[0]
    R = read_fixture(FX / "update")
    mu, w = caught(lambda: update(m, control=nlmerControl(tolPwrss=1e-8)))
    assert bits(list(mu.fixef.values())) == bits(R["fixef"]) and bits(mu.theta) == bits(R["theta"])
    assert bits(mu.sigma) == bits(R["sigma"]) and bits(mu.logLik) == bits(R["logLik"])
    assert bits(list(m.fixef.values())) != bits(R["fixef"])     # control: a different fit
    assert w == [v for _, v in tab(FX / "update" / "warnings.txt")]
