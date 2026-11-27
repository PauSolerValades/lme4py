"""Track H (WP-INF): inference & summary vs genuine R calls, bitwise
(fixtures tests/fixtures/inference/<case>/, tools/gen_fixture_inference.R).
Needs `make shared` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from test_glue_sleepstudy import load_sleepstudy
from test_lmer_sleepstudy import CASES as FIT_CASES, bits
from test_shapes import load as load_shape
import lme4python.inference as inf
from lme4python import lmer, lmerControl

FX = Path(__file__).parent / "fixtures" / "inference"
SLEEP = "Reaction ~ Days + (Days | Subject)"
CASES = {   # case -> (formula, data loader, REML); R calls in facts.txt "call"
    "sleepstudy_ml": (SLEEP, load_sleepstudy, False),
    "sleepstudy_reml": (SLEEP, load_sleepstudy, True),
    "singular_ml": ("y ~ Days + (Days | Subject)",
                    lambda: {**load_sleepstudy(), "y": FIT_CASES["singular"][1]}, False),
    "dyestuff_reml": ("Yield ~ 1 + (1 | Batch)", lambda: load_shape("dyestuff"), True),
    "cake_reml": ("angle ~ recipe + temp + (1 | replicate)", lambda: load_shape("cake"), True),
    "intercept_ml": ("Reaction ~ Days + (1 | Subject)", load_sleepstudy, False),
    "maxeval_ml": (SLEEP, load_sleepstudy, False),
}
CONTROL = {"maxeval_ml": {"optCtrl": {"maxeval": 40}}}   # lmerControl(...) per case


@lru_cache(maxsize=None)
def case(name: str):
    """(fit, R arrays, R text facts: key -> list of values)."""
    formula, data, REML = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # maxeval_ml warns, as in R
        m = lmer(formula, data(), REML=REML, control=lmerControl(**CONTROL.get(name, {})))
    d = FX / name
    T = {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}
    return m, read_fixture(d), T


def test_fits_are_R_fits() -> None:
    """Precondition of every other test: the same fit as R's, bitwise."""
    for name in CASES:
        m, R, _ = case(name)
        assert bits(list(m.fixef.values())) == bits(R["fixef"]), name
        assert bits(m.theta) == bits(R["theta"]) and bits(m.sigma) == bits(R["sigma"]), name


# ---- 1. vcov ------------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_vcov_bitwise(name) -> None:
    m, R, T = case(name)
    assert bits(m.pp.unsc()) == bits(R["unsc"])
    assert bits(inf.vcov(m)) == bits(R["vcov"])
    x, corr = inf._vcov_dpo(m, m.sigma, True)
    assert bits(x) == bits(R["vcov_x"]) and bits(corr) == bits(R["vcov_cor_x"])
    assert list(m.fixef) == T["vcov_dimnames"]


def test_vcov_control() -> None:
    """Control: sigma^2 as sigma**2 vs sigma*sigma is not what is checked; a
    1-ulp change of sigma must change the bits."""
    m, R, _ = case("sleepstudy_ml")
    assert bits(inf.vcov(m, sigm=np.nextafter(m.sigma, 1e300))) != bits(R["vcov"])


def test_vcov_options() -> None:
    m, _, _ = case("sleepstudy_ml")
    with pytest.raises(ValueError, match="Hessian is unavailable"):
        inf.vcov(m, use_hessian=True)       # R: stop(), lmer's Hessian has theta only
    # vcov(full=TRUE) ported by Track U (was NotImplementedError); bitwise in test_leftovers.py
    assert inf.vcov(m, full=True).shape == (38, 38)


# ---- 4. coef, nobs, ngrps, df.residual, logLik, AIC, BIC, extractAIC, llikAIC --

@pytest.mark.parametrize("name", CASES)
def test_coef_counts_loglik_aic(name) -> None:
    m, R, T = case(name)
    cf = inf.coef(m)
    assert list(cf) == T["coef_names"]
    for g, f in cf.items():
        assert f.row_names == T[f"coef_{g}_rownames"] and list(f.columns) == T[f"coef_{g}_colnames"]
        assert bits(np.column_stack(list(f.columns.values()))) == bits(R[f"coef_{g}"])
    assert inf.nobs(m) == int(T["nobs"][0])
    assert list(inf.ngrps(m)) == T["ngrps_names"]
    assert [str(v) for v in inf.ngrps(m).values()] == T["ngrps"]
    assert inf.df_residual(m) == int(T["df_residual"][0])
    ll = inf.logLik(m)
    assert bits(float(ll)) == bits(R["logLik"]) and isinstance(ll, float)
    assert (ll.df, ll.nobs, ll.nall) == tuple(int(T[k][0]) for k in ("logLik_df", "logLik_nobs", "logLik_nall"))
    assert repr(ll) == str(ll) == T["logLik_print"][0]
    assert bits(inf.AIC(m)) == bits(R["AIC"]) and bits(inf.BIC(m)) == bits(R["BIC"])
    if not m.REML:     # REML fits: extractAIC via refitML, vs R in test_compare_drop1.py (Track M)
        assert bits(inf.extractAIC(m)) == bits(R["extractAIC"])
    la = inf.llikAIC(m)
    assert list(la["AICtab"]) == T["llikAIC_AICtab_names"]
    assert bits(list(la["AICtab"].values())) == bits(R["llikAIC_AICtab"])
    assert bits(float(la["logLik"])) == bits(R["logLik"])


def test_coef_control_and_multiterm() -> None:
    m, R, _ = case("sleepstudy_ml")
    f = inf.coef(m)["Subject"]
    assert bits(np.column_stack(list(f.columns.values()))[::-1]) != bits(R["coef_Subject"])
    pen = lmer("diameter ~ 1 + (1|plate) + (1|sample)", load_shape("penicillin"), REML=False)
    # multi-term coef: vs R in tests/test_compare_multiterm.py (Track M lifted the guard)
    assert list(inf.coef(pen)) == ["plate", "sample"]
    assert inf.ngrps(pen) == {"plate": 24, "sample": 6}   # R: ngrps(fm) (Penicillin)


# ---- 5. predicates -------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_predicates(name) -> None:
    m, _, T = case(name)
    got = {"isSingular": inf.isSingular(m), "isREML": inf.isREML(m), "isLMM": inf.isLMM(m),
           "isGLMM": inf.isGLMM(m), "isNLMM": inf.isNLMM(m),
           "isSingular_tol0.5": inf.isSingular(m, tol=0.5)}
    assert {k: str(v).upper() for k, v in got.items()} == {k: T[k][0] for k in got}


# ---- 6. getME, formula, model.matrix, model.frame, weights, family, na.action ----

def _csc_bits(a, ref) -> bool:
    return (a.shape == ref["shape"] and bits(a.x) == bits(ref["x"])
            and np.array_equal(a.i, ref["i"]) and np.array_equal(a.p, ref["p"]))


@pytest.mark.parametrize("name", CASES)
def test_getME(name) -> None:
    m, R, T = case(name)
    g = lambda k: inf.getME(m, k)
    assert bits(g("X")) == bits(R["X"]) and list(m.fixef) == T["X_colnames"]
    for k in ("Zt", "Z", "Lambdat", "Lambda", "A"):
        assert _csc_bits(g(k), R[k]), k
    for k in ("y", "mu", "u", "beta", "offset", "sigma", "b"):
        assert bits(g(k)) == bits(R[f"getME_{k}"]), k
    assert bits(g("RX")) == bits(R["getME_RX"]) and bits(g("RZX")) == bits(R["getME_RZX"])
    assert np.array_equal(g("Lind"), R["getME_Lind"]) and np.array_equal(g("Gp"), R["getME_Gp"])
    for k in ("theta", "lower", "par", "fixef"):
        assert list(g(k)) == T[f"getME_{k}_names"] and bits(list(g(k).values())) == bits(R[f"getME_{k}"]), k
    for k in ("REML", "is_REML", "n_rtrms", "n_rfacs", "N", "n", "p", "q", "npar", "k", "m"):
        v = g(k)
        assert (str(v).upper() if isinstance(v, bool) else str(v)) == T[f"getME_{k}"][0], k
    for k in ("p_i", "l_i", "q_i", "m_i", "Tp"):
        assert list(g(k)) == T[f"getME_{k}_names"] and [str(v) for v in g(k).values()] == T[f"getME_{k}"], k
    assert [f"{gr}={','.join(c)}" for gr, c in g("cnms")] == T["getME_cnms"]
    assert list(g("flist")) == T["getME_flist"]
    for gr, f in g("flist").items():
        assert list(f.levels) == T[f"getME_flist_{gr}"]
    assert g("devcomp") is m.devcomp
    # getME(m, "L") ported by Track U (was NotImplementedError); bitwise in test_leftovers.py
    assert g("L").Dim == (len(m.b), len(m.b))
    with pytest.raises(ValueError):
        g("nonsense")


@pytest.mark.parametrize("name", CASES)
def test_formula_frame_matrix_weights_family(name) -> None:
    m, R, T = case(name)
    assert inf.formula(m) == T["formula"][0]
    assert inf.formula(m, fixed_only=True) == T["formula_fixed"][0]
    assert inf.formula(m, random_only=True) == T["formula_random"][0]
    assert bits(inf.model_matrix(m)) == bits(R["X"])
    fr = inf.model_frame(m)
    assert list(fr) == T["model_frame_names"]
    for k, cls in zip(fr, T["model_frame_classes"]):
        if cls in ("numeric", "integer"):
            assert bits(fr[k].astype(float)) == bits(R[f"model_frame_{k}"]), k
    assert list(inf.model_frame(m, fixed_only=True)) == T["model_frame_fixed_names"]
    assert bits(inf.weights(m)) == bits(R["weights"])
    assert bits(inf.weights(m, "working")) == bits(R["weights_working"])
    assert [inf.family(m).family, inf.family(m).link] == T["family"]
    assert (inf.na_action(m) is None) == (T["na_action_is_null"] == ["TRUE"])


def test_deparse_vs_R() -> None:
    lines = (FX / "deparse.txt").read_text().splitlines()
    assert len(lines) == 7
    for line in lines:
        src, want = line.split("\t")
        assert inf._deparse(src) == want, src


def test_formula_control() -> None:
    """Control: an unnormalised formula string must be deparsed, not echoed."""
    m = lmer("Reaction~Days+(Days|Subject)", load_sleepstudy(), REML=False)
    _, R, T = case("sleepstudy_ml")
    assert m.call["formula"] != T["formula"][0] and inf.formula(m) == T["formula"][0]


# ---- 7. methTitle, formatVC, cov2sdcor / sdcor2cov -------------------------------

@pytest.mark.parametrize("name", CASES)
def test_methTitle_formatVC_sdcor(name) -> None:
    from lme4python import VarCorr
    m, R, T = case(name)
    assert inf.methTitle(m.devcomp.dims) == T["methTitle"][0]
    vc = VarCorr(m)
    for comp in (["Std.Dev."], ["Variance"], ["Variance", "Std.Dev."]):
        key = "formatVC_" + "+".join(comp)
        f = inf.formatVC(vc, comp=comp)
        assert [len(f.values), len(f.colnames)] == [int(v) for v in T[key + "_dim"]]
        assert f.colnames == T[key + "_colnames"]
        assert [r[j] for j in range(len(f.colnames)) for r in f.values] == T[key]   # column-major
    f = inf.formatVC(vc, digits=3)
    assert [r[j] for j in range(len(f.colnames)) for r in f.values] == T["formatVC_digits3"]
    for g, v in vc.groups.items():
        sc = inf.cov2sdcor(v.cov)
        assert bits(sc) == bits(R[f"cov2sdcor_{g}"])
        assert bits(inf.sdcor2cov(sc)) == bits(R[f"sdcor2cov_{g}"])


# ---- 2. summary object, 2/3. printed text ------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_summary_object(name) -> None:
    m, R, T = case(name)
    s = inf.summary(m)
    assert bits(s.coefficients) == bits(R["coefficients"])
    assert s.coefficients_rownames == T["coefficients_rownames"]
    assert s.coefficients_colnames == T["coefficients_colnames"]
    assert bits(s.sigma) == bits(R["summary_sigma"]) and bits(float(s.logLik)) == bits(R["summary_logLik"])
    assert list(s.AICtab) == T["AICtab_names"] and bits(list(s.AICtab.values())) == bits(R["AICtab"])
    assert bits(s.residuals) == bits(R["summary_residuals"])
    assert bits(inf.rformat.quantile7(s.residuals)) == bits(R["summary_residuals_quantile"])
    assert bits(s.vcov) == bits(R["vcov"]) and bits(s.vcov_correlation) == bits(R["vcov_cor_x"])
    assert s.methTitle == T["summary_methTitle"][0] and s.objClass == T["summary_objClass"][0]
    assert [str(s.useScale).upper(), str(s.isLmer).upper()] == T["summary_useScale"] + T["summary_isLmer"]
    assert s.fitMsgs == T["summary_fitMsgs"] and s.corrSet is None and T["summary_corrSet"] == ["NA"]
    assert (s.family is None) == (T["summary_family"] == ["TRUE"])
    # every R element has a field of the same name (+ our split dimnames/correlation)
    fields = set(inf.SummaryMerMod.__dataclass_fields__)
    assert set(T["summary_names"]) <= fields


def r_text(name: str, kind: str) -> str:
    """R's capture.output text minus the "   Data: <name>" line and (summary of a
    fit with a non-default control) the "Control: lmerControl(...)" line (DESIGN H6)."""
    lines = (FX / name / f"{kind}.txt").read_text().splitlines(True)
    drop = ("   Data: ", "Control: ")
    assert sum(l.startswith(drop[0]) for l in lines) == 1
    assert sum(l.startswith(drop[1]) for l in lines) == (name in CONTROL and kind != "print")
    return "".join(l for l in lines if not l.startswith(drop))


@pytest.mark.parametrize("name", CASES)
def test_summary_text_equals_R(name) -> None:
    m, _, _ = case(name)
    assert str(inf.summary(m)) == r_text(name, "summary")


@pytest.mark.parametrize("name", CASES)
def test_print_text_equals_R(name) -> None:
    m, _, _ = case(name)
    assert inf.print_merMod(m) == r_text(name, "print")


def test_text_controls() -> None:
    """Controls: the text checks see digits and the correlation block."""
    m, _, _ = case("cake_reml")
    assert inf.print_summary(inf.summary(m), digits=5) != r_text("cake_reml", "summary")
    assert str(inf.summary(m, correlation=False)) != r_text("cake_reml", "summary")
    assert inf.print_merMod(m, digits=3) != r_text("cake_reml", "print")
    # multi-term summary/print: vs R in tests/test_compare_multiterm.py (Track M)


# ---- R formatting primitives on random input (rformat.py) ------------------------

RF = FX / "rformat"


def test_round_vs_R() -> None:
    R = read_fixture(RF)
    got = [inf.rformat.fround(x, d) for x, d in zip(R["round_x"], R["round_digits"])]
    assert bits(got) == bits(R["round_value"])
    # controls: Python's round() (15 cases, e.g. round(0.05, 1) = 0.1, R: 0) and
    # numpy's round (10 cases, e.g. 0.15 -> 0.2, R: 0.1) both differ from R's
    pairs = list(zip(R["round_x"].tolist(), R["round_digits"].tolist()))
    assert sum(round(x, d) != r for (x, d), r in zip(pairs, R["round_value"])) == 15
    assert sum(float(np.round(x, d)) != r for (x, d), r in zip(pairs, R["round_value"])) == 10


def test_format_vs_R() -> None:
    R = read_fixture(RF)
    lines = (RF / "format.txt").read_text().splitlines()
    ends = np.cumsum(R["format_len"])
    bad = []
    for i, (e, k, d, ns) in enumerate(zip(ends, R["format_len"], R["format_digits"], R["format_nsmall"])):
        got = "\t".join(inf.rformat.format_num(R["format_x"][e - k:e], int(d), int(ns)))
        if got != lines[i]:
            bad.append((i, got, lines[i]))
    assert len(lines) == 1500 and bad == []


def test_zapsmall_quantile_vs_R() -> None:
    R = read_fixture(RF)
    z = R["zapsmall_x"]
    got = np.column_stack([inf.rformat.zapsmall(z[:, i], int(d)) for i, d in enumerate(R["zapsmall_digits"])])
    assert bits(got) == bits(R["zapsmall_value"])
    e = np.cumsum(R["quantile_len"])
    got = np.column_stack([inf.rformat.quantile7(R["quantile_x"][a - n:a])
                           for a, n in zip(e, R["quantile_len"])])
    assert bits(got) == bits(R["quantile_value"])


def test_abbreviate_vs_R() -> None:
    T = {l.split("\t")[0]: l.split("\t")[1:] for l in (RF / "facts.txt").read_text().splitlines()}
    for ml in (1, 3, 4, 6, 8, 11):
        assert inf.rformat.abbreviate(T["abbreviate_input"], ml) == T[f"abbreviate_{ml}"], ml


@pytest.mark.parametrize("name", CASES)
def test_summary_variants_text_equals_R(name) -> None:
    """print(summary(m, correlation = FALSE)); print(s, ranef.comp = "Std.Dev.", digits = 3)."""
    m, _, _ = case(name)
    s = inf.summary(m, correlation=False)
    assert s.corrSet is False and s.vcov_correlation is None
    assert str(s) == r_text(name, "summary_nocor")
    assert inf.print_summary(inf.summary(m), digits=3, ranef_comp="Std.Dev.") == \
        r_text(name, "summary_sd_digits3")


def test_model_frame_with_expressions_as_R() -> None:
    """Merge of Tracks H+I: model.frame columns are R's *variables* (expressions
    evaluated, named as R deparses them), not the raw data columns. Names and
    values from R 4.5.3 / lme4 2.0-6 (printed with %.17g)."""
    from lme4python import lmer
    m = lmer("log(Reaction) ~ log(Days+1) + I(Days^2) + (Days|Subject)", load_sleepstudy())
    assert list(inf.model_frame(m)) == ["log(Reaction)", "log(Days + 1)", "I(Days^2)", "Days", "Subject"]
    fixed = inf.model_frame(m, fixed_only=True)
    assert list(fixed) == ["log(Reaction)", "log(Days + 1)", "I(Days^2)"]
    assert bits(np.asarray(fixed["log(Days + 1)"][:3], float)) == bits(
        np.array([0.0, 0.69314718055994529, 1.0986122886681098]))
