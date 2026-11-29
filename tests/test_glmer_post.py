"""Track Y3 (WP-GLMM-POST): glmer post-fit inference & simulation vs genuine R
lme4 2.0-6 (fixtures tests/fixtures/glmer_post/, tools/gen_fixture_glmer_post.R).
Needs `zig build` and PyPI nlopt==2.11.0.

The R fixture is a genuine `glmer()` fit; the Python side re-fits the same call
(the Y2 fixtures already prove those fits are bitwise equal). Post-fit quantities
are then compared bitwise, printed text byte-exact (minus R's `Data:` /
`Weights:` / `Offset:` lines, DESIGN H6/Q3: Python cannot know the data object
name or the deparsed array expressions).
"""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from test_glmer import FIX as GLMER_FIX
from test_glmer import load_data
from test_glmer import run as glmer_run
from test_glue_sleepstudy import load_sleepstudy
from test_lmer_sleepstudy import bits

import lme4python.inference as inf
from lme4python import VarCorr, confint, fitted, getME, predict, ranef, residuals, simulate
from lme4python.glmer import glmer
from lme4python.rformula import RFactor, RMatrix

FX = Path(__file__).parent / "fixtures" / "glmer_post"
SLEEP = "Reaction ~ Days + (Days | Subject)"


def same(name, a, b) -> bool:
    """Bitwise for every case except the Gamma fit: its `pwrss` goes through R's
    FMA-OpenBLAS crossprod, and this build is baseline x86-64 (DESIGN D28), so
    `sigma` (sqrt(pwrss/n)) and sigma-scaled residuals differ by ~1 ulp. Use the
    AGENTS.md sigma contract (relative 1e-4) there."""
    if name == "sleepstudy_gamma":
        return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-4,
                                atol=0.0, equal_nan=True))
    return bits(a) == bits(b)


def same_na(a, b) -> bool:
    """R's `confint` uses NA_real_ for the dropped sd rows, Python uses NaN:
    require the same non-finite mask and bitwise-equal finite values."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return False
    fa, fb = np.isfinite(a), np.isfinite(b)
    return bool(np.array_equal(fa, fb) and bits(a[fa]) == bits(b[fb]))

CASES = {   # fixture case -> (test_glmer case or None, family or None)
    "cbpp_binomial_nAGQ1": ("cbpp_binomial_nAGQ1", None),
    "cbpp_binomial_nAGQ0": ("cbpp_binomial_nAGQ0", None),
    "grouseticks_poisson": ("grouseticks_poisson_wt", None),
    "sleepstudy_gamma": (None, "Gamma"),
    "sleepstudy_gaussian": (None, "gaussian"),
}


@lru_cache(maxsize=None)
def case(name: str):
    """(fit, R arrays, R text facts: key -> list of values)."""
    base, fam = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # convergence warnings, as in R
        if base is not None:
            _, m, _ = glmer_run(base)
        else:
            m = glmer(SLEEP, load_sleepstudy(), family=fam)
    d = FX / name
    T = {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}
    return m, read_fixture(d), T


def r_text(name: str, kind: str) -> str:
    """R's capture.output text minus Data/Weights/Offset lines (DESIGN H6/Q3)."""
    lines = (FX / name / f"{kind}.txt").read_text().splitlines(True)
    drop = ("   Data: ", "Weights:", " Offset:")
    return "".join(l for l in lines if not l.startswith(drop))


# ---- fit precondition ------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_fit_is_R_fit(name) -> None:
    m, R, _ = case(name)
    assert bits(list(m.fixef.values())) == bits(R["fixef"]), name
    assert bits(m.theta) == bits(R["theta"]), name
    assert same(name, m.sigma, R["sigma"]), name


# ---- summary object + printed text -----------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_summary_object(name) -> None:
    m, R, T = case(name)
    s = inf.summary(m)
    assert bits(s.coefficients) == bits(R["coefficients"])
    assert s.coefficients_rownames == T["coefficients_rownames"]
    assert s.coefficients_colnames == T["coefficients_colnames"]
    assert same(name, s.sigma, R["summary_sigma"])
    assert bits(float(s.logLik)) == bits(R["summary_logLik"])
    assert list(s.AICtab) == T["AICtab_names"] and bits(list(s.AICtab.values())) == bits(R["AICtab"])
    assert same(name, s.residuals, R["summary_residuals"])
    assert bits(s.vcov) == bits(R["vcov"])
    assert s.methTitle == T["summary_methTitle"][0] and s.objClass == T["summary_objClass"][0]
    assert [str(s.useScale).upper(), str(s.isLmer).upper()] == T["summary_useScale"] + T["summary_isLmer"]
    assert (s.family or "") == (T["summary_family"][0] if T["summary_family"] else "")
    assert (s.link or "") == (T["summary_link"][0] if T["summary_link"] else "")
    assert set(T["summary_names"]) <= set(inf.SummaryMerMod.__dataclass_fields__)


@pytest.mark.parametrize("name", CASES)
def test_summary_text(name) -> None:
    m, _, _ = case(name)
    assert str(inf.summary(m)) == r_text(name, "summary")


@pytest.mark.parametrize("name", CASES)
def test_print_text(name) -> None:
    m, _, _ = case(name)
    assert inf.print_merMod(m) == r_text(name, "print")


# ---- counts / logLik / AIC / BIC / family / predicates / getME --------------------

@pytest.mark.parametrize("name", CASES)
def test_inference_scalars(name) -> None:
    m, R, T = case(name)
    assert inf.nobs(m) == int(T["nobs"][0])
    assert list(inf.ngrps(m)) == T["ngrps_names"]
    assert [str(v) for v in inf.ngrps(m).values()] == T["ngrps"]
    assert inf.df_residual(m) == int(T["df_residual"][0])
    ll = inf.logLik(m)
    assert bits(float(ll)) == bits(R["logLik"]) and ll.df == int(T["logLik_df"][0])
    assert repr(ll) == T["logLik_print"][0]
    assert bits(inf.AIC(m)) == bits(R["AIC"]) and bits(inf.BIC(m)) == bits(R["BIC"])
    assert bits(inf.extractAIC(m)) == bits(R["extractAIC"])
    assert bits(list(inf.llikAIC(m)["AICtab"].values())) == bits(R["llikAIC_AICtab"])
    assert inf.methTitle(m.devcomp.dims) == T["methTitle"][0]
    assert [inf.family(m).family, inf.family(m).link] == T["family"]
    got = {"isGLMM": inf.isGLMM(m), "isLMM": inf.isLMM(m), "isNLMM": inf.isNLMM(m),
           "isREML": inf.isREML(m)}
    assert {k: str(v).upper() for k, v in got.items()} == {k: T[k][0] for k in got}


@pytest.mark.parametrize("name", CASES)
def test_getME(name) -> None:
    m, R, T = case(name)
    assert list(getME(m, "fixef")) == T["fixef_names"]
    for k in ("u", "b", "beta", "mu", "y", "offset"):
        assert bits(np.asarray(getME(m, k))) == bits(R[f"getME_{k}"]), k
    assert same(name, getME(m, "sigma"), R["sigma"])
    assert int(getME(m, "N")) == inf.nobs(m) and int(getME(m, "p")) == len(m.fixef)


# ---- accessors -------------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_accessors(name) -> None:
    m, R, T = case(name)
    assert same(name, VarCorr(m).sc, T["VarCorr_sc"][0])
    assert VarCorr(m).useSc == (T["VarCorr_useSc"][0] == "TRUE")
    assert list(VarCorr(m).groups) == T["VarCorr_names"]
    for g, v in VarCorr(m).groups.items():
        assert bits(v.cov) == bits(R[f"varcor_{g}"])
        sc = inf.cov2sdcor(v.cov)
        assert bits(sc) == bits(R[f"cov2sdcor_{g}"])
    for ty in ("deviance", "pearson", "response", "working"):
        assert bits(residuals(m, ty)) == bits(R[f"resid_{ty}"]), ty
    assert bits(fitted(m)) == bits(R["fitted"])
    assert bits(predict(m, type="link")) == bits(R["predict_link"])
    assert bits(predict(m, type="response")) == bits(R["predict_resp"])
    assert bits(predict(m, re_form=float("nan"), type="link")) == bits(R["predict_nore"])
    r = ranef(m, condVar=True)
    for g in r:
        f = r[g]
        M = np.column_stack([f.columns[c] for c in f.columns])
        assert bits(M) == bits(R[f"ranef_{g}"])
        assert same(name, np.asarray(f.postVar), R[f"postVar_{g}"])
        assert f.row_names == T[f"ranef_{g}_rownames"]
        assert list(f.columns) == T[f"ranef_{g}_colnames"]
    ci = confint(m, method="Wald")
    assert same_na(ci.values, R["confint"])
    assert ci.rownames == T["confint_rownames"] and ci.colnames == T["confint_colnames"]


# ---- predict with newdata ---------------------------------------------------------

ND = {"cbpp_binomial_nAGQ1": ("cbpp_binomial_nAGQ1", [0, 2, 4, 6]),
      "grouseticks_poisson": ("grouseticks_poisson_wt", [0, 2, 4, 6])}


def newdata(name: str) -> dict:
    base, idx = ND[name]
    out = {}
    for k, v in load_data(GLMER_FIX / base).items():
        if isinstance(v, RFactor):
            out[k] = RFactor(v.levels, v.codes[idx], v.ordered, v.contrasts)
        elif isinstance(v, RMatrix):
            out[k] = RMatrix(v.x[idx], v.colnames)
        else:
            out[k] = v[idx]
    return out


@pytest.mark.parametrize("name", list(ND))
def test_predict_newdata(name) -> None:
    m, R, _ = case(name)
    nd = newdata(name)
    assert bits(predict(m, newdata=nd, type="link")) == bits(R["predict_nd_link"])
    assert bits(predict(m, newdata=nd, type="response")) == bits(R["predict_nd_resp"])
    assert bits(predict(m, newdata=nd, re_form=float("nan"), type="link")) == bits(R["predict_nd_nore"])


# ---- simulate (fixed seeds), bitwise + printed text ------------------------------

def sim_flat(sf, key):
    """R's `simulate()` returns `sim_1` (a matrix for a two-column binomial);
    our SimFrame stores the split columns, so re-join them in R's order."""
    parts = [v for name, v in sf.columns.items() if name == key or name.startswith(key + ".")]
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


@pytest.mark.parametrize("name", CASES)
def test_simulate(name) -> None:
    m, R, T = case(name)
    sf = simulate(m, nsim=2, seed=101)
    assert len(T["simulate2_names"]) == 2
    for k, key in enumerate(T["simulate2_names"]):
        assert same(name, sim_flat(sf, key), R[f"sim_sim_{k + 1}"]), key
    su = simulate(m, nsim=1, seed=7, use_u=True)
    assert same(name, sim_flat(su, T["simulate_u_names"][0]), R["simu_sim_1"])


@pytest.mark.parametrize("name", CASES)
def test_simulate_names_from_R_print(name) -> None:
    """The printed names are R's, including the blank binomial column -> V2."""
    m, _, _ = case(name)
    sf = simulate(m, nsim=2, seed=101)
    printed = (FX / name / "simulate.txt").read_text().splitlines()[0].split()
    assert printed == list(sf.columns)