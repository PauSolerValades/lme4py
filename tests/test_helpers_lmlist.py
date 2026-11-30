"""Track Z2: lmList and its methods (coef, fixef, ranef, sigma, print, summary,
confint) vs genuine R lme4 2.0-6 (tests/fixtures/helpers/lmList,
tools/gen_fixture_helpers.R)."""
from __future__ import annotations

import re
import warnings
from functools import lru_cache

import numpy as np
import pytest

from blas_tolerance import IS_SCIPY
from fixtures_io import read_fixture
from lme4python import lmlist as LL
from test_helpers_vcconv import FX, bits, facts, load_dataset, same_na

CASES = {
    "ss": ("sleepstudy", "Reaction ~ Days | Subject", {}),
    "ss_w": ("ss_w", "Reaction ~ Days | Subject", {"weights": "w"}),
    "ss_off": ("sleepstudy", "Reaction ~ Days + offset(2 * Days) | Subject", {}),
    "pen": ("Penicillin", "diameter ~ 1 | plate", {}),
    "pas": ("Pastes", "strength ~ cask | batch", {}),
    "gt_rank": ("grouseticks", "TICKS ~ cHEIGHT | LOCATION", {}),
    "gt_fail": ("grouseticks", "TICKS ~ YEAR | LOCATION", {}),
    "cbpp_glm": ("cbpp", "cbind(incidence, size - incidence) ~ period | herd",
                 {"family": "binomial"}),
    "gt_glm": ("grouseticks", "TICKS ~ cHEIGHT | YEAR", {"family": "poisson"}),
    "ss_subset": ("sleepstudy", "Reaction ~ Days | Subject", {"subset": "Days > 2"}),
}
LM = [k for k, v in CASES.items() if "family" not in v[2]]

# DESIGN E6 A extended by owner decision E9: on installed wheels (scipy-openblas32,
# IS_SCIPY) the LINPACK/BLAS ddot path moves last bits; (rtol, atol) per quantity, each
# >= 10x the maxima measured on the wheel (TRACK_Z2_NOTES, E9). cbpp_glm has separated
# herds (coefficients ~ -25, SEs ~ 5e4), hence its own row. Dev builds stay bitwise.
_TOL_LM = {"coef": (1e-13, 1e-11), "fixef": (1e-13, 1e-12), "ranef": (1e-10, 1e-11),
           "sigma": (1e-13, 1e-12), "coefficients": (1e-12, 1e-11), "cov": (1e-14, 1e-14),
           "r_squared": (1e-13, 1e-13), "fstatistic": (1e-13, 1e-11), "confint": (1e-13, 1e-11),
           "text": (1e-6, 1e-11)}
_TOL_SEP = {"coef": (1e-9, 1e-7), "fixef": (1e-9, 1e-8), "ranef": (1e-8, 1e-7),
            "sigma": (1e-13, 1e-12), "coefficients": (1e-8, 1e-6), "cov": (1e-8, 1e-6),
            "text": (1e-6, 1e-6)}


def close(name: str, key: str, got, want) -> bool:
    """Bitwise (NA positions apart) on the dev build; measured tolerance on wheels."""
    if not IS_SCIPY:
        g, w = np.ravel(np.asarray(got, float)), np.ravel(np.asarray(want, float))
        if key in ("coef", "ranef"):              # as before E9: NA payloads not compared
            return same_na(g, w)
        return bits(g) == bits(w)
    rt, at = (_TOL_SEP if name == "cbpp_glm" else _TOL_LM)[key]
    g, w = np.asarray(got, float), np.asarray(want, float)
    g, w = g.ravel(), w.ravel()
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=rt, atol=at, equal_nan=True))


def same_text(name: str, got: str, want: str) -> bool:
    """Byte-equal text on the dev build; on wheels the same tokens, numbers within
    the text tolerance (a moved last printed digit changes widths)."""
    if not IS_SCIPY or got == want:
        return got == want
    rt, at = (_TOL_SEP if name == "cbpp_glm" else _TOL_LM)["text"]
    a, b = got.split(), want.split()
    if len(a) != len(b):
        return False
    for u, v in zip(a, b):
        if u == v:
            continue
        try:
            fu, fv = float(u), float(v)
        except ValueError:
            return False
        if not abs(fu - fv) <= at + rt * abs(fv):
            return False
    return True


@lru_cache(maxsize=None)
def case(name: str):
    ds, f, kw = CASES[name]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x = LL.lmList(f, load_dataset(ds), **kw)
    return x, [str(m.message) for m in w], read_fixture(FX / "lmList" / name), \
        facts(f"lmList/{name}")


def r_text(name: str, kind: str) -> str:
    """R's printed text; the call's ``data = <name>`` argument removed (DESIGN H6)
    and nlme's ``   Data: <name>`` line dropped."""
    s = (FX / "lmList" / name / f"{kind}.txt").read_text()
    s = re.sub(r",\s+data = [A-Za-z_.]+", "", s)
    return call_ws("".join(l for l in s.splitlines(True) if not l.startswith("   Data: ")))


def call_ws(s: str) -> str:
    """Runs of spaces in the "Call:" line collapsed: R's deparse breaks lines at
    width 60 *with* its data argument, which the Python call cannot show (H6)."""
    lines = s.splitlines(True)
    if lines and lines[0].startswith("Call: "):
        lines[0] = re.sub(r" {2,}", " ", lines[0].rstrip("\n").rstrip()) + " \n"
    return "".join(lines)


def arr(R, T, name):
    a = R[name]
    return a, [T.get(f"{name}_dimnames{k}") for k in range(1, a.ndim + 1)]


@pytest.mark.parametrize("name", CASES)
def test_structure_and_warnings(name) -> None:
    x, w, R, T = case(name)
    assert w == [s.replace("\\n", "\n") for s in T["warnings"]]
    assert (x.warningMsg or "") == (T["warningMsg"] or [""])[0]
    assert list(x.fits) == T["names"]
    assert [("TRUE" if f is None else "FALSE") for f in x.fits.values()] == T["null"]
    assert [str(k) for k in x.origOrder] == T["origOrder"]
    assert x.groups.levels == T["groups_levels"] and x.groups.ordered
    assert np.array_equal(x.groups.codes, R["groups_codes"])
    assert x.pool == (T["pool"] == ["TRUE"])
    assert x.groupsForm == T["groupsForm"][0]


@pytest.mark.parametrize("name", CASES)
def test_coef_fixef_ranef_sigma(name) -> None:
    x, _, R, T = case(name)
    cf = LL.coef(x)
    M, (rn, cn) = arr(R, T, "coef")
    assert cf.row_names == rn and list(cf.columns) == cn
    assert close(name, "coef", np.column_stack(list(cf.columns.values())), M)
    fe = x.fixef
    assert list(fe) == T["fixef_names"] and close(name, "fixef", list(fe.values()), R["fixef"])
    re_ = LL.ranef(x)
    assert re_.row_names == T["ranef_row_names"] and list(re_.columns) == T["ranef_names"]
    assert close(name, "ranef", np.column_stack(list(re_.columns.values())), R["ranef"])
    assert close(name, "sigma", x.sigma, R["sigma"])


@pytest.mark.parametrize("name", CASES)
def test_print_text(name) -> None:
    x, _, _, _ = case(name)
    assert same_text(name, call_ws(str(x)), r_text(name, "print"))


@pytest.mark.parametrize("name", CASES)
def test_summary(name) -> None:
    x, _, R, T = case(name)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = LL.summary(x)
    assert [str(m.message) for m in w] == T["summary_warnings"]
    assert s.names == T["summary_names"]
    M, dn = arr(R, T, "summary_coefficients")
    assert list(s.coef_dimnames) == dn
    assert close(name, "coefficients", s.coefficients, M)
    M, dn = arr(R, T, "summary_cov_unscaled")
    assert close(name, "cov", s.cov_unscaled, M)
    assert bits(s.df) == bits(R["summary_df"])
    if "summary_sigma" not in R:                       # glm lists: no sigma, r.squared
        assert s.sigma is None and s.r_squared is None and not s.pool
    else:
        assert close(name, "sigma", s.sigma, R["summary_sigma"])
        assert close(name, "r_squared", s.r_squared, R["summary_r_squared"])
        adj = np.array([v for v in s.adj_r_squared if v is not None])
        assert close(name, "r_squared", adj, R["summary_adj_r_squared"])
        assert close(name, "sigma", s.RSE, R["summary_RSE"])
        assert bits(s.df_residual) == bits(R["summary_df_residual"])
    if "summary_fstatistic" in R:
        assert close(name, "fstatistic", s.fstatistic, R["summary_fstatistic"])
    else:
        assert s.fstatistic is None
    assert same_text(name, str(s), r_text(name, "summary"))


@pytest.mark.parametrize("name", LM)
def test_confint(name) -> None:
    x, _, R, T = case(name)
    for key, kw in (("confint", {}), ("confint_pool", {"pool": True}),
                    ("confint_90", {"level": 0.9})):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            if f"{key}_error" in T:
                with pytest.raises(ValueError, match=T[f"{key}_error"][0]):
                    LL.confint(x, **kw)
                continue
            ci = LL.confint(x, **kw)
        assert [str(m.message) for m in w] == T[f"{key}_warnings"], key
        M, dn = arr(R, T, key)
        assert list(ci.dimnames) == dn, key
        assert close(name, "confint", ci.values, M), key
        if key == "confint":
            assert same_text(name, str(ci), r_text(name, "confint"))


def test_errors() -> None:
    T = facts("lmList/errors")
    calls = {"onesided": ("sleepstudy", "~ Days | Subject"),
             "nobar": ("sleepstudy", "Reaction ~ Days"),
             "nested": ("Pastes", "strength ~ 1 | batch/cask")}
    assert T["cases"] == list(calls)
    for k, (ds, f) in calls.items():
        with pytest.raises(ValueError) as e:
            LL.lmList(f, load_dataset(ds))
        assert str(e.value) == T[k][0], k


def test_generic_dispatch() -> None:
    """coef / summary / confint / ranef / fixef / sigma reach the lmList methods."""
    import lme4python as L
    x, _, R, _ = case("ss")
    assert close("ss", "coef", np.column_stack(list(L.coef(x).columns.values())), R["coef"])
    assert close("ss", "coefficients", L.summary(x).coefficients, R["summary_coefficients"])
    assert close("ss", "confint", L.confint(x).values, R["confint"])
    assert close("ss", "confint", L.confint(x, pool=True).values, R["confint_pool"])
    assert close("ss", "ranef", np.column_stack(list(L.ranef(x).columns.values())), R["ranef"])


def test_controls() -> None:
    """Controls: numpy's lstsq gives other bits than R's LINPACK dqrls; R's NA and
    NaN print differently; confint by position vs by name (R's quirk) matters."""
    from lme4python.lmfit import NA_REAL
    x, _, R, _ = case("ss")
    d = load_dataset("sleepstudy")
    s = d["Subject"]
    diff = 0
    for k in range(len(s.levels)):
        rows = s.codes == k
        X = np.column_stack([np.ones(rows.sum()), d["Days"][rows]])
        b = np.linalg.lstsq(X, d["Reaction"][rows], rcond=None)[0]
        diff += bits(b) != bits(R["coef"][k])
    assert diff > 0
    assert LL._format_col(np.array([NA_REAL, -np.nan, 1.0])) == [" NA", "NaN", "  1"]


def test_wheel_tolerance_control(monkeypatch) -> None:
    """Control for E9: the wheel tolerance accepts a 1-ulp change and rejects 1e-9."""
    import test_helpers_lmlist as me
    monkeypatch.setattr(me, "IS_SCIPY", True)
    _, _, R, _ = case("ss")
    M = R["coef"]
    assert me.close("ss", "coef", np.nextafter(M, np.inf), M)
    assert not me.close("ss", "coef", M * (1 + 1e-9), M)
    assert not me.same_text("ss", "a 1.2345678", "a 1.2345698")
