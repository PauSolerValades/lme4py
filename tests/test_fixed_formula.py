"""Track I (WP-FIX): fixed-effects formula breadth vs R (tests/fixtures/fixed/,
written by tools/gen_fixture_fixed.R from genuine lFormula()/lmer(REML=FALSE)).
Data: tests/data/{sleepstudy,fixed_cake,fixed_arabidopsis}.csv typed per R's
column classes (facts.txt). Needs `zig build` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from fixtures_io import read_fixture
from lme4python import lFormula, lmer
from lme4python import linpack, rformula
from blas_tolerance import IS_SCIPY, eq
from test_lmer_sleepstudy import bits, describe, first_trace_diff

# Cases whose X/fits go through contr.poly()/poly(): measured to differ from R on
# installed wheels (BLAS ddot); see blas_tolerance.py / DESIGN E6.
TOL_X_CASES = {"ordered_col", "ordered_fn", "poly_cake"}
TOL_FIT_CASES = {"ordered_col", "ordered_fn"}

HERE = Path(__file__).parent
FX = HERE / "fixtures" / "fixed"
# no_fixed (y ~ 0 + (1|g), p = 0): supported since E1 (our core initializes ldRX2)
CASES = sorted(p.name for p in FX.iterdir() if (p / "facts.txt").is_file())
SEP = "\x1f"


class Categorical:
    """Duck-typed stand-in for a pandas Categorical (no pandas dependency, D9 B2)."""

    def __init__(self, values, categories, ordered=False):
        self.categories = list(categories)
        self.codes = np.array([self.categories.index(v) for v in values], dtype=np.int8)
        self.ordered = ordered

    def __len__(self):
        return len(self.codes)


def facts(case: str) -> dict[str, str]:
    return dict(line.split("\t", 1) for line in (FX / case / "facts.txt").read_text().splitlines())


def load(case: str) -> dict:
    """The case's CSV, each column typed as R's class; R factors whose levels are
    not code-point sorted, and ordered factors, as Categorical with R's levels."""
    f = facts(case)
    with open(HERE / "data" / f["data"], newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for k, cls in ((k[len("col_class_"):], v) for k, v in f.items() if k.startswith("col_class_")):
        raw = [r[k] for r in rows]
        if cls == "numeric":
            out[k] = np.array(raw, dtype=np.float64)
        elif cls == "integer":
            out[k] = np.array(raw, dtype=np.int64)
        elif cls == "logical":
            assert set(raw) <= {"TRUE", "FALSE"}
            out[k] = np.array([v == "TRUE" for v in raw])
        elif cls == "ordered":
            out[k] = Categorical(raw, f[f"col_levels_{k}"].split(SEP), ordered=True)
        else:
            assert cls == "factor"
            levels = f[f"col_levels_{k}"].split(SEP)
            # D9 B2: strings get code-point sorted levels; R's other orders need explicit levels
            out[k] = np.array(raw, dtype=object) if levels == sorted(set(raw)) else Categorical(raw, levels)
    return out


def colnames(F: dict) -> list[str]:
    return F["X_colnames"].split(SEP) if F["X_colnames"] else []


def contrasts(case: str) -> dict | None:
    out = {}
    for k, v in facts(case).items():
        if k.startswith("contrasts_"):
            if v.startswith("matrix "):
                _, nr, nc, *vals = v.split()
                v = np.array(vals, dtype=np.float64).reshape(int(nr), int(nc), order="F")
            out[k[len("contrasts_"):]] = v
    return out or None


def x_mismatches(case: str, formula: str | None = None, data=None, ctr="fixture", tol=False) -> list[str]:
    """Names of lFormula outputs (fixed part) that differ from R's."""
    R, F = read_fixture(FX / case), facts(case)
    lf = lFormula(formula or F["formula"], load(case) if data is None else data, REML=False,
                  contrasts=contrasts(case) if ctr == "fixture" else ctr)
    bad = []
    if not (lf.X.shape == R["X"].shape and eq(lf.X, R["X"], "X", tol)):
        bad.append("X")
    if lf.X_colnames != colnames(F):
        bad.append("X_colnames")
    if not np.array_equal(bits(lf.y.astype(np.float64)), bits(R["y"])):
        bad.append("y")
    if {"integer": "i", "numeric": "f"}[F["y_class"]] != lf.y.dtype.kind:
        bad.append("y_class")
    if ("offset" in R) != (lf.offset is not None) or \
            (lf.offset is not None and not np.array_equal(bits(lf.offset), bits(R["offset"]))):
        bad.append("offset")
    if not np.array_equal(bits(lf.reTrms.theta), bits(R["theta0"])):
        bad.append("theta0")
    return bad


def fit_traced(case: str, formula: str | None = None, data=None):
    driver.TRACE = []
    try:
        m = lmer(formula or facts(case)["formula"], load(case) if data is None else data,
                 REML=False, contrasts=contrasts(case))
        return m, driver.TRACE
    finally:
        driver.TRACE = None


@pytest.mark.parametrize("case", CASES)
def test_lformula_X_equal_R(case) -> None:
    assert x_mismatches(case, tol=case in TOL_X_CASES) == []


@pytest.mark.parametrize("case", CASES)
def test_lformula_warnings_as_R(case) -> None:
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lFormula(facts(case)["formula"], load(case), REML=False, contrasts=contrasts(case))
    expect = facts(case)["lFormula_warnings"]
    assert [str(x.message) for x in w] == (expect.replace("\\n", "\n").split(SEP) if expect else [])


@pytest.mark.parametrize("case", CASES)
def test_reml_fit_bitwise_equal_to_R(case) -> None:
    R = read_fixture(FX / case)
    tol = case in TOL_X_CASES
    m = lmer(facts(case)["formula"], load(case), contrasts=contrasts(case))   # REML = TRUE
    assert eq(list(m.fixef.values()), R["reml_fixef"], "fixef", tol)
    assert eq(m.theta, R["reml_theta"], "theta", tol)
    assert eq(m.sigma, R["reml_sigma"][0], "sigma", tol)
    if case == "no_fixed":
        # E1: R's REMLcrit reads lme4's uninitialized ldRX2 (heap garbage, undefined);
        # with p = 0 REML is ML (REMLpass = p = 0) and ldRX2 = 0, so it is the ML deviance.
        assert bits(driver.REMLcrit(m)) == bits(driver.devCrit(m, REML=False))
    else:
        assert eq(driver.REMLcrit(m), R["reml_REMLcrit"][0], "logLik", tol)


@pytest.mark.parametrize("case", CASES)
def test_devfun_trace_bitwise_equal_to_R(case) -> None:
    R = read_fixture(FX / case)
    m, trace = fit_traced(case)
    if IS_SCIPY and case in TOL_FIT_CASES:
        # a 1-ulp ddot difference moves a devfun step, so the trace cannot be bitwise
        # (DESIGN E6 option A): compare the fit it reached instead.
        assert eq(list(m.fixef.values()), R["fixef"], "fixef", True)
        assert eq(m.theta, R["theta"], "theta", True)
        assert eq(m.sigma, R["sigma"][0], "sigma", True)
        assert eq(m.logLik, R["logLik"][0], "logLik", True)
        return
    k = first_trace_diff(trace, R)
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("case", CASES)
def test_fit_bitwise_equal_to_R(case) -> None:
    R, F = read_fixture(FX / case), facts(case)
    tol = case in TOL_FIT_CASES
    m, _ = fit_traced(case)
    assert list(m.fixef) == colnames(F)
    assert eq(list(m.fixef.values()), R["fixef"], "fixef", tol)
    assert eq(m.theta, R["theta"], "theta", tol)
    for k in ("sigma", "logLik", "deviance"):
        assert eq(getattr(m, k), R[k][0], "logLik" if k != "sigma" else "sigma", tol), k
    oi = m.optinfo
    if not (IS_SCIPY and tol):      # the changed step also changes the call count
        assert oi.feval == int(R["optinfo_feval"][0])
    assert oi.conv.opt == int(R["optinfo_conv_opt"][0])
    assert oi.message == F["optinfo_message"]
    assert len(oi.warnings) == int(F["optinfo_warnings_count"])
    assert " | ".join(f"messages={x}" for x in oi.conv.lme4.messages) == F["optinfo_conv_lme4"]
    assert eq(oi.val, R["optinfo_val"], "val", tol)
    if "optinfo_derivs_gradient" not in R:          # singular fit: R has no derivs
        assert oi.derivs is None
        return
    assert eq(oi.derivs.gradient, R["optinfo_derivs_gradient"], "gradient", tol)
    assert eq(oi.derivs.Hessian, R["optinfo_derivs_Hessian"], "Hessian", tol)


# ---- terms.formula, deparse, contr.poly: R text/binary facts ----------------------------

def _terms_rows():
    rows = (FX / "terms.txt").read_text().splitlines()[1:]
    return [r.split("\t") for r in rows]


@pytest.mark.parametrize("row", _terms_rows(), ids=lambda r: r[0])
def test_terms_formula_as_R(row) -> None:
    formula, labels, intercept, response, variables, factors, order, offset = row
    t = rformula.terms_formula(rformula.parse(formula))
    assert t.term_labels == (labels.split(SEP) if labels else [])
    assert (t.intercept, t.response) == (int(intercept), int(response))
    assert t.varnames == variables.split(SEP)
    assert t.factors.ravel(order="F").tolist() == [int(v) for v in factors.split()]
    assert t.order == [int(v) for v in order.split()]
    assert [i + 1 for i in t.offset] == [int(v) for v in offset.split()]


@pytest.mark.parametrize("row", [r.split("\t") for r in
                                 (FX / "deparse.txt").read_text().splitlines()[1:]],
                         ids=lambda r: r[0])
def test_deparse_as_R(row) -> None:
    assert rformula.deparse(rformula.parse(row[0])) == row[1]


@pytest.mark.parametrize("n", range(2, 13))
def test_contr_poly_bitwise_as_R(n) -> None:
    R = read_fixture(FX / "contr_poly")[f"contr_poly_{n}"]
    Z, names = rformula._contr_poly(n)
    assert eq(Z, R, "X", n >= 5)       # n = 5..12 measured (blas_tolerance.py)
    assert names == [".L", ".Q", ".C", *[f"^{k}" for k in range(4, n)]][:n - 1]


# ---- errors as R ---------------------------------------------------------------------------

def test_inf_in_X_stops_as_R() -> None:
    # R (generator): "NA/NaN/Inf in foreign function call (arg 1)" from qr()
    with pytest.raises(ValueError, match=r"^NA/NaN/Inf in foreign function call \(arg 1\)$"):
        lFormula("Reaction ~ log(Days) + (Days|Subject)", load("math_log"))


def test_bar_inside_fixed_term_stops_like_R() -> None:
    # lme4 reads any `|` as a random-effects bar; R stops (generator checks it).
    # Without this check nobars() would silently drop the term from X.
    with pytest.raises(ValueError, match="`\\|` outside a random-effects term"):
        lFormula("Reaction ~ I(Days > 4 | Days == 9) + (1|Subject)", load("math_log"))


def test_one_level_factor_contrasts_stop_as_R() -> None:
    data = load("interact_num_fac")
    data["recipe"] = np.full(len(data["recipe"]), "A", dtype=object)
    with pytest.raises(ValueError, match="contrasts can be applied only to factors with 2 or more levels"):
        lFormula("angle ~ recipe + (1|replicate)", data)


# ---- controls: each mechanism, when wrong, is detected ---------------------------------------

def test_control_contrast_choice() -> None:
    """contr.sum case built with default (treatment) contrasts: X and names differ."""
    assert x_mismatches("contr_sum", ctr=None) == ["X", "X_colnames"]


def test_control_ordered_as_unordered() -> None:
    """An ordered factor passed as plain strings gets contr.treatment: X differs."""
    data = load("ordered_col")
    data["temperature"] = np.array(data["temperature"].categories, dtype=object)[data["temperature"].codes]
    assert x_mismatches("ordered_col", data=data) == ["X", "X_colnames"]


def test_control_interaction_variable_order() -> None:
    """temp:recipe instead of recipe:temp: R orders a term's variables by first
    appearance, so names (and column order) differ."""
    assert x_mismatches("interact_colon", "angle ~ temp:recipe + (1|replicate)") == ["X_colnames"]


def test_control_term_code(monkeypatch) -> None:
    """TermCode (contrasts vs indicators) always 'contrasts': recipe:temp loses a column."""
    monkeypatch.setattr(rformula, "_term_code", lambda terms, j, i: 1)
    assert "X" in x_mismatches("interact_colon")


def test_control_term_order_by_degree(monkeypatch) -> None:
    """Terms not sorted by degree (keep.order = TRUE): R's labels for y ~ b:a + a
    are a, b:a; unsorted they stay b:a, a; for (amd + status + nutrient)^2 the
    TermCode then codes amd by indicators and X becomes rank deficient."""
    row = next(r for r in _terms_rows() if r[0] == "y ~ b:a + a")
    assert rformula.terms_formula(rformula.parse(row[0])).term_labels == row[1].split(SEP)
    monkeypatch.setattr(rformula, "sorted", lambda r, key: list(r), raising=False)
    assert rformula.terms_formula(rformula.parse(row[0])).term_labels != row[1].split(SEP)
    # Track K: R drops such columns (chkRank.drop.cols, ported): X no longer R's
    assert "X" in x_mismatches("interact_power")


def test_control_poly_blas(monkeypatch) -> None:
    """poly() through numpy's dot instead of R's BLAS ddot: other last bits."""
    monkeypatch.setattr(linpack, "ddot", lambda n, a, oa, b, ob: float(np.dot(a[oa:oa + n], b[ob:ob + n])))
    assert "X" in x_mismatches("poly_cake")


def test_control_qr_norm_blas(monkeypatch) -> None:
    """numpy's norm instead of R's BLAS dnrm2 in dqrdc2: poly() and contr.poly differ."""
    monkeypatch.setattr(linpack, "dnrm2", lambda n, a, o: float(np.linalg.norm(a[o:o + n])))
    assert x_mismatches("poly2") == ["X"]
    assert x_mismatches("ordered_col") == ["X"]


def test_control_integer_literal_label(monkeypatch) -> None:
    """Term labels are deparse1line (no 'L'): keeping it renames I(nutrient * 2L - 1L)."""
    orig = rformula.deparse
    monkeypatch.setattr(rformula, "deparse", lambda e, keep_integer=True: orig(e, True))
    assert x_mismatches("int_arith") == ["X_colnames"]


def test_control_offset_dropped(monkeypatch) -> None:
    """model.offset ignored: the first devfun call already differs."""
    import dataclasses
    import lme4python.modular as modular
    orig = modular.fixed_part
    monkeypatch.setattr(modular, "fixed_part",
                        lambda *a, **k: dataclasses.replace(orig(*a, **k), offset=None))
    _, trace = fit_traced("offset")
    assert first_trace_diff(trace, read_fixture(FX / "offset")) == 0


def test_control_logical_level_order() -> None:
    """A logical column is R's factor(x, levels = c(FALSE, TRUE)): the strings
    "FALSE"/"TRUE" sort the same way (same X), other labels change the names."""
    data = load("logical_col")
    data["clipped"] = np.where(data["clipped"], "TRUE", "FALSE").astype(object)
    assert x_mismatches("logical_col", data=data) == []   # strings sort FALSE < TRUE: same as R
    data["clipped"] = np.where(data["clipped"] == "TRUE", "yes", "no").astype(object)
    assert x_mismatches("logical_col", data=data) == ["X_colnames"]


def test_control_explicit_levels_dropped() -> None:
    """explicit_levels as plain strings: code-point levels A, B, C move the baseline."""
    data = load("explicit_levels")
    data["recipe"] = np.array(data["recipe"].categories, dtype=object)[data["recipe"].codes]
    assert x_mismatches("explicit_levels", data=data) == ["X", "X_colnames"]


class _FakeSeries:
    """pandas Series of category dtype, duck-typed: values behind ``.cat``."""

    def __init__(self, cat):
        self.cat = cat


def test_categorical_series_duck_typing() -> None:
    data = load("ordered_col")
    data["temperature"] = _FakeSeries(data["temperature"])
    assert x_mismatches("ordered_col", data=data, tol=True) == []


def test_no_fixed_effects_ldRX2_is_zero() -> None:
    """E1: with p = 0 lme4 reads an uninitialized ldRX2 (R: heap garbage, different on
    every fit). Ours is the log-determinant of the empty RX, exactly 0; the trace and
    fit equal R's (generic cases above include no_fixed)."""
    import lme4python as L
    m, trace = fit_traced("no_fixed")
    assert m.devcomp.cmp["ldRX2"] == 0.0 and m.pp.ldRX2() == 0.0
    assert L.REMLcrit(m) == L.devCrit(m, REML=True)
    assert first_trace_diff(trace, read_fixture(FX / "no_fixed")) is None


# ---- still not supported --------------------------------------------------------------------

@pytest.mark.parametrize("formula, feature", [
    ("Reaction ~ foo(Days) + (1|Subject)", "function or operator `foo`"),
    ("Reaction ~ I(Days %% 2) + (1|Subject)", "operator `%%`"),
    ("Reaction ~ poly(Days, Reaction, degree = 2) + (1|Subject)", "poly\\(\\) of several variables"),
    ("Reaction ~ scale(Days, center = FALSE) + (1|Subject)", "function or operator `scale`"),
    ("Reaction ~ `Days` + (1|Subject)", "backquoted names"),
    ("Reaction ~ Days[1] + (1|Subject)", "operator `\\[`"),
    ("Reaction ~ . + (Days||Subject)", "'.' together with '||'"),
    ("cbind(Reaction, Days) ~ Days + (1|Subject)", "matrix responses not implemented"),
    ("Reaction ~ Days + (1|Subject) - 1", "random-effects term not joined by `\\+`"),
    ("Reaction ~ Days + (1|Subject) + (0 + Days|Subject) - 1", "random-effects term not joined"),
])
def test_unsupported_fixed_terms_raise(formula, feature) -> None:
    with pytest.raises(NotImplementedError, match=feature):
        lFormula(formula, load("math_log"))


def test_unsupported_contrast_raises() -> None:
    with pytest.raises(NotImplementedError, match="contrast function 'contr.foo'"):
        lFormula("angle ~ recipe + (1|replicate)", load("contr_sum"), contrasts={"recipe": "contr.foo"})
