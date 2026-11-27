"""Track F: more model shapes vs R (tests/fixtures/shapes/<case>, written by
tools/gen_fixture_shapes.R from genuine lFormula()/lmer(REML=FALSE) calls).
Data: tests/data/<dataset>.csv, typed per R's column classes (facts.txt).
Needs `make shared` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from fixtures_io import read_fixture
from lme4python import lFormula, lmer
from test_lmer_sleepstudy import bits, describe, first_trace_diff

HERE = Path(__file__).parent
FX = HERE / "fixtures" / "shapes"
CASES = ["intercept", "dyestuff", "penicillin", "pastes", "doublebar", "cake"]
_TYPES = {"numeric": np.float64, "integer": np.int64, "factor": str, "character": str}


def facts(case: str) -> dict[str, str]:
    return dict(line.split("\t", 1) for line in (FX / case / "facts.txt").read_text().splitlines())


def load(case: str) -> dict[str, np.ndarray]:
    """The case's CSV, each column typed as R's class (facts col_class_*)."""
    f = facts(case)
    with open(HERE / "data" / f["data"], newline="") as fh:
        rows = list(csv.DictReader(fh))
    classes = {k[len("col_class_"):]: v for k, v in f.items() if k.startswith("col_class_")}
    assert set(classes) == set(rows[0])
    return {c: np.array([r[c] for r in rows]).astype(_TYPES[t]) for c, t in classes.items()}


def _csc_equal(m, ref) -> bool:
    return (m.shape == ref["shape"] and all(
        getattr(m, k).dtype == ref[k].dtype and np.array_equal(getattr(m, k), ref[k])
        for k in ("x", "i", "p")))


def lformula_mismatches(case: str, formula: str | None = None, data=None) -> list[str]:
    """Names of lFormula arrays/metadata that differ from R's."""
    R, F = read_fixture(FX / case), facts(case)
    lf = lFormula(formula or F["formula"], load(case) if data is None else data, REML=False)
    rt = lf.reTrms
    dense = {"X": lf.X, "y": lf.y.astype(np.float64), "Lind": rt.Lind, "theta0": rt.theta,
             "lower": rt.lower}
    bad = [k for k, v in dense.items()
           if not (v.dtype == R[k].dtype and v.shape == R[k].shape and np.array_equal(v, R[k]))]
    bad += [k for k in ("Zt", "Lambdat") if not _csc_equal(getattr(rt, k), R[k])]
    meta = {"X_colnames": " ".join(lf.X_colnames),
            "cnms": " ".join(f"{g}={','.join(c)}" for g, c in rt.cnms),
            "flist": " ".join(rt.flist), "nl": " ".join(map(str, rt.nl))}
    meta.update({f"levels_{k}": " ".join(v.levels) for k, v in rt.flist.items()})
    bad += [k for k, v in meta.items() if F.get(k) != v]
    return sorted(bad)


def fit_traced(case: str, formula: str | None = None, data=None):
    driver.TRACE = []
    try:
        m = lmer(formula or facts(case)["formula"], load(case) if data is None else data,
                 REML=False)
        return m, driver.TRACE
    finally:
        driver.TRACE = None


@pytest.mark.parametrize("case", CASES)
def test_lformula_arrays_equal_R(case) -> None:
    assert lformula_mismatches(case) == []


@pytest.mark.parametrize("case", CASES)
def test_devfun_trace_bitwise_equal_to_R(case) -> None:
    R = read_fixture(FX / case)
    m, trace = fit_traced(case)
    k = first_trace_diff(trace, R)
    print(f"{case}: calls ours {len(trace)}, R {len(R['trace_deviance'])}")
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("case", CASES)
def test_fit_bitwise_equal_to_R(case) -> None:
    R, F = read_fixture(FX / case), facts(case)
    m, _ = fit_traced(case)
    assert list(m.fixef) == F["X_colnames"].split()
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"])
    for k in ("sigma", "logLik", "deviance"):
        assert bits(getattr(m, k)) == bits(R[k][0]), k
    oi = m.optinfo
    assert oi.feval == int(R["optinfo_feval"][0])
    assert oi.conv.opt == int(R["optinfo_conv_opt"][0])
    assert oi.message == F["optinfo_message"]
    assert len(oi.warnings) == int(F["optinfo_warnings_count"])
    assert " | ".join(f"messages={x}" for x in oi.conv.lme4.messages) == F["optinfo_conv_lme4"]
    assert bits(oi.val) == bits(R["optinfo_val"])
    assert bits(oi.derivs.gradient) == bits(R["optinfo_derivs_gradient"])
    assert bits(oi.derivs.Hessian) == bits(R["optinfo_derivs_Hessian"])


# ---- same arrays by another route (R facts checked in the generator) ------------

def test_term_order_irrelevant_as_R() -> None:
    """mkReTrms orders terms by decreasing nl (rev(order(nl))); R gives identical
    arrays for the swapped formula (checked in tools/gen_fixture_shapes.R)."""
    assert lformula_mismatches("penicillin", "diameter ~ 1 + (1|sample) + (1|plate)") == []
    assert lformula_mismatches("penicillin", "diameter ~ (1 | plate) + 1 + (1|sample)") == []


def test_tied_term_order_as_R() -> None:
    """rev(order(nl)) with ties: nl = 5, 10, 5 -> b, c, a (R, generator)."""
    i = np.arange(100)
    d = {"y": np.sin(i + 1.0), "a": i // 20 + 1, "b": i % 10 + 1, "c": i % 5 + 1}
    rt = lFormula("y ~ (1|a) + (1|b) + (1|c)", d, REML=False).reTrms
    assert [g for g, _ in rt.cnms] == ["b", "c", "a"]


def test_rank_deficient_X_not_ported() -> None:
    # R drops a column with a message (generator checks it); we raise
    data = load("cake")
    data["temp2"] = 2 * data["temp"]
    with pytest.raises(NotImplementedError, match="rank-deficient"):
        lFormula("angle ~ recipe + temp + temp2 + (1|replicate)", data, REML=False)


_x = np.arange(1.0, 11.0)


@pytest.mark.parametrize("X, rank", [
    # R: qr(X, tol = 1e-7, LAPACK = FALSE)$rank (R 4.5.3, run by hand; notes)
    (np.c_[np.ones(10), _x, 2 * _x + 1], 2),
    (np.c_[np.ones(10), np.r_[np.full(9, 3.0), 3 + 1e-8]], 1),
    (np.c_[np.ones(10), np.r_[np.full(9, 3.0), 3 + 1e-5]], 2),
    (np.c_[np.zeros(10), np.ones(10), _x], 2),
    (np.c_[_x, np.ones(10), np.zeros(10), _x ** 2], 3),
])
def test_dqrdc2_rank_as_R(X, rank) -> None:
    from lme4python.modular import dqrdc2_rank
    assert dqrdc2_rank(X) == rank


def test_interaction_with_too_many_levels_as_R() -> None:
    with pytest.raises(ValueError, match=r"must be < number of observations \(problems: Subject:Days\)$"):
        lFormula("Reaction ~ Days + (Days|Subject:Days)", load("intercept"), REML=False)


# ---- controls: each mechanism, when wrong, is detected ---------------------------

@pytest.mark.parametrize("case", ["intercept", "dyestuff", "penicillin", "cake"])
def test_control_start_values_skipped(case, monkeypatch) -> None:
    """mkLmerDevfun's (1|f) start-value branch: skipping it (var() -> NA makes
    v.e NA) starts at theta = 1 and the first devfun call differs."""
    monkeypatch.setattr(driver, "_r_var", lambda x: float("nan"))
    _, trace = fit_traced(case)
    assert first_trace_diff(trace, read_fixture(FX / case)) == 0


@pytest.mark.parametrize("case", ["intercept", "penicillin", "cake"])
def test_control_numpy_mean_var(case, monkeypatch) -> None:
    """R's mean()/var() accumulate in 80-bit long double, two passes; numpy's
    pairwise double sums give other last bits and another start theta
    (dyestuff happens to agree, so it is not a control)."""
    monkeypatch.setattr(driver, "_r_var", lambda x: float(np.var(np.asarray(x, float), ddof=1)))
    monkeypatch.setattr(driver, "_r_mean", lambda x: float(np.mean(x)))
    _, trace = fit_traced(case)
    assert first_trace_diff(trace, read_fixture(FX / case)) == 0


def test_control_start_values_forced(monkeypatch) -> None:
    """Pastes: v.e = var(y) - sum(v) < 0, so R keeps theta = 1 (its first devfun
    call is at (1, 1)). Forcing the branch (sum(v) -> 0) changes call 0."""
    monkeypatch.setattr(driver, "_r_sum", lambda x: 0.0)
    _, trace = fit_traced("pastes")
    assert first_trace_diff(trace, read_fixture(FX / "pastes")) == 0


def test_control_level_order() -> None:
    """D9 B2: replicate as strings sorts "1" < "10" < "2" (code point); R's
    levels are 1..15, so Zt rows and the whole fit differ."""
    data = load("cake")
    data["replicate"] = data["replicate"].astype(str)
    assert lformula_mismatches("cake", data=data) == ["Zt", "levels_replicate"]
    _, trace = fit_traced("cake", data=data)
    assert first_trace_diff(trace, read_fixture(FX / "cake")) is not None


def test_control_treatment_contrasts() -> None:
    """Relabelling recipe A -> D moves the baseline level: X and its names differ."""
    data = load("cake")
    data["recipe"] = np.where(data["recipe"] == "A", "D", data["recipe"])
    assert lformula_mismatches("cake", data=data) == ["X", "X_colnames"]


@pytest.mark.parametrize("formula, expect", [
    # missing nested term: only the interaction
    ("strength ~ 1 + (1|cask:batch)",
     ["Lambdat", "Lind", "Zt", "cnms", "flist", "lower", "nl", "theta0"]),
    # interaction with the factors swapped: %i% orders levels by the first factor
    ("strength ~ 1 + (1|batch:cask) + (1|batch)",
     ["Zt", "cnms", "flist", "levels_batch:cask"]),
    ("strength ~ 1 + (1|cask/batch)",
     ["Lambdat", "Lind", "Zt", "cnms", "flist", "levels_batch:cask", "levels_cask", "nl"]),
])
def test_control_nested_expansion(formula, expect) -> None:
    assert lformula_mismatches("pastes", formula) == expect


def test_control_double_bar() -> None:
    """(Days|Subject) instead of (Days||Subject): one correlated term."""
    assert lformula_mismatches("doublebar", "Reaction ~ Days + (Days|Subject)") == \
        ["Lambdat", "Lind", "Zt", "cnms", "lower", "nl", "theta0"]


# ---- shapes still not supported ---------------------------------------------------

@pytest.mark.parametrize("formula, feature", [
    # diag(Days|Subject): ported by Track J; || inside a special is not
    ("Reaction ~ Days + diag(Days||Subject)", r"`\|\|` inside diag\(\)"),
    ("Reaction ~ Days + (Days|Subject*Days)", "grouping-factor expression"),
    # (Subject|Days): factors in random terms ported by Track J (tests/test_random_terms.py)
    ("Reaction ~ Days + (Days:Days|Subject)", "interaction / nesting operators in random-effects term"),
    ("Reaction ~ Days - 1 + (1|Subject)", "removing the intercept"),
    ("Reaction ~ 0 + Days + (1|Subject)", "removing the intercept"),
    ("Reaction ~ Days:Subject + (1|Subject)", "interaction / nesting operators"),
    ("log(Reaction) ~ Days + (1|Subject)", "function calls"),
    ("Reaction ~ Days + offset(Days) + (1|Subject)", "function calls"),
])
def test_unsupported_shapes_raise(formula, feature) -> None:
    with pytest.raises(NotImplementedError, match=feature):
        lFormula(formula, load("intercept"), REML=False)
