"""Python model construction vs R's arrays (fixture sleepstudy_ml, lme4 2.0-6).

Built from tests/data/sleepstudy.csv only. Exact equality, dtype-aware.
init_* arrays the C++ core writes (during merPredD construction, initializePtr
and the one devfun call in mkLmerDevfun) are checked for shape/pattern only;
the list and its source lines: docs/tracks/TRACK_B_NOTES.md.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import CSC, lFormula, mkLmerConstruction

HERE = Path(__file__).parent
FX = read_fixture(HERE / "fixtures" / "sleepstudy_ml")
FORMULA = "Reaction ~ Days + (Days|Subject)"

# Written by the C++ core before R's capture (notes: "init_* written by C++").
PP_WRITTEN = {"Lambdat", "LamtUt", "Ut", "RZX", "V", "VtV", "Utr", "Vtr", "Xwts",
              "delb", "delu", "theta"}
PP_EXACT = {"X", "Zt", "Lind", "beta0", "u0"}
RESP_WRITTEN = {"mu", "wtres"}
RESP_EXACT = {"y", "weights", "offset", "sqrtXwt", "sqrtrwt", "REML"}


def load_sleepstudy() -> dict[str, np.ndarray]:
    with open(HERE / "data" / "sleepstudy.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return {"Reaction": np.array([float(r["Reaction"]) for r in rows]),
            "Days": np.array([float(r["Days"]) for r in rows]),
            "Subject": np.array([r["Subject"] for r in rows])}


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def _same_csc(m: CSC, ref: dict, values: bool) -> bool:
    return (m.shape == ref["shape"] and _same(m.i, ref["i"]) and _same(m.p, ref["p"])
            and m.x.dtype == ref["x"].dtype and m.x.shape == ref["x"].shape
            and (not values or _same(m.x, ref["x"])))


def _check(name: str, ours, ref, values: bool) -> bool:
    if isinstance(ours, CSC):
        return _same_csc(ours, ref, values)
    if values:
        return _same(ours, ref)
    return ours.dtype == ref.dtype and ours.shape == ref.shape


def mismatches(data: dict) -> list[str]:
    """Names of every compared array that differs from R's fixture."""
    lf = lFormula(FORMULA, data, REML=False)
    pp, resp = mkLmerConstruction(lf)
    rt = lf.reTrms
    checks = [("X", lf.X, FX["X"], True), ("y", lf.y, FX["y"], True),
              ("Zt", rt.Zt, FX["Zt"], True), ("Lambdat", rt.Lambdat, FX["Lambdat"], True),
              ("Lind", rt.Lind, FX["Lind"], True), ("theta0", rt.theta, FX["theta0"], True),
              ("lower", rt.lower, FX["lower"], True)]
    for f in PP_WRITTEN | PP_EXACT:
        checks.append((f"init_pp_{f}", getattr(pp, f), FX[f"init_pp_{f}"], f in PP_EXACT))
    for f in RESP_WRITTEN | RESP_EXACT:
        checks.append((f"init_resp_{f}", getattr(resp, f), FX[f"init_resp_{f}"], f in RESP_EXACT))
    return sorted(n for n, ours, ref, values in checks if not _check(n, ours, ref, values))


def test_every_fixture_array_is_checked() -> None:
    init = {k for k in FX if k.startswith(("init_pp_", "init_resp_"))}
    assert init == {f"init_pp_{f}" for f in PP_WRITTEN | PP_EXACT} | \
                   {f"init_resp_{f}" for f in RESP_WRITTEN | RESP_EXACT}


def test_matches_R() -> None:
    assert mismatches(load_sleepstudy()) == []


def test_buffers_fresh_and_column_major() -> None:
    lf = lFormula(FORMULA, load_sleepstudy(), REML=False)
    pp, _ = mkLmerConstruction(lf)
    for f in ("X", "RZX", "V", "VtV"):
        assert getattr(pp, f).flags.f_contiguous, f      # pitfall 2
    pp.Lambdat.x[:] = -1.0                               # the core writes here (setTheta)
    assert list(lf.reTrms.Lambdat.x[:3]) == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("col, k, value, expect", [
    # a nonzero Days: values only, so pattern-only checks (LamtUt, Ut) still pass
    ("Days", 5, 5.000000001, ["X", "Zt", "init_pp_X", "init_pp_Zt"]),
    # a zero Days made nonzero: Zt gains a stored entry, so every pattern changes
    ("Days", 0, 1e-300, ["X", "Zt", "init_pp_LamtUt", "init_pp_Ut", "init_pp_X", "init_pp_Zt"]),
    ("Reaction", 7, 0.0, ["init_resp_y", "y"]),
])
def test_control_perturbed_input_fails(col, k, value, expect) -> None:
    data = load_sleepstudy()
    data[col] = data[col].copy()
    data[col][k] = value
    assert mismatches(data) == expect


# Track F: (Days||Subject), (1|Subject), a second term, a factor fixed effect and
# g1:g2 grouping became supported (tests/test_shapes.py) and left this list.
# Track I: Days*Subject, 0 + Days and log(Days) left it (fixed-part formulas,
# tests/test_fixed_formula.py); log(Days) has -Inf, R stops in qr() (below).
# Track K: "~ Days + (Days|Subject)" is R's check.formula.LHS error now (test_data_handling.py)
@pytest.mark.parametrize("formula", [
    "Reaction ~ Days + diag(Days||Subject)",   # diag(Days|Subject) ported by Track J
])
def test_wrong_shapes_raise(formula) -> None:
    with pytest.raises(NotImplementedError, match="not implemented"):
        lFormula(formula, load_sleepstudy(), REML=False)


def test_unsupported_inputs_raise() -> None:
    data = load_sleepstudy()
    with pytest.raises(ValueError, match=r"^NA/NaN/Inf in foreign function call \(arg 1\)$"):
        lFormula("Reaction ~ log(Days) + (Days|Subject)", data)   # R's message (checked by hand)
    with pytest.raises(ValueError, match="No random effects terms"):   # R stop()s too
        lFormula("Reaction ~ Days", data)
    # factors in random terms are ported (Track J); this one is R's own error
    with pytest.raises(ValueError, match=r"number of observations \(=180\) <= number of random effects \(=180\)"):
        lFormula("Reaction ~ Subject + (Subject|Days)", data)
    data["Days"] = data["Days"].copy()
    data["Days"][3] = np.nan
    # Track K ported na.action (R's default na.omit drops the row; vs R: test_data_handling)
    assert lFormula(FORMULA, data, REML=False).X.shape == (179, 2)
    with pytest.raises(ValueError, match="^missing values in object$"):   # R's na.fail
        lFormula(FORMULA, data, REML=False, na_action="na.fail")


def test_integer_grouping_column_same_arrays() -> None:
    # R: read.csv gives an integer Subject; lFormula's X and Zt are identical() (notes)
    data = load_sleepstudy()
    data["Subject"] = data["Subject"].astype(np.int64)
    assert mismatches(data) == []


def test_LamtUt_keeps_cancelled_entries() -> None:
    # R (notes): Days - 0.5 makes 1*1 + 2*(-0.5) = 0 in Lambdat %*% Ut; Matrix keeps
    # them: Zt nnz 360, LamtUt nnz 360 with 18 stored zeros.
    data = load_sleepstudy()
    data["Days"] = data["Days"] - 0.5
    pp, _ = mkLmerConstruction(lFormula(FORMULA, data, REML=False))
    assert pp.Zt.x.size == 360 and pp.LamtUt.x.size == 360
    assert np.count_nonzero(pp.LamtUt.x == 0) == 18


@pytest.mark.parametrize("tag", ["t0", "hat"])
def test_LamtUt_values_at_theta(tag) -> None:
    # The core's updateLamtUt result, recomputed with our product: R's LamtUt_<tag>
    from lme4python.modular import _csc_matmul
    pp, _ = mkLmerConstruction(lFormula(FORMULA, load_sleepstudy(), REML=False))
    pp.Lambdat.x[:] = FX[f"theta_{tag}"][pp.Lind - 1]
    assert _same_csc(_csc_matmul(pp.Lambdat, pp.Ut), FX[f"LamtUt_{tag}"], values=True)


_G3 = np.repeat(np.arange(3), 4)


@pytest.mark.parametrize("data, err, msg", [
    # outcomes observed in R (lFormula + mkLmerDevfun, lme4 2.0-6; notes "R checks")
    (dict(y=np.arange(6.) ** 2, x=np.arange(6.), g=np.zeros(6)), ValueError, "> 1 sampled level"),
    (dict(y=np.arange(6.) ** 2, x=np.arange(6.), g=np.arange(6)), ValueError, r"problems: g\)"),
    (dict(y=np.arange(6.) ** 2, x=np.arange(6.), g=np.repeat(np.arange(3), 2)), ValueError,
     r"number of observations \(=6\) <= number of random effects \(=6\) for term \(x \| g\)"),
    (dict(y=np.array(["a"] * 12), x=np.arange(12.), g=_G3), ValueError, "response must be numeric"),
    (dict(y=np.r_[np.inf, np.arange(11.)], x=np.arange(12.), g=_G3), ValueError, "NA/NaN/Inf in 'y'"),
    # (a constant x: R drops the column with a message; ported by Track K, tests/test_data_handling.py)
])
def test_R_checks(data, err, msg) -> None:
    with pytest.raises(err, match=msg):
        mkLmerConstruction(lFormula("y ~ x + (x|g)", data, REML=False))


def test_scale_warning_as_R() -> None:
    with pytest.warns(UserWarning, match="very different scales"):
        lFormula("y ~ x + (x|g)", dict(y=np.arange(12.) ** 2, x=np.arange(12.) * 1e4, g=_G3),
                 REML=False)
