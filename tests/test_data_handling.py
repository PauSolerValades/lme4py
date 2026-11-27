"""Track K (WP-DATA): na.action, subset, weights, offset vs R
(tests/fixtures/data/<case>, written by tools/gen_fixture_data.R from genuine
lFormula()/lmer() calls with those arguments as R expressions). Data:
tests/data/<dataset>.csv (R's NA written as NA) typed per R's column classes.
Needs `make shared` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from fixtures_io import read_fixture
from lme4python import fitted, lFormula, lmer, residuals
from lme4python import inference as inf
from test_lmer_sleepstudy import bits, describe, first_trace_diff
from test_random_terms import _csc_equal, accessor_diffs

HERE = Path(__file__).parent
FX = HERE / "fixtures" / "data"
ALL = sorted(p.name for p in FX.iterdir() if (p / "facts.txt").exists())


def facts(case: str) -> dict[str, list]:
    """key -> items (TAB-separated; the literal NA -> None)."""
    out = {}
    for line in (FX / case / "facts.txt").read_text().splitlines():
        k, _, v = line.partition("\t")
        out[k] = [None if x == "NA" else x for x in v.split("\t")]
    return out


ERRORS = [c for c in ALL if "error" in facts(c)]
FITS = [c for c in ALL if c not in ERRORS]


def one(F, key) -> str:
    return "\t".join(F[key])


def load(case: str) -> dict[str, np.ndarray]:
    """The CSV typed as R read it: NA -> nan (numeric) / None (character)."""
    F = facts(case)
    with open(HERE / "data" / one(F, "data"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    classes = {k[len("col_class_"):]: one(F, k) for k in F if k.startswith("col_class_")}
    assert set(classes) == set(rows[0])
    out = {}
    for c, t in classes.items():
        vals = [r[c] for r in rows]
        if t == "numeric":
            out[c] = np.array([np.nan if v == "NA" else float(v) for v in vals])
        elif t == "integer":
            assert "NA" not in vals
            out[c] = np.array(vals, dtype=np.int64)
        else:
            out[c] = np.array([None if v == "NA" else v for v in vals], dtype=object)
    return out


def kwargs(case: str) -> dict:
    """The case's R arguments as Python ones: expressions stay R expression strings
    (DESIGN K1); na.action = na.exclude / "na.omit" -> "na.exclude" / "na.omit"."""
    F = facts(case)
    kw = {"REML": one(F, "REML") == "TRUE"}
    for k in F:
        if k.startswith("arg_"):
            name = k[4:].replace(".", "_")
            kw[name] = one(F, k).strip('"')
    return kw


def nanbits(v) -> bytes:
    """Bits with every NaN (R's NA) canonical: NA positions and the other values."""
    a = np.asarray(v, dtype="<f8")
    return bits(np.where(np.isnan(a), np.nan, a))


def r_names(m) -> list[str]:
    """names(fitted(m)) as R builds them: the frame's row names, and with
    na.exclude the omitted rows' names inserted (stats naresid.exclude)."""
    na = m.na_action
    if na is None or na.kind != "exclude":
        return list(m.row_names)
    out, it = [None] * (len(m.row_names) + len(na.omit)), iter(m.row_names)
    for pos, nm in zip(na.omit, na.names):
        out[pos - 1] = nm
    return [x if x is not None else next(it) for x in out]


def fit(case: str, **over):
    driver.TRACE = []
    try:
        F = facts(case)
        kw = {**kwargs(case), **over}
        m = lmer(one(F, "formula"), load(case) if "data" not in over else kw.pop("data"),
                 **{k: v for k, v in kw.items() if k != "data"})
        return m, [(ph, th + 0.0, d) for ph, th, d in driver.TRACE]
    finally:
        driver.TRACE = None


@pytest.fixture(scope="module")
def fits():
    cache = {}

    def get(case):
        if case not in cache:
            cache[case] = fit(case)
        return cache[case]
    return get


def lformula_mismatches(case: str, **over) -> list[str]:
    R, F = read_fixture(FX / case), facts(case)
    kw = {**kwargs(case), **over}
    lf = lFormula(one(F, "formula"), kw.pop("data", None) or load(case), **kw)
    rt = lf.reTrms
    dense = {"X": lf.X, "y": lf.y.astype(np.float64), "Lind": rt.Lind, "theta0": rt.theta,
             "lower": rt.lower}
    if "model_weights" in R or lf.weights is not None:
        dense["model_weights"] = lf.weights
    if "model_offset" in R or lf.offset is not None:
        dense["model_offset"] = lf.offset
    bad = [k for k, v in dense.items()
           if not (k in R and v is not None and v.dtype == R[k].dtype and v.shape == R[k].shape
                   and np.array_equal(v, R[k]))]
    bad += [k for k in ("Zt", "Lambdat") if not _csc_equal(getattr(rt, k), R[k])]
    na = lf.na_action
    meta = {"X_colnames": lf.X_colnames, "frame_rownames": lf.row_names,
            "na_action_class": ["NULL" if na is None else na.kind]}
    meta.update({f"levels_{i + 1}": list(f.levels) for i, f in enumerate(rt.flist.values())})
    if na is not None:
        meta.update(na_action=[str(v) for v in na.omit], na_action_names=na.names)
    bad += [k for k, v in meta.items() if F.get(k) != list(v)]
    return sorted(bad)


# ---- R cases ----------------------------------------------------------------------

@pytest.mark.parametrize("case", FITS)
def test_lformula_arrays_equal_R(case) -> None:
    assert lformula_mismatches(case) == []


@pytest.mark.parametrize("case", FITS)
def test_devfun_trace_bitwise_equal_to_R(fits, case) -> None:
    R = read_fixture(FX / case)
    m, trace = fits(case)
    k = first_trace_diff(trace, R)
    print(f"{case}: calls ours {len(trace)}, R {len(R['trace_deviance'])}")
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("case", FITS)
def test_fit_bitwise_equal_to_R(fits, case) -> None:
    R, F = read_fixture(FX / case), facts(case)
    m, _ = fits(case)
    assert list(m.fixef) == F["X_colnames"]
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"])
    assert bits(m.sigma) == bits(R["sigma"][0])
    assert bits(m.logLik) == bits(R["logLik"][0])
    # logLik(m, REML = FALSE / TRUE): devCrit, incl. ldW across criteria (NA with na.exclude)
    assert nanbits(inf.logLik(m, REML=False)) == nanbits(R["logLik_ML"])
    assert nanbits(inf.logLik(m, REML=True)) == nanbits(R["logLik_REML"])
    assert list(m.devcomp.cmp) == F["devcomp_cmp_names"]
    assert nanbits(list(m.devcomp.cmp.values())) == nanbits(R["devcomp_cmp"])
    assert list(m.devcomp.dims) == F["devcomp_dims_names"]
    assert list(m.devcomp.dims.values()) == R["devcomp_dims"].tolist()
    oi = m.optinfo
    assert oi.feval == int(R["optinfo_feval"][0])
    assert oi.conv.opt == int(R["optinfo_conv_opt"][0])
    assert oi.message == one(F, "optinfo_message")
    assert len(oi.warnings) == int(one(F, "optinfo_warnings_count"))
    assert bits(oi.val) == bits(R["optinfo_val"])
    if "optinfo_derivs_gradient" in R:
        assert bits(oi.derivs.gradient) == bits(R["optinfo_derivs_gradient"])
        assert bits(oi.derivs.Hessian) == bits(R["optinfo_derivs_Hessian"])
    else:
        assert oi.derivs is None


@pytest.mark.parametrize("case", FITS)
def test_frame_nobs_weights_equal_R(fits, case) -> None:
    R, F = read_fixture(FX / case), facts(case)
    m, _ = fits(case)
    assert inf.nobs(m) == int(one(F, "nobs"))
    assert list(inf.model_frame(m)) == F["frame_names"]
    assert m.row_names == F["frame_rownames"]
    assert bits(np.asarray(m.frame[F["frame_names"][0]], float)) == bits(R["frame_y"])
    assert nanbits(inf.weights(m)) == nanbits(R["weights_prior"])
    na = inf.na_action(m)
    assert ("NULL" if na is None else na.kind) == one(F, "na_action_class")


@pytest.mark.parametrize("case", FITS)
def test_accessors_bitwise_equal_to_R(fits, case) -> None:
    R, F = read_fixture(FX / case), facts(case)
    m, _ = fits(case)
    # fitted/residuals: NA-padded (na.exclude) and named by row names, checked here
    assert [k for k in accessor_diffs(m, R, F) if not k.startswith(("fitted", "residuals"))] == []
    assert nanbits(fitted(m)) == nanbits(R["fitted"])
    assert nanbits(residuals(m)) == nanbits(R["residuals"])
    assert r_names(m) == F["fitted_names"] == F["residuals_names"]


@pytest.mark.parametrize("case", ERRORS)
def test_errors_as_R(case) -> None:
    F = facts(case)
    kw = kwargs(case)
    if case == "weights_negative":
        kw["weights"] = load(case)["w"] - 1           # R: weights = w - 1
    with pytest.raises(ValueError) as e:
        lmer(one(F, "formula"), load(case), **kw)
    assert str(e.value) == one(F, "error")


# ---- the same R cases through Python-native inputs ------------------------------------

def test_bool_mask_subset_and_array_extras_same_fit(fits) -> None:
    """subset as a bool array, weights/offset as arrays: the R fixtures again."""
    d = load("subset_na_exclude")
    m, trace = fit("subset_na_exclude", subset=d["obs"] > 15)
    assert first_trace_diff(trace, read_fixture(FX / "subset_na_exclude")) is None
    assert r_names(m) == facts("subset_na_exclude")["fitted_names"]
    d = load("weights_na_exclude")
    _, trace = fit("weights_na_exclude", weights=d["w"])
    assert first_trace_diff(trace, read_fixture(FX / "weights_na_exclude")) is None
    d = load("offset_both")
    _, trace = fit("offset_both", offset=list(d["off"]))
    assert first_trace_diff(trace, read_fixture(FX / "offset_both")) is None


def test_unsupported_data_arguments_raise() -> None:
    d = load("na_omit")
    with pytest.raises(NotImplementedError, match="ESCALATION_K"):
        lFormula("Reaction ~ Days + (Days|Subject)", d, subset=np.arange(10))
    with pytest.raises(NotImplementedError, match="missing values"):   # R: NA rows from subset
        lFormula("Reaction ~ Days + (Days|Subject)", d, subset="Days > 2")
    with pytest.raises(NotImplementedError, match="na.pass"):
        lFormula("Reaction ~ Days + (Days|Subject)", d, na_action="na.pass")
    with pytest.raises(ValueError, match=r"variable lengths differ \(found for '\(weights\)'\)"):
        lFormula("Reaction ~ Days + (Days|Subject)", d, weights=np.ones(3))


# ---- controls: each mechanism, removed, is caught -------------------------------------

def test_control_scale_evaluated_after_subset_fails() -> None:
    """R evaluates scale(Days) on all rows, then subsets: subsetting data first
    gives another X (and so another first devfun call)."""
    d = load("subset_scale")
    keep = d["obs"] > 15
    sub = {k: v[keep] for k, v in d.items()}
    assert lformula_mismatches("subset_scale", data=sub, subset=None) == \
        ["X", "frame_rownames"]


def test_control_no_padding_fails(monkeypatch, fits) -> None:
    import lme4python.accessors as acc
    m, _ = fits("na_exclude")
    monkeypatch.setattr(acc, "napredict", lambda na, x: x)
    assert nanbits(fitted(m)) != nanbits(read_fixture(FX / "na_exclude")["fitted"])


def test_control_ldW_zero_fails(monkeypatch, fits) -> None:
    """The TD4 shortcut (ldW = 0) gives another ML logLik of a weighted REML fit."""
    m, _ = fits("weights_reml")
    monkeypatch.setattr(driver, "_r_sum", lambda x: 0.0)
    assert bits(inf.logLik(m, REML=False)) != bits(read_fixture(FX / "weights_reml")["logLik_ML"])


@pytest.mark.parametrize("case, drop", [("weights_ml", "weights"), ("offset_arg", "offset"),
                                        ("na_omit", "na_action")])
def test_control_argument_ignored_fails(case, drop) -> None:
    """Without the argument (weights, offset) or with na.fail's frame (NA rows kept
    is impossible: na.fail raises) the first devfun call differs from R's."""
    if drop == "na_action":
        with pytest.raises(ValueError, match="missing values in object"):
            fit(case, na_action="na.fail")
        return
    kw = kwargs(case)
    kw.pop(drop)
    driver.TRACE = []
    try:
        lmer(one(facts(case), "formula"), load(case), **kw)
        trace = driver.TRACE
    finally:
        driver.TRACE = None
    assert first_trace_diff(trace, read_fixture(FX / case)) == 0
