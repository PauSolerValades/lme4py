"""Track R: large models vs R (tests/fixtures/large/<case>, written by
tools/gen_fixture_large.R from genuine lmer(REML=FALSE) calls; data in
tests/data/<dataset>.csv.gz). Each case is one fit (module-scoped), checked for
the lFormula arrays (md5 of R's bytes), every devfun call, the fit, and the
CHOLMOD factor R ended with (ordering, supernodal structure, values).
Needs `make shared` and PyPI nlopt==2.11.0.

OpenBLAS threads: the factors are supernodal (BLAS), and OpenBLAS's bits depend on
its thread count, in R as here (R and we agree at 1, 4 and 128 threads; across
counts both change). The fixtures were made with 1 thread, so these tests pin 1.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from lme4python import _capi
from fixtures_io import read_fixture
from lme4python import REMLcrit, devCrit, lFormula, lmer
from test_lmer_sleepstudy import bits, describe, first_trace_diff

HERE = Path(__file__).parent
FX = HERE / "fixtures" / "large"
CASES = ["insteval", "crossed_metis", "insteval_slope"]
pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True, scope="module")
def one_blas_thread():
    """OPENBLAS_NUM_THREADS=1 as the generator ran (the core library's OpenBLAS)."""
    blas = _capi._lib                            # dlsym searches its deps (libopenblas)
    before = blas.openblas_get_num_threads()
    blas.openblas_set_num_threads(1)
    yield
    blas.openblas_set_num_threads(before)


class Categorical:
    """Duck-typed pandas Categorical (D14 I2) with R's levels; int32 codes (the
    stand-in in test_fixed_formula.py uses int8, too small for 2972 levels)."""

    def __init__(self, values, categories):
        self.categories = list(categories)
        pos = {c: k for k, c in enumerate(self.categories)}
        self.codes = np.array([pos[v] for v in values], dtype=np.int32)
        self.ordered = False

    def __len__(self):
        return len(self.codes)


def facts(case: str) -> dict[str, str]:
    return dict(line.split("\t", 1) for line in (FX / case / "facts.txt").read_text().splitlines())


def load(case: str, factor_as_str: bool = False) -> dict:
    """The case's data typed as R's columns; factors as Categorical with R's levels
    (or, for a control, as plain strings: code-point levels)."""
    F = facts(case)
    with gzip.open(HERE / "data" / F["data"], "rt", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for c, t in ((k[len("col_class_"):], v) for k, v in F.items() if k.startswith("col_class_")):
        raw = [r[c] for r in rows]
        if t == "numeric":
            out[c] = np.array(raw, dtype=np.float64)
        elif t == "integer":
            out[c] = np.array(raw, dtype=np.int64)
        else:
            assert t == "factor"
            out[c] = np.array(raw, dtype=object) if factor_as_str else Categorical(raw, F[f"levels_{c}"].split(" "))
    assert len(rows) == int(F["nrow"])
    return out


def md5(v, dtype: str) -> str:
    return hashlib.md5(np.ascontiguousarray(np.asarray(v).ravel(order="F"), dtype=dtype).tobytes()).hexdigest()


def fit_traced(case: str, data=None):
    driver.TRACE = []
    try:
        F = facts(case)
        m = lmer(F["formula"], load(case) if data is None else data, REML=F["REML"] == "TRUE")
        return m, driver.TRACE
    finally:
        driver.TRACE = None


_FITS: dict = {}


def fitted(case: str):
    if case not in _FITS:
        _FITS[case] = fit_traced(case)
    return _FITS[case]


def L_mismatches(L, R, F) -> list[str]:
    """getME(m, "L") slots that differ from R's (type, perm, md5 of the rest)."""
    bad = [k for k, v in (("L_type", L.type), ("L_perm", L.perm))
           if not np.array_equal(np.asarray(v, np.int32), R[k])]
    for k in [k[len("md5_L."):] for k in F if k.startswith("md5_L.")]:
        v = getattr(L, k)
        if v is None or md5(v, "<f8" if k == "x" else "<i4") != F[f"md5_L.{k}"]:
            bad.append(f"L.{k}")
    return bad


@pytest.mark.parametrize("case", CASES)
def test_lformula_arrays_equal_R(case) -> None:
    F = facts(case)
    lf = lFormula(F["formula"], load(case), REML=F["REML"] == "TRUE")
    rt = lf.reTrms
    got = {"X": md5(lf.X, "<f8"), "y": md5(lf.y, "<f8"), "Zt.x": md5(rt.Zt.x, "<f8"),
           "Zt.i": md5(rt.Zt.i, "<i4"), "Zt.p": md5(rt.Zt.p, "<i4"), "Lind": md5(rt.Lind, "<i4"),
           "theta0": md5(rt.theta, "<f8"), "lower": md5(rt.lower, "<f8")}
    assert [k for k, v in got.items() if F[f"md5_{k}"] != v] == []
    assert " ".join(map(str, rt.Zt.shape)) == F["Zt_dim"]
    assert " ".join(lf.X_colnames) == F["X_colnames"]
    assert " ".join(f"{g}={','.join(c)}" for g, c in rt.cnms) == F["cnms"]
    assert " ".join(map(str, rt.nl)) == F["nl"]


@pytest.mark.parametrize("case", CASES)
def test_devfun_trace_bitwise_equal_to_R(case) -> None:
    R = read_fixture(FX / case)
    m, trace = fitted(case)
    k = first_trace_diff(trace, R)
    print(f"{case}: calls ours {len(trace)}, R {len(R['trace_deviance'])}")
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("case", CASES)
def test_fit_bitwise_equal_to_R(case) -> None:
    R, F = read_fixture(FX / case), facts(case)
    m, _ = fitted(case)
    assert list(m.fixef) == F["X_colnames"].split()
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"])
    assert m.REML == (F["REML"] == "TRUE")
    for k in ("sigma", "logLik"):
        assert bits(getattr(m, k)) == bits(R[k][0]), k
    assert bits(devCrit(m, REML=False)) == bits(R["deviance"][0])
    assert bits(REMLcrit(m)) == bits(R["REMLcrit"][0])
    oi = m.optinfo
    assert oi.feval == int(R["optinfo_feval"][0])
    assert oi.conv.opt == int(R["optinfo_conv_opt"][0])
    assert oi.message == F["optinfo_message"]
    assert len(oi.warnings) == int(F["optinfo_warnings_count"])
    if F["optinfo_conv_lme4_is_null"] == "TRUE":      # R: NULL (no derivatives, no checks)
        assert oi.conv.lme4 is None and F["optinfo_conv_lme4"] == ""
    else:
        assert " | ".join(f"messages={x}" for x in oi.conv.lme4.messages) == F["optinfo_conv_lme4"]
    assert bits(oi.val) == bits(R["optinfo_val"])
    assert "optinfo_derivs_gradient" not in R and not oi.derivs   # n >= 1e4: no derivatives


@pytest.mark.parametrize("case", CASES)
def test_cholmod_factor_equal_to_R(case) -> None:
    """The final factor: ordering (AMD for insteval, METIS for the others),
    supernodal, R's permutation, and every slot incl. L@x bitwise (md5)."""
    R, F = read_fixture(FX / case), facts(case)
    L = fitted(case)[0].pp.L()
    assert L.type[0] == {"insteval": 2, "crossed_metis": 3, "insteval_slope": 3}[case] and L.type[2] == 1
    assert L_mismatches(L, R, F) == []
    cc = L.colcount.astype(float)
    assert (cc.sum(), (cc * cc).sum()) == (float(F["L_lnz"]), float(F["L_fl"]))


# ---- control: the checks above can fail ---------------------------------------------

def test_control_code_point_levels() -> None:
    """crossed_metis with the factor labels as strings (code-point levels "1" "10"
    "100" ..., D9 B2): Zt rows are reordered, so Zt, the METIS permutation and the
    factor differ from R's, and the devfun trace differs (from call #5: the first
    calls happen to give the same bits)."""
    case = "crossed_metis"
    R, F = read_fixture(FX / case), facts(case)
    data = load(case, factor_as_str=True)
    rt = lFormula(F["formula"], data, REML=False).reTrms
    assert md5(rt.Zt.i, "<i4") != F["md5_Zt.i"]
    m, trace = fit_traced(case, data)
    assert first_trace_diff(trace, R) is not None
    bad = L_mismatches(m.pp.L(), R, F)
    assert "L_perm" in bad and "L.x" in bad
