"""Track R: the C API's LME4_ERR_RUNTIME path (DESIGN D6: never run before) vs
genuine R errors (tests/fixtures/large/runtime_error/facts.txt, written by
runtimeErrors() in tools/gen_fixture_large.R). The core throws std::runtime_error
(R: Rcpp::stop / std::runtime_error); the C API returns status -2 with the
message; Python raises RuntimeError with it. Fast (sleepstudy), not marked slow.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from lme4python import _capi, lFormula, lmer, lmerControl
from lme4python.modular import CSC, merPredD
from test_shapes import load

FX = Path(__file__).parent / "fixtures" / "large" / "runtime_error"
F = dict(line.split("\t", 1) for line in (FX / "facts.txt").read_text().splitlines())
LME4_ERR_RUNTIME, LME4_ERR_ARGUMENT = -2, -1          # src/lme4_capi.h


def r_message(key: str) -> str:
    cls, msg = F[key].split(": ", 1)          # R's condition class (Rcpp::exception / std::runtime_error)
    return msg


@pytest.fixture
def statuses(monkeypatch):
    """Every nonzero C API status with lme4_last_error(), in order."""
    seen = []
    orig = _capi._check

    def spy(status):
        if status:
            seen.append((status, (_capi._lib.lme4_last_error() or b"").decode()))
        return orig(status)
    monkeypatch.setattr(_capi, "_check", spy)
    return seen


@pytest.mark.parametrize("REML", [True, False])
def test_lmer_downdated_VtV_runtime_error_as_R(REML, statuses) -> None:
    """lmer() with an exactly duplicated X column kept (check.rankX = "ignore"): R
    stops with the core's "Downdated VtV is not positive definite" while building
    pp (initializePtr), before any devfun call; so do we, via status -2."""
    assert F["lmer_formula"] == "Reaction ~ Days + Days2 + (Days | Subject)"
    data = load("intercept")                  # sleepstudy, typed as R
    data["Days2"] = data["Days"].copy()
    driver.TRACE = []
    try:
        with pytest.raises(RuntimeError) as e:
            lmer(F["lmer_formula"], data, REML=REML, control=lmerControl(check_rankX="ignore"))
        assert driver.TRACE == []             # no devfun call, as R
    finally:
        driver.TRACE = None
    msg = r_message("lmer_error_REML" if REML else "lmer_error_ML")
    assert str(e.value) == msg
    assert statuses == [(LME4_ERR_RUNTIME, msg)]


def _cancelling_pp():
    """R's merPredD$new at theta = (1, -1, 1): LamtUt[1, j] = 1 - Days_j, an explicit
    0 where Days_j = 1 (Matrix keeps the symbolic pattern; pitfall 15)."""
    lf = lFormula(F["create_formula"], load("intercept"))
    rt = lf.reTrms
    th = np.array([float(v) for v in F["create_theta"].split()])
    Lt = replace(rt.Lambdat, x=th[rt.Lind - 1])
    return merPredD(lf.X, rt.Zt, Lt, rt.Lind, th, n=lf.X.shape[0])


def _drop0(m: CSC) -> CSC:
    keep = m.x != 0
    col = np.repeat(np.arange(m.shape[1]), np.diff(m.p))[keep]
    p = np.searchsorted(col, np.arange(m.shape[1] + 1)).astype(np.int32)
    return CSC(m.x[keep].copy(), m.i[keep].copy(), p, m.shape)


def _create(pp):
    """Raw lme4_merPredDCreate: (status, last_error, out pointer)."""
    out = C.c_void_p(12345)                   # must come back NULL on failure
    st = _capi._lib.lme4_merPredDCreate(
        _capi._dm(pp.X, "X"), _capi._cs(pp.Lambdat, "Lambdat"), _capi._cs(pp.LamtUt, "LamtUt"),
        _capi._iv(pp.Lind, "Lind"), _capi._dm(pp.RZX, "RZX"), _capi._cs(pp.Ut, "Ut"),
        _capi._dv(pp.Utr, "Utr"), _capi._dm(pp.V, "V"), _capi._dm(pp.VtV, "VtV"),
        _capi._dv(pp.Vtr, "Vtr"), _capi._dv(pp.Xwts, "Xwts"), _capi._cs(pp.Zt, "Zt"),
        _capi._dv(pp.beta0, "beta0"), _capi._dv(pp.delb, "delb"), _capi._dv(pp.delu, "delu"),
        _capi._dv(pp.theta, "theta"), _capi._dv(pp.u0, "u0"), C.byref(out))
    return st, (_capi._lib.lme4_last_error() or b"").decode(), out.value


def test_create_updateLamtUt_runtime_error_as_R(statuses) -> None:
    """merPredDCreate with LamtUt's cancelling entries dropped: R's constructor
    throws std::runtime_error "logic error in updateLamtUt"; our C API returns -2,
    that message, and no handle; merPredDPtr raises RuntimeError."""
    pp = _cancelling_pp()
    assert (pp.LamtUt.x.size, int((pp.LamtUt.x == 0).sum())) == (
        int(F["create_LamtUt_nnz"]), int(F["create_LamtUt_nnz"]) - int(F["create_LamtUt_nnz_drop0"]))
    pp = replace(pp, LamtUt=_drop0(pp.LamtUt))
    assert pp.LamtUt.x.size == int(F["create_LamtUt_nnz_drop0"])
    msg = r_message("create_error")
    assert _create(pp) == (LME4_ERR_RUNTIME, msg, None)
    with pytest.raises(RuntimeError, match=f"^{msg}$"):
        _capi.merPredDPtr(pp)
    assert statuses == [(LME4_ERR_RUNTIME, msg)]


# ---- controls: the same calls succeed / fail differently without the cause ----------

def test_control_create_without_drop0() -> None:
    """The same pp with R's full LamtUt pattern constructs (status 0, a handle)."""
    pp = _cancelling_pp()
    st, err, h = _create(pp)
    assert (st, err) == (0, "") and h is not None
    _capi._lib.lme4_merPredD_free(h)


def test_control_argument_error_is_not_runtime(statuses) -> None:
    """A malformed input is LME4_ERR_ARGUMENT (-1, ValueError), not -2: the status
    checks above tell the two apart."""
    pp = _cancelling_pp()
    pp = replace(pp, Lind=pp.Lind[:-1].copy())
    with pytest.raises(ValueError):
        _capi.merPredDPtr(pp)
    assert [s for s, _ in statuses] == [LME4_ERR_ARGUMENT]


def test_control_lmer_rank_dropped() -> None:
    """With R's default check.rankX the duplicate column is dropped and the fit runs."""
    data = load("intercept")
    data["Days2"] = data["Days"].copy()
    m = lmer(F["lmer_formula"], data, REML=False)
    assert list(m.fixef) == ["(Intercept)", "Days"]
