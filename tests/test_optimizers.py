"""Track P (WP-OPT): lmer() with other optimizers, start= and verbose= vs genuine,
traced R lmer() calls (tests/fixtures/optimizers/<case>/, written by
tools/gen_fixture_optimizers.R): every devfun call bitwise (as
tests/test_lmer_sleepstudy.py), the fit, devcomp, optinfo, conditions in order."""
from __future__ import annotations

import logging
import math
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from fixtures_io import read_fixture
from lme4python import lmer, lmerControl
from test_compare_refit import nan_bits
from test_lmer_sleepstudy import bits, describe, first_trace_diff
from test_random_terms import load

FX = Path(__file__).parent / "fixtures" / "optimizers"

# case -> lmer() keyword arguments, the Python spelling of the generator's call
CASES = {
    "bobyqa_sleepstudy_ml": dict(control=lmerControl(optimizer="bobyqa")),
    "bobyqa_sleepstudy_reml": dict(control=lmerControl(optimizer="bobyqa")),
    "bobyqa_penicillin_reml": dict(control=lmerControl(optimizer="bobyqa")),
    "bobyqa_singular_ml": dict(control=lmerControl(optimizer="bobyqa")),
    "bobyqa_optctrl": dict(control=lmerControl(optimizer="bobyqa",
                                               optCtrl={"rhobeg": 0.5, "rhoend": 1e-9, "npt": 6})),
    "bobyqa_maxfun": dict(control=lmerControl(optimizer="bobyqa", optCtrl={"maxfun": 20})),
}


def facts(d: Path) -> dict[str, list[str]]:
    return {l.split("\t")[0]: [v.replace("\\n", "\n") for v in l.split("\t")[1:]]
            for l in (d / "facts.txt").read_text().splitlines()}


class _Recorder(logging.Handler):
    def __init__(self, out):
        super().__init__()
        self.out = out

    def emit(self, record):
        self.out.append(f"message: {record.getMessage()}")


def run(case: str, **override):
    """lmer() traced as R's fixture case; returns (fit, trace, conditions, stdout)."""
    d = FX / case
    T, R = facts(d), read_fixture(d)
    data = dict(load(T["src"][0]))
    if "y" in R:
        data["y"] = R["y"]
    kw = {**CASES[case], **override}
    conds: list[str] = []
    rec = _Recorder(conds)
    driver.log.addHandler(rec)
    driver.TRACE = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = lambda m, *a, **k: conds.append(f"warning: {m}")
            m = lmer(T["formula"][0], data, REML=T["REML"][0] == "TRUE", **kw)
        return m, driver.TRACE, conds
    finally:
        driver.TRACE = None
        driver.log.removeHandler(rec)


def _fmt(v) -> str:
    """R's fmt(): doubles %.17g, integers as.character, vectors joined by ','."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return ",".join(_fmt(x) for x in v)
    if isinstance(v, bool):
        return str(v).upper()
    return f"{v:.17g}" if isinstance(v, float) else str(v)


def mismatches(case: str, m, trace, conds) -> list[str]:
    d = FX / case
    T, R = facts(d), read_fixture(d)
    bad = []

    def chk(name, ok):
        if not ok:
            bad.append(name)

    k = first_trace_diff(trace, R)
    chk("trace" if k is None else f"trace: {describe(trace, k, R)}", k is None)
    chk(f"conditions {conds} != {T['conditions']}", conds == T["conditions"])
    chk("fixef", bits(list(m.fixef.values())) == bits(R["fixef"]))
    chk("theta", bits(m.theta) == bits(R["theta"]))
    chk("sigma", bits(m.sigma) == bits(R["sigma"]))
    chk("logLik", bits(m.logLik) == bits(R["logLik"]))
    chk("cmp", list(m.devcomp.cmp) == T["cmp_names"]
        and nan_bits(list(m.devcomp.cmp.values())) == nan_bits(R["cmp"]))
    chk("dims", [str(v) for v in m.devcomp.dims.values()] == T["dims"])
    oi = m.optinfo
    chk("optimizer", oi.optimizer == T["optimizer"][0])
    chk(f"feval {oi.feval}", str(oi.feval if oi.feval is not None else "NA") == T["feval"][0])
    chk(f"conv.opt {oi.conv.opt}", str(oi.conv.opt) == T["conv_opt"][0])
    chk(f"message {oi.message!r}", oi.message == T["message"][0])
    chk(f"control {oi.control}", [f"{k}={_fmt(v)}" for k, v in oi.control.items()] == T["control"])
    chk(f"optwarnings {oi.warnings}", oi.warnings == T["optwarnings"])
    lc = oi.conv.lme4
    chk("lme4conv", (lc is None) == (T["lme4conv_null"][0] == "TRUE"))
    if lc is not None:
        chk("lme4conv messages", lc.messages == T["lme4conv_messages"])
        code = "NULL" if lc.code is None else [str(int(c)) for c in np.ravel(lc.code)]
        chk("lme4conv code", (code == "NULL" and T["lme4conv_code"] == ["NULL"])
            or code == T["lme4conv_code"])
    chk("val", bits(oi.val) == bits(R["optinfo_val"]))
    if "gradient" in R:
        chk("derivs", oi.derivs is not None and bits(oi.derivs.gradient) == bits(R["gradient"])
            and bits(oi.derivs.Hessian) == bits(R["Hessian"]))
    else:
        chk("derivs", oi.derivs is None)
    return bad


@lru_cache(maxsize=None)
def cached(case: str):
    return run(case)


def test_cases_cover_fixtures() -> None:
    assert sorted(CASES) == sorted(p.name for p in FX.iterdir() if p.is_dir())


@pytest.mark.parametrize("case", sorted(CASES))
def test_lmer_equals_R(case) -> None:
    m, trace, conds = cached(case)
    R = read_fixture(FX / case)
    print(f"{case}: calls ours {len(trace)}, R {len(R['trace_deviance'])}")
    assert mismatches(case, m, trace, conds) == []
