"""Track P item 5: allFit(m) vs genuine R allFit() (tests/fixtures/optimizers/allfit_*,
tools/gen_fixture_optimizers.R): every fit R's allFit made with an optimizer we have
(bitwise: fixef, theta, logLik, sigma, sdcor, optinfo), summary.allFit's table, the
verbose lines and print.allFit's text, all rows incl. nlminbwrap (ported by Track S;
enabled at the S merge)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import pytest

from fixtures_io import read_fixture
from lme4python import lmer, lmerControl
from lme4python.allfit import allFit, print_allFit, summary_allFit
from lme4python.inference import logLik
from lme4python.accessors import VarCorr
from test_lmer_sleepstudy import bits
from test_optimizers import FX, _fmt, capture_stdout, facts
from test_random_terms import load

CONTROL = {"allfit_control_ml": lmerControl(optimizer="bobyqa", calc_derivs=False,
                                             optCtrl={"xtol_rel": 1e-6, "maxfun": 500})}
CASES = sorted(p.name for p in FX.iterdir() if p.name.startswith("allfit_"))


@lru_cache(maxsize=None)
def run(case: str, **kw):
    T = facts(FX / case)
    ctrl = {"control": CONTROL[case]} if case in CONTROL else {}
    m = lmer(T["formula"][0], load(T["src"][0]), REML=T["REML"][0] == "TRUE", **ctrl)
    out: list[str] = []
    with capture_stdout(out):
        af = allFit(m, **kw)
    return af, out[0], T, read_fixture(FX / case)


def mismatches(case: str, af, out, T, R) -> list[str]:
    bad = []

    def chk(name, ok):
        if not ok:
            bad.append(name)

    rnames = T["fit_names"]
    chk("fit names", list(rnames) == list(af.fits))
    want = "".join(l + "\n" for l in (FX / case / "verbose.txt").read_text().splitlines())
    chk(f"verbose {out!r}", out == want)
    for i, name in enumerate(rnames, 1):
        if name not in af.fits:
            continue
        f, k = af.fits[name], f"fit{i}_"
        chk(f"{name} optCtrl", [f"{a}={_fmt(v)}" for a, v in af.optCtrl[name].items()]
            == T[k + "optCtrl"])
        chk(f"{name} fixef", bits(list(f.fixef.values())) == bits(R[k + "fixef"]))
        chk(f"{name} theta", bits(f.theta) == bits(R[k + "theta"]))
        chk(f"{name} logLik", bits(float(logLik(f))) == bits(R[k + "logLik"]))
        chk(f"{name} sigma", bits(f.sigma) == bits(R[k + "sigma"]))
        chk(f"{name} sdcor", bits(VarCorr(f).as_data_frame()["sdcor"]) == bits(R[k + "sdcor"]))
        oi = f.optinfo
        # R NA_integer_ (nlminbwrap's feval) is None here (D10 TD2: integer NA -> None)
        chk(f"{name} optinfo", [oi.optimizer, "NA" if oi.feval is None else str(oi.feval),
                                str(oi.conv.opt), oi.message]
            == T[k + "optinfo"])
        chk(f"{name} control", [f"{a}={_fmt(v)}" for a, v in oi.control.items()] == T[k + "control"])
        lc = oi.conv.lme4
        chk(f"{name} lme4conv", (lc.messages if lc is not None else []) == T[k + "lme4conv_messages"])
    s = summary_allFit(af)
    rows = list(range(len(rnames)))
    chk("which_OK", list(s.which_OK.values()) == [T["which_OK"][i] == "TRUE" for i in rows])
    chk("fixef names", s.fixef_names == T["fixef_colnames"])
    chk("sdcor names", s.sdcor_names == T["sdcor_names"])
    chk("theta names", s.theta_names == T["theta_colnames"])
    chk("summary fixef", bits(s.fixef) == bits(R["fixef"][rows]))
    chk("summary sdcor", bits(s.sdcor) == bits(R["sdcor"][rows]))
    chk("summary theta", bits(s.theta) == bits(R["theta"][rows]))
    chk("summary llik", bits(list(s.llik.values())) == bits(R["llik"][rows]))
    # NA-aware: R's NA (NaN payload 1954) must be missing here; the rest bitwise
    fe = np.array([np.nan if v is None else v for v in s.feval.values()], dtype=float)
    rf = R["feval"][rows]
    chk("summary feval", np.array_equal(np.isnan(fe), np.isnan(rf))
        and bits(fe[~np.isnan(fe)]) == bits(rf[~np.isnan(rf)]))
    return bad


@pytest.mark.parametrize("case", CASES)
def test_allfit_equals_R(case) -> None:
    assert mismatches(case, *run(case)) == []


@pytest.mark.parametrize("case", CASES)
def test_print_allfit_as_R(case) -> None:
    """print.allFit text vs R's print of R's own fits (all optimizers, incl.
    nlminbwrap), without R's ``data:`` line (DESIGN H6)."""
    r = [l for l in (FX / case / "print.txt").read_text().splitlines(True)
         if not l.startswith("data: ")]
    assert print_allFit(run(case)[0]) == "".join(r)


@pytest.mark.parametrize("kw", [dict(maxfun=1e4), dict(start_from_mle=False)])
def test_control_allfit_arguments_are_detected(kw) -> None:
    """Controls: allFit's maxfun reaches every optCtrl; start_from_mle changes the fits."""
    bad = mismatches("allfit_sleepstudy_reml", *run("allfit_sleepstudy_reml", **kw))
    print(kw, bad[:3])
    assert bad
