"""Track Q: follow-ups vs genuine R (tests/fixtures/followups/<case>, written by
tools/gen_fixture_followups.R). influence() and what builds on it (dfbeta,
dfbetas, cooks.distance of the influence object): every value bitwise.
Needs `make shared`."""
from __future__ import annotations

import csv
import io
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import lmer
from lme4python.diagnostics import (InfluenceMerMod, cooks_distance, dfbeta, dfbetas, hatvalues,
                                    influence)

HERE = Path(__file__).parent
FX = HERE / "fixtures" / "followups"
INFL = sorted(p.name for p in FX.iterdir() if p.name.startswith("infl_"))


def facts(case: str) -> dict[str, list[str]]:
    out = {}
    for line in (FX / case / "facts.txt").read_text().splitlines():
        k, _, v = line.partition("\t")
        out[k] = v.split("\t") if v else []
    return out


def load(case: str) -> dict[str, np.ndarray]:
    """The CSV typed as R read it (R's NA -> nan / None)."""
    F = facts(case)
    with open(HERE / "data" / F["data"][0], newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for k, (t,) in ((k, v) for k, v in F.items() if k.startswith("col_class_")):
        c = k[len("col_class_"):]
        vals = [r[c] for r in rows]
        if t == "numeric":
            out[c] = np.array([np.nan if v == "NA" else float(v) for v in vals])
        elif t == "integer":
            out[c] = np.array(vals, dtype=np.int64)
        else:
            out[c] = np.array([None if v == "NA" else v for v in vals], dtype=object)
    return out


def fit(case: str, data=None):
    F = facts(case)
    kw = {k[4:].replace(".", "_"): v[0] for k, v in F.items() if k.startswith("arg_")}
    return lmer(F["formula"][0], load(case) if data is None else data,
                REML=F["REML"] == ["TRUE"], **kw)


def bits(v) -> bytes:
    a = np.asarray(v, dtype="<f8")
    return np.where(np.isnan(a), np.nan, a).tobytes()


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype="<f8"), np.asarray(b, dtype="<f8")
    if a.ndim == 0:                                 # an R scalar is a length-1 vector
        a = a.reshape(1)
    return a.shape == b.shape and bits(a) == bits(b)


@lru_cache(maxsize=None)
def infl_case(case: str):
    F = facts(case)
    m = fit(case)
    log, buf = logging.getLogger("lme4python"), io.StringIO()
    h = logging.StreamHandler(buf)
    log.addHandler(h)
    try:
        inf = influence(m, groups=F["groups_arg"][0] if "groups_arg" in F else None)
    finally:
        log.removeHandler(h)
    return m, inf, buf.getvalue(), read_fixture(FX / case), F


@pytest.mark.parametrize("case", INFL)
def test_influence(case) -> None:
    m, inf, msgs, R, F = infl_case(case)
    assert same(list(m.fixef.values()), R["fixef"]) and same(m.theta, R["theta"])
    assert list(inf.fixed_effects) == F["fixed_names"]
    assert same(list(inf.fixed_effects.values()), R["fixed"])
    assert same(inf.fixed_effects_sub, R["fixed_sub"])
    assert list(inf.var_cov_comps) == F["vc_names"]
    assert same(list(inf.var_cov_comps.values()), R["vc"])
    assert same(inf.var_cov_comps_sub, R["vc_sub"])
    assert same(inf.vcov, R["vcov"])
    # R: p x p x n (column-major); ours n x p x p
    assert bits(np.transpose(inf.vcov_sub, (1, 2, 0)).reshape(-1, order="F")) == bits(
        R["vcov_sub"].reshape(-1, order="F"))
    assert inf.groups == F["groups"][0]
    num = F["deleted_class"] == ["numeric"]
    assert [None if d is None else (float(d) if num else d) for d in inf.deleted] == [
        None if d == "NA" else (float(d) if num else d) for d in F["deleted"]]
    assert np.array_equal(inf.converged, R["converged"].astype(bool))
    assert same(inf.function_evals, R["function_evals"])
    assert msgs.splitlines() == [s.replace("\\n", "\n") for s in F["messages"]]


@pytest.mark.parametrize("case", INFL)
def test_influence_derived(case) -> None:
    """dfbeta (fixed, var.cov), dfbetas (R's error for p = 1), cooks.distance."""
    _, inf, _, R, F = infl_case(case)
    assert same(dfbeta(inf), R["dfbeta_fixed"])
    assert same(dfbeta(inf, which="var.cov"), R["dfbeta_varcov"])
    if "dfbetas_error" in F:
        with pytest.raises(ValueError, match=F["dfbetas_error"][0]):
            dfbetas(inf)
    else:
        assert same(dfbetas(inf), R["dfbetas"])
    assert same(cooks_distance(inf), R["cooks"])


def test_influence_hat_only() -> None:
    m, *_ = infl_case("infl_ss_subject")
    R = read_fixture(FX / "infl_ss_subject")
    h = influence(m, do_coef=False)
    assert isinstance(h, InfluenceMerMod) and h.fixed_effects is None
    assert same(h.hat, R["hat"]) and same(hatvalues(m), R["hat"])
    with pytest.raises(IndexError):
        dfbeta(h)


def test_influence_controls() -> None:
    """Controls: the refits must start at the fit's theta (R's start = list(theta =)),
    and cooks.distance must use R's BLAS order; each change is visible in the output."""
    import lme4python.diagnostics as D
    case = "infl_ss_subject"
    m, inf, _, R, F = infl_case(case)
    # start at a different theta: the refits take another path
    other = influence(m, groups="Subject", start={"theta": m.theta * (1 + 1e-3)})
    assert not same(other.fixed_effects_sub, R["fixed_sub"])
    assert not same(other.function_evals, R["function_evals"])
    # numpy's inv + @ instead of R's dgesv + dgemv: 5 of 18 values differ
    db = dfbeta(inf)
    n, p = db.shape
    vi = (n - p) / (n * p) * np.linalg.inv(inf.vcov)
    alt = np.array([db[k] @ vi @ db[k] for k in range(n)])
    assert same(D.cooks_distance(inf), R["cooks"]) and not same(alt, R["cooks"])


def test_start_skips_intercept_start_values() -> None:
    """R's mkLmerDevfun: the (1|f) start values only when start is NULL (the
    Dyestuff refits in influence() pass start = list(theta =)). Both ways vs R."""
    from lme4python.driver import mkLmerDevfun
    from lme4python.modular import lFormula
    case = "infl_dyestuff"
    m, *_ = infl_case(case)
    R, F = read_fixture(FX / case), facts(case)
    lf = lambda: lFormula(F["formula"][0], load(case), REML=True)     # noqa: E731
    assert same(mkLmerDevfun(lf()).rho.pp.theta, R["init_theta_nostart"])
    assert same(mkLmerDevfun(lf(), start={"theta": m.theta}).rho.pp.theta, R["init_theta_start"])
    assert not same(R["init_theta_start"], R["init_theta_nostart"])     # the check can fail


def _logged(fn):
    log, buf = logging.getLogger("lme4python"), io.StringIO()
    h = logging.StreamHandler(buf)
    log.addHandler(h)
    try:
        out = fn()
    finally:
        log.removeHandler(h)
    return out, buf.getvalue()


def test_start() -> None:
    """lmer(start=) as R's getStart: numeric par, list(par, theta) with R's
    message, R's error messages."""
    from lme4python.compare import update
    case = "start_ss"
    R, F = read_fixture(FX / case), facts(case)
    m = fit(case)
    m1 = update(m, start=R["start_num"])
    assert same(m1.theta, R["num_theta"]) and same(list(m1.fixef.values()), R["num_fixef"])
    assert m1.optinfo.feval == int(R["num_feval"][0])
    assert not same(m.theta, R["num_theta"])                     # another start, other bits
    m2, msg = _logged(lambda: update(m, start={"par": R["start_num"], "theta": [1.0, 0.0, 1.0]}))
    assert same(m2.theta, R["num_theta"])
    assert msg == F["both_messages"][0].replace("\\n", "\n")
    for key, s in (("err_fixef", {"fixef": 1.0}), ("err_two", {"a": 1.0, "b": 2.0}),
                   ("err_length", [1.0, 2.0])):
        with pytest.raises(ValueError) as e:
            update(m, start=s)
        assert str(e.value) == F[key][0]


# ---- item 2: predict(m, newdata) with NA (na.pass) and categorical columns ---------------

class Categorical:
    """Duck-typed pandas Categorical (no pandas dependency, D9 B2); code -1 = NA."""

    def __init__(self, values, categories, ordered=False):
        self.categories = list(categories)
        self.codes = np.array([-1 if v is None else self.categories.index(v) for v in values],
                              dtype=np.int8)
        self.ordered = ordered

    def __len__(self):
        return len(self.codes)


PRED = sorted(p.name for p in FX.iterdir() if p.name.startswith("pred_"))


def newdata(F, s: str, R) -> dict:
    out = {}
    for k in F:
        if not k.startswith(f"ndclass_{s}_"):
            continue
        c = k[len(f"ndclass_{s}_"):]
        cls = F[k][0]
        if cls == "numeric":                # R doubles: binary, exact
            out[c] = R[f"nd_{s}_{c}"]
            continue
        vals = [None if v == "NA" else v for v in F[f"nd_{s}_{c}"]]
        if cls == "integer":                # an R integer NA has no numpy int: double
            out[c] = np.array([np.nan if v is None else float(v) for v in vals])
        elif cls == "factor":
            out[c] = Categorical(vals, F[f"ndlevels_{s}_{c}"])
        else:
            out[c] = np.array(vals, dtype=object)
    return out


def call_args(items: list[str]) -> dict:
    import math
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        out[k.replace(".", "_")] = {"TRUE": True, "FALSE": False, "NA": math.nan}.get(v, v)
    return out


@lru_cache(maxsize=None)
def pred_fit(case: str):
    F = facts(case)
    d = load(case)
    for k in F:
        if k.startswith("levels_"):
            v = k[len("levels_"):]
            d[v] = Categorical(list(d[v]), F[k])
    return fit(case, d), read_fixture(FX / case), F


def pred_calls():
    for case in PRED:
        for k in facts(case):
            if k.startswith("call_"):
                yield case, int(k[5:])


@pytest.mark.parametrize("case,k", list(pred_calls()))
def test_predict_newdata(case, k) -> None:
    from lme4python import predict
    m, R, F = pred_fit(case)
    assert same(list(m.fixef.values()), R["fixef"]) and same(m.theta, R["theta"])
    s, *args = F[f"call_{k}"]
    nd = newdata(F, s, R)
    if f"error_{k}" in F:
        with pytest.raises(ValueError) as e:
            predict(m, nd, **call_args(args))
        assert str(e.value) == F[f"error_{k}"][0]
    else:
        assert same(predict(m, nd, **call_args(args)), R[f"pred_{k}"])


def test_predict_newdata_controls(monkeypatch) -> None:
    """Each NA mechanism can fail: R's X %*% beta with an NA is simple_matprod with a
    double sum (a long double sum or BLAS dgemv differ); an NA grouping value must
    empty that term's Zt entries (keeping the stand-in level's entries differs)."""
    import lme4python.prediction as P
    from lme4python import predict
    m, R, F = pred_fit("pred_cake_matprod")
    nd = newdata(F, "r", R)
    X, _ = P._newdata_X(m, nd)
    beta = np.array(list(m.fixef.values()))
    with np.errstate(invalid="ignore"):
        ld = np.array([float(sum((np.longdouble(x * b) for x, b in zip(row, beta)),
                                 np.longdouble(0))) for row in X])
    assert same(predict(m, nd, re_form=np.nan), R["pred_1"])
    assert not same(ld, R["pred_1"])
    ok = ~np.isnan(X).any(axis=1)
    assert not np.array_equal(bits(P._dgemv(X[ok], beta)), bits(R["pred_1"][ok]))
    m, R, F = pred_fit("pred_crossed")
    monkeypatch.setattr(P, "_drop_na_entries", lambda rt, na_rows: rt.Zt)
    assert not same(predict(m, newdata(F, "p", R), allow_new_levels=True), R["pred_2"])


# ---- item 3: print/summary text with weights, offset, subset, na.action, fit warnings --------

TXT = sorted(p.name for p in FX.iterdir() if p.name.startswith("txt_"))


def r_text(case: str, kind: str) -> str:
    """R's printed text without the "   Data: d" line (DESIGN H6)."""
    lines = (FX / case / f"{kind}.txt").read_text().splitlines(True)
    assert sum(l.startswith("   Data: ") for l in lines) == 1
    return "".join(l for l in lines if not l.startswith("   Data: "))


@lru_cache(maxsize=None)
def txt_fit(case: str, **override):
    import warnings
    from lme4python import lmerControl
    F = facts(case)
    kw = {k[4:].replace(".", "_"): v[0] for k, v in F.items() if k.startswith("arg_")}
    if "control" in kw:
        assert kw["control"] == 'lmerControl(check.scaleX = "warn+rescale")'
        kw["control"] = lmerControl(check_scaleX="warn+rescale")
    kw.update(override)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        (m, msg) = _logged(lambda: lmer(F["formula"][0], load(case), REML=F["REML"] == ["TRUE"], **kw))
    cond = [f"message: {s}" for s in msg.splitlines()] + [f"warning: {x.message}" for x in w]
    return m, cond, F


@pytest.mark.parametrize("case", TXT)
def test_print_text(case) -> None:
    from lme4python import print_merMod
    m, cond, F = txt_fit(case)
    R = read_fixture(FX / case)
    assert same(list(m.fixef.values()), R["fixef"]) and same(m.theta, R["theta"])
    assert print_merMod(m) == r_text(case, "print")
    # the fit's own conditions, in R's order (R's message() text ends with a newline)
    assert [c.rstrip("\n") for c in cond] == [s.replace("\\n", "\n").rstrip("\n")
                                             for s in F["fit_conditions"]]


@pytest.mark.parametrize("case", [c for c in TXT if (FX / c / "summary.txt").exists()])
def test_summary_text(case) -> None:
    from lme4python import print_summary, summary
    m, _, _ = txt_fit(case)
    assert print_summary(summary(m)) == r_text(case, "summary")


def test_print_text_array_arguments() -> None:
    """DESIGN Q3: weights/subset given as arrays have no R expression to deparse:
    their lines are left out (as H6's Data line); the rest is R's text."""
    from lme4python import print_merMod
    d = load("txt_all_na")
    F = facts("txt_all_na")
    sub = np.array([o > 15 for o in d["obs"]])
    m = lmer(F["formula"][0], d, REML=True, weights=d["w"], offset="off", subset=sub,
             na_action="na.exclude")
    want = "".join(l for l in r_text("txt_all_na", "print").splitlines(True)
                   if not l.startswith(("Weights:", " Subset:")))
    assert print_merMod(m) == want
