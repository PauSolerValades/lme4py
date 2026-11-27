"""Track O (WP-CI): confint vs genuine R (tests/fixtures/confint/<case>/,
generator tools/gen_fixture_confint.R). Every value bitwise (0 ulps)."""
from __future__ import annotations

import csv
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import lmer
from lme4python.confint import confint
from test_random_terms import load

FX = Path(__file__).parent / "fixtures" / "confint"
CASES = sorted(p.name for p in FX.iterdir() if (p / "wald1.f8").exists())


def facts(d: Path) -> dict[str, list[str]]:
    return {l.split("\t")[0]: l.split("\t")[1:] for l in (d / "facts.txt").read_text().splitlines()}


def nan_bits(a) -> bytes:
    a = np.array(a, dtype="<f8")
    a[np.isnan(a)] = np.nan
    return a.tobytes()


def load_src(src: str) -> dict:
    if src != "Dyestuff2":
        return load(src)
    with open(FX / "Dyestuff2.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {"Yield": np.array([float(r["Yield"]) for r in rows]),
            "Batch": np.array([r["Batch"] for r in rows])}


@lru_cache(maxsize=None)
def fit(name: str):
    d = FX / name
    T = facts(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = lmer(T["formula"][0], load_src(T["src"][0]), REML=T["REML"][0] == "TRUE")
    return m, read_fixture(d), T


def check_ci(ci, R, T, name) -> None:
    assert ci.rownames == [s for s in T[name + "_rownames"] if s]
    assert ci.colnames == T[name + "_colnames"]
    assert nan_bits(ci.values.ravel(order="F")) == nan_bits(R[name].ravel(order="F"))


@pytest.mark.parametrize("name", CASES)
def test_fit_matches_r(name):
    m, R, _ = fit(name)
    assert np.array_equal(np.array(list(m.fixef.values())), R["fixef"])
    assert np.array_equal(m.theta, R["theta"])


@pytest.mark.parametrize("name", CASES)
def test_wald(name):
    m, R, T = fit(name)
    for i in range(1, int(T["wald_n"][0]) + 1):
        parm = [s for s in T[f"wald{i}_parm"] if s] or None
        ci = confint(m, parm=parm, level=float(T[f"wald{i}_level"][0]), method="Wald")
        check_ci(ci, R, T, f"wald{i}")


def test_wald_control():
    """Control: a level one ulp off changes the interval bits."""
    m, R, T = fit("sleep_ml")
    ci = confint(m, level=np.nextafter(0.95, 1), method="Wald")
    assert nan_bits(ci.values.ravel(order="F")) != nan_bits(R["wald1"].ravel(order="F"))


def test_parm_rejects_integers():
    m, _, _ = fit("dyestuff")
    with pytest.raises(TypeError, match="1-based"):
        confint(m, parm=[1], method="Wald")


def _qchisq_diffs(qfun) -> int:
    R = read_fixture(FX / "qchisq")
    q = np.array([qfun(p, d) for p, d in zip(R["p"], R["df"])])
    return int(np.sum(q.view("<i8") != R["q"].view("<i8")))


def test_qchisq():
    from lme4python.qgamma import qchisq
    assert _qchisq_diffs(qchisq) == 0


def test_qchisq_control(monkeypatch):
    """Control: CPython's math.lgamma for nmath's lgammafn (pitfall 62) changes bits."""
    import math
    import lme4python.qgamma as qg
    monkeypatch.setattr(qg, "lgammafn", math.lgamma)
    assert _qchisq_diffs(qg.qchisq) > 0


def _spline_mismatches(solve=None) -> list:
    import lme4python.splines as S
    R = read_fixture(FX / "splines")
    bad = []
    for k in range(1, 41):
        f = S.interpSpline(R[f"x{k}"], R[f"y{k}"])
        b = S.backSpline(f)
        got = {"fk": f.knots, "fc": f.coefficients, "bk": b.knots, "bc": b.coefficients,
               "fp": S.predict(f, R[f"xp{k}"]), "fd": S.predict(f, R[f"xp{k}"], deriv=1),
               "bp": S.predict(b, R[f"yp{k}"])}
        bad += [(k, nm) for nm, v in got.items()
                if nan_bits(np.ravel(v, order="F")) != nan_bits(R[f"{nm}{k}"].ravel(order="F"))]
    return bad


def test_splines():
    """interpSpline/backSpline/predict (forward/reversed knots, both backSpline
    end adjustments, NA and linear extrapolation outside the knots) vs R."""
    assert _spline_mismatches() == []


def test_splines_control(monkeypatch):
    """Control: solving the spline systems by an explicit inverse changes bits."""
    import lme4python.splines as S
    monkeypatch.setattr(S, "solve", lambda a, b: np.linalg.inv(np.asarray(a)) @ np.asarray(b))
    assert len(_spline_mismatches()) > 0
