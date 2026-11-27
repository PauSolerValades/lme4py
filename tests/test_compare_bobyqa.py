"""Track M: minqa's bobyqa (lme4python/minqa.py, port of minqa 1.2.8's Fortran)
vs genuine minqa::bobyqa: every objective call (incl. R's check call and rval's
final call) bitwise, result, ierr/msg, warnings (tests/fixtures/compare/bobyqa)."""
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import lme4python.minqa as M
from fixtures_io import read_fixture

D = Path(__file__).parent / "fixtures" / "compare" / "bobyqa"
R = read_fixture(D)
T = {l.split("\t")[0]: l.split("\t")[1:] for l in (D / "facts.txt").read_text().splitlines()}
INF = math.inf


def rosen(x):
    a = x[1] - x[0] * x[0]
    b = 1 - x[0]
    return 100 * (a * a) + b * b + math.exp(x[2] - 0.5) - x[2]


def boxed(x):
    c0 = (1.3, -0.2, 0.4, 0.9)
    s = 0.0
    for i in range(4):
        d = x[i] - c0[i]
        s = s + (i + 1) * d * d
    return s + x[0] * x[1]


def quart(x):
    s = 0.0
    for i in range(6):
        d = x[i] - (i + 1) / 3
        s = s + d * d * d * d + 0.1 * d * d
    return s + x[0] * x[5] * 0.05


def bound(x):
    s = (x[0] + 0.5) * (x[0] + 0.5) + (x[1] - 1) * (x[1] - 1) + (x[2] - 1) * (x[2] - 1)
    return s + x[0] * x[1] * x[2]


def tight(x):
    c0 = (1, -1, 0.2, 2, -0.5)
    s = 0.0
    for i in range(5):
        d = x[i] - c0[i]
        s = s + d * d
    return s + 3 * x[0] * x[1] - 2 * x[2] * x[3] + x[4] * x[0]


CASES = {
    "rosen3": ([-1.2, 1, 3], rosen, [-2, -INF, 0], [INF, 2, INF], {}),
    "boxed4": ([0.5] * 4, boxed, [0] * 4, [1] * 4, {}),
    "quart6": ([1, 2, 3, -1, 0.5, 2], quart, [-INF] * 6, [INF] * 6, {}),
    "maxfun": ([-1.2, 1, 3], rosen, [-2, -INF, 0], [INF, 2, INF], {"maxfun": 30}),
    "one_dim": ([2], lambda x: (x[0] - 0.3) * (x[0] - 0.3) + math.log(1 + x[0]), [0], [INF], {}),
    "on_bound": ([0, 1, 2], bound, [0, 0, 0], [INF] * 3, {"rhobeg": 0.2, "rhoend": 1e-9}),
    "npt7": ([-1.2, 1, 3], rosen, [-2, -INF, 0], [INF, 2, INF], {"npt": 7}),
    "npt10": ([-1.2, 1, 3], rosen, [-2, -INF, 0], [INF, 2, INF], {"npt": 10}),
    "tight5": ([0.15] * 5, tight, [0] * 5, [0.3] * 5, {"npt": 11}),
}


def run(name, fn=None):
    par, f, lo, up, ctrl = CASES[name]
    f = fn or f
    tr = []

    def g(x):
        v = f(x)
        tr.append(list(x) + [v])
        return v

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = M.bobyqa(par, g, lo, up, ctrl)
    return r, np.array(tr).T, [str(x.message) for x in w]


@pytest.mark.parametrize("name", CASES)
def test_bobyqa_bitwise_equal_to_R(name) -> None:
    r, tr, w = run(name)
    ref = R[f"{name}_trace"]
    assert tr.shape == ref.shape and tr.tobytes() == ref.astype("<f8").tobytes()
    assert r["par"].tobytes() == R[f"{name}_par"].tobytes()
    assert np.float64(r["fval"]).tobytes() == R[f"{name}_fval"].tobytes()
    assert [str(r["feval"]), str(r["ierr"]), r["msg"]] == [T[f"{name}_{k}"][0] for k in ("feval", "ierr", "msg")]
    assert w == T[f"{name}_warnings"]


def test_control_one_ulp_objective_changes_path() -> None:
    _, tr, _ = run("rosen3", lambda x: rosen(x) * (1 + 2.0 ** -52))
    ref = R["rosen3_trace"]
    assert tr.shape != ref.shape or tr.tobytes() != ref.tobytes()
