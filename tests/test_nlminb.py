"""Track S: stats::nlminb (lme4python/nlminb.py, port of R 4.5.3's PORT code) vs
genuine R calls (tests/fixtures/nlminb/<case>/, tools/gen_fixture_nlminb.R): every
objective call's x and value, R's whole PORT state (iv, v) at each call, the
result list, warnings and console output, bitwise / byte for byte."""
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import lme4python.nlminb as N
from blas_tolerance import IS_SCIPY, eq
from fixtures_io import read_fixture
from test_optimizers import capture_stdout, facts

FX = Path(__file__).parent / "fixtures" / "nlminb"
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


def quad1(x):
    a = x[0] - 1
    b = x[1] - 1
    return a * a + b * b + 1


def abs4(x):
    a = x[0] - 1
    b = x[1] + 0.5
    return a * a * a * a + b * b * b * b


def nan_region(x):
    return math.nan if x[0] > 0.9 else (x[0] - 1) * (x[0] - 1) + x[1] * x[1]


R3 = dict(par=[-1.2, 1, 3], lower=[-2, -INF, 0], upper=[INF, 2, INF], fn=rosen)
B2 = dict(par=[3, 3], lower=[-5, -5], upper=[5, 5], fn=quad1)
BOX4 = dict(par=[0.5] * 4, lower=[0] * 4, upper=[1] * 4, fn=boxed)
CASES = {
    "rosen3": R3,
    "boxed4": BOX4,
    "quart6": dict(par=[1, 2, 3, -1, 0.5, 2], lower=[-INF] * 6, upper=[INF] * 5 + [1], fn=quart),
    "one_dim": dict(par=[2], lower=[0], upper=[INF],
                    fn=lambda x: (x[0] - 0.3) * (x[0] - 0.3) + math.log(1 + x[0])),
    "on_bound": dict(par=[0, 1, 2], lower=[0, 0, 0], upper=[INF] * 3, fn=bound),
    "outside": {**R3, "par": [-3, 5, 1]},
    "corner": dict(par=[0, 0], lower=[0, 0], upper=[5, 5], fn=lambda x: x[0] + 2 * x[1]),
    "nonsmooth": dict(par=[1, 1], lower=[-5, -5], upper=[5, 5],
                      fn=lambda x: abs(x[0] - 0.3) + abs(x[1] + 0.2)),
    "nan_region": dict(par=[-3, 1], lower=[-5, -5], upper=[5, 5], fn=nan_region),
    "flat": dict(par=[3, 3], lower=[-5, -5], upper=[5, 5], fn=lambda x: 1.0),
    "maxeval": {**R3, "control": {"eval.max": 30}},
    "maxiter": {**R3, "control": {"iter.max": 5}},
    "abs_tol": dict(par=[3, 3], lower=[-5, -5], upper=[5, 5], fn=abs4, control={"abs.tol": 1e-20}),
    "options": {**R3, "control": {"rel.tol": 1e-12, "x.tol": 1e-10, "xf.tol": 1e-12,
                                  "step.min": 0.5, "step.max": 2, "sing.tol": 1e-12,
                                  "diff.g": 1e-10}},
    "scale": {**R3, "scale": [1, 10, 0.5]},
    "scale_init": {**R3, "control": {"scale.init": 2}},
    "bad_control": {**B2, "control": {"rel.tol": 1}},
    "lower_gt_upper": {**B2, "lower": [5, -5], "upper": [-5, 5]},
    "partial_names": {**B2, "control": {"foo": 1, "rel": 1e-3, "eval": 3}},
    "trace": {**R3, "control": {"trace": 1}},
    "trace3": {**BOX4, "control": {"trace": 3, "iter.max": 40}},
    "fixed_var": {**R3, "lower": [-2, 1, 0], "upper": [INF, 1, INF]},
    "flip_upper": dict(par=[-2.31, 2.31, -2.76, -1.56], lower=[-INF, -INF, -1, -INF],
                       upper=[1, INF, INF, 0.9], fn=boxed, control={"eval.max": 42}),
    "narrow_box": dict(par=[-0.5, 0.31, -1.23], lower=[0, 0, -1], upper=[0.9, 0 + 1e-7, INF],
                       fn=rosen, control={"rel.tol": 1e-14}),
    "no_room": dict(par=[-1.61, -1.69, -0.24, -1.26], lower=[-INF, 0.5, -2, 0],
                    upper=[0.9, 0.5 + 1e-7, 2, 1], fn=boxed, control={"x.tol": 1e-4}),
    "maxeval_improving": dict(par=[-2.19, -0.66, 2.92], lower=[-2, -2, 0.5], upper=[INF, INF, 2],
                              fn=rosen, control={"eval.max": 16}),
    "singular_goodx": dict(par=[-0.17, -0.72, -1.74], lower=[0.5, -INF, -1], upper=[INF, 0.9, 0.9],
                           fn=rosen, control={"rel.tol": 1e-14}),
}


def run(case, **over):
    c = {**CASES[case], **over}
    rec = {"x": [], "f": [], "iv": [], "v": []}
    state = {}

    def fn(x):
        # nlminb's live iv/v, as R's recorder reads them from nlminb's frame
        f0 = __import__("sys")._getframe(1)
        rec["iv"].append(list(f0.f_locals["iv"][1:]))
        rec["v"].append(list(f0.f_locals["v"][1:]))
        val = c["fn"](x)
        rec["x"].append(list(x))
        rec["f"].append(val)
        return val

    text: list[str] = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with capture_stdout(text):
            r = N.nlminb(c["par"], fn, lower=c["lower"], upper=c["upper"],
                         control=c.get("control", {}), scale=c.get("scale", 1))
    state.update(r=r, warnings=[str(x.message) for x in w], out=text[0])
    return rec, state


def bits(a):
    return np.asarray(a, dtype=np.float64).view(np.uint64)


def same(a, b) -> bool:
    """bitwise, NA (R) and NaN (ours) both just NaN (pitfall 66)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        return False
    na, nb = np.isnan(a), np.isnan(b)
    return bool((na == nb).all() and (bits(a[~na]) == bits(b[~nb])).all())


def first_diff(rec, R, garbage=()) -> str | None:
    """Describe the first objective call where ours and R's differ (state or x/f).
    At the calls in ``garbage`` R's v[6] (NREDUC) was DD7DGB's uninitialised NRED (a
    positive subnormal that changes per R process; the fixture has NA): ours must be
    the emulated positive subnormal there (DESIGN S3)."""
    nR = R["trace_f"].size
    for k in range(min(len(rec["f"]), nR)):
        iv, v = np.array(rec["iv"][k]), np.array(rec["v"][k])
        if k in garbage:
            if not 0 < v[5] < np.finfo(float).tiny:
                return f"call #{k}: v[6] ours {v[5]!r}, R a positive subnormal (uninitialised)"
            v[5] = math.nan
        if not np.array_equal(iv, R["trace_iv"][:, k]):
            i = int(np.flatnonzero(iv != R["trace_iv"][:, k])[0])
            return f"call #{k}: iv[{i + 1}] ours {iv[i]} R {R['trace_iv'][i, k]}"
        if not same(v, R["trace_v"][:, k]):
            bad = [i for i in range(v.size) if not same(v[i], R["trace_v"][i, k])]
            i = bad[0]
            return f"call #{k}: v[{i + 1}] ours {v[i]!r} R {R['trace_v'][i, k]!r} ({len(bad)} differ)"
        if not same(rec["x"][k], R["trace_x"][:, k]) or not same(rec["f"][k], R["trace_f"][k]):
            return f"call #{k}: x/f differ"
    if len(rec["f"]) != nR:
        return f"number of calls: ours {len(rec['f'])}, R {nR}"
    return None


def mismatches(case, rec, st) -> list[str]:
    d = FX / case
    T, R = facts(d), read_fixture(d)
    r, bad = st["r"], []
    k = first_diff(rec, R, {int(c) for c in T["nreduc_uninitialised_calls"]})
    if k:
        bad.append(k)
    if not same(r["par"], R["par"]):
        bad.append("par")
    if not same(r["objective"], R["objective"]):
        bad.append("objective")
    for key, ours in (("convergence", [str(r["convergence"])]), ("iterations", [str(r["iterations"])]),
                      ("evaluations", [str(r["evaluations"]["function"]), str(r["evaluations"]["gradient"])]),
                      ("message", [r["message"]]), ("warnings", st["warnings"])):
        if ours != T[key]:
            bad.append(f"{key}: ours {ours} R {T[key]}")
    cf = d / "console.txt"
    if st["out"] != (cf.read_text() if cf.exists() else ""):
        bad.append("console output")
    return bad


def test_cases_cover_fixtures() -> None:
    assert sorted(CASES) == sorted(p.name for p in FX.iterdir()
                                   if p.is_dir() and not p.name.startswith("lmer_"))


# measured to differ in the trace/final point on installed wheels (blas_tolerance.py)
SCIPY_TOL_CASES = {"boxed4", "flip_upper", "quart6", "trace3"}


@pytest.mark.parametrize("case", sorted(CASES))
def test_nlminb_equals_R(case) -> None:
    rec, st = run(case)
    print(case, "calls", len(rec["f"]))
    if IS_SCIPY and case in SCIPY_TOL_CASES:
        # a 1-ulp objective moves PORT's step, so the trace, evaluation count and
        # message cannot match (DESIGN E6 option A): compare the final optimum.
        R = read_fixture(FX / case)
        assert eq(st["r"]["par"], R["par"], "par", True)
        assert eq(st["r"]["objective"], R["objective"], "objective", True)
        return
    assert mismatches(case, rec, st) == []


# Controls: each changed mechanism must make the comparison fail (each was run).
CONTROLS = {
    "objective 1 ulp": ("rosen3", dict(fn=lambda x: rosen(x) * (1 + 2.0 ** -52))),
    "active bound reaches PORT": ("boxed4", dict(upper=[0.99, 1, 1, 1])),
    "eval.max reaches iv[17]": ("maxeval", dict(control={"eval.max": 31})),
    "iter.max reaches iv[18]": ("maxiter", dict(control={"iter.max": 6})),
    "rel.tol reaches v[32]": ("options", dict(control={**CASES["options"]["control"], "rel.tol": 1e-11})),
    "diff.g reaches v[42]": ("options", dict(control={**CASES["options"]["control"], "diff.g": 1e-9})),
    "scale reaches D": ("scale", dict(scale=[1, 10, 0.25])),
    "abs.tol reaches v[31]": ("abs_tol", dict(control={})),
    "trace reaches ditsum": ("trace", dict(control={"trace": 2})),
}


@pytest.mark.parametrize("name", CONTROLS)
def test_control_changed_mechanism_is_detected(name) -> None:
    case, over = CONTROLS[name]
    bad = mismatches(case, *run(case, **over))
    print(name, bad[:1])
    assert bad


@pytest.mark.parametrize("unset", [math.nan, 0.0])
def test_control_uninitialised_nred_emulation(unset, monkeypatch) -> None:
    """R's decision after a step with no free variable depends on the garbage being a
    positive subnormal: NaN changes one_dim's convergence code (R: 5), 0 corner's (R: 3)."""
    monkeypatch.setattr(N, "_NRED_UNSET", unset)
    case = "one_dim" if unset != unset else "corner"
    bad = mismatches(case, *run(case))
    print(unset, bad)
    assert any(b.startswith("message") for b in bad)


def test_pmatch_as_R() -> None:
    """R's pmatch (duplicates.ok = FALSE): exact first, then unique partials among
    unused entries (values checked in R 4.5.3)."""
    t = list(N.PORT_CPOS)
    assert N.pmatch(["rel", "eval", "foo", "x", "max", "rel.tol", "trace", "s"], t) == \
        [None, 0, None, None, 3, 5, 2, None]
    assert N.pmatch(["rel.tol", "rel.tol"], t) == [5, None]
    assert N.pmatch(["step", "step.m", "step.max"], t) == [8, None, 9]
    assert N.pmatch(["step.m", "step", "step.max"], t) == [8, None, 9]
    assert N.pmatch(["", "e"], t) == [None, 0]


def test_unbounded_and_gradient_not_ported() -> None:
    with pytest.raises(NotImplementedError, match="DRMNF"):
        N.nlminb([1.0], lambda x: x[0] * x[0])
    with pytest.raises(NotImplementedError, match="gradient"):
        N.nlminb([1.0], lambda x: x[0] * x[0], gradient=lambda x: 2 * x, lower=0)
