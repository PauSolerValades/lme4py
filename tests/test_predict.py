"""Track L (WP-PRED): predict / simulate and R's RNG vs genuine R (lme4 2.0-6, R 4.5.3),
bit for bit. Fixtures: tests/fixtures/predict/<case>/ from tools/gen_fixture_predict.R.
Each case's predict()/simulate() call is recorded as text (facts.txt) and replayed here.
Needs `make shared` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import lmer, rrng
from lme4python import prediction as P

HERE = Path(__file__).parent
FX = HERE / "fixtures" / "predict"
CASES = ["sleepstudy", "cake", "cake_ftemp", "penicillin", "pastes", "three_terms", "structured"]
_TYPES = {"numeric": np.float64, "integer": np.int64, "factor": str, "character": str}


def bits(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64).view(np.uint64)


def facts(case: str) -> dict[str, str]:
    return dict(line.split("\t", 1) for line in (FX / case / "facts.txt").read_text().splitlines())


def read_csv(path: Path, classes: dict[str, str]) -> dict[str, np.ndarray]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert set(classes) == set(rows[0])
    return {c: np.array([r[c] for r in rows]).astype(_TYPES[t]) for c, t in classes.items()}


def _classes(F: dict, prefix: str) -> dict[str, str]:
    return {k[len(prefix):]: v for k, v in F.items() if k.startswith(prefix)}


@lru_cache(maxsize=None)
def fit(case: str):
    F = facts(case)
    return lmer(F["formula"], read_csv(HERE / "data" / F["data"], _classes(F, "col_class_")))


def newdata(case: str, which: str = "TRUE"):
    F = facts(case)
    if which == "bad":
        return read_csv(FX / case / "newdata_bad.csv", _classes(F, "ndbad_class_"))
    return read_csv(FX / case / "newdata.csv", _classes(F, "nd_class_"))


def call_args(case: str, spec: str) -> dict:
    """R's recorded arguments ('newdata=TRUE; re.form=~(1 | Subject)') as Python kwargs."""
    out = {}
    for item in filter(None, spec.split("; ")):
        k, v = item.split("=", 1)
        if k == "newdata":
            out["newdata"] = newdata(case, v)
        elif k == "re.form":
            out["re_form"] = math.nan if v == "NA" else v
        elif k in ("nsim", "seed"):
            out[k] = int(v)
        else:
            out[k.replace(".", "_")] = {"TRUE": True, "FALSE": False}[v]
    return out


def _items(prefix: str):
    return [(c, k) for c in CASES for k in facts(c) if k.startswith(prefix)]


# ---- R's RNG ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def RNG():
    return read_fixture(FX / "rng")


def test_set_seed_state_equal_to_R(RNG) -> None:
    for k, s in enumerate(RNG["seeds"]):
        rrng.set_seed(int(s))
        assert np.array_equal(rrng.get_random_seed(), RNG["state0"][:, k]), int(s)


def test_runif_rnorm_bitwise_equal_to_R(RNG) -> None:
    S = len(RNG["seeds"])
    assert S >= 40
    for k, s in enumerate(RNG["seeds"]):
        rrng.set_seed(int(s))
        assert np.array_equal(bits(rrng.runif(700)), bits(RNG["unif"][:, k])), int(s)
        rrng.set_seed(int(s))
        assert np.array_equal(bits(rrng.rnorm(700)), bits(RNG["norm"][:, k])), int(s)


def test_mixed_call_sequence_and_final_state_equal_to_R(RNG) -> None:
    off = 0
    for k, s in enumerate(RNG["seeds"]):
        n1, n2, n3 = (int(v) for v in RNG["mixlen"][:, k])
        rrng.set_seed(int(s))
        got = np.concatenate([rrng.rnorm(n1), rrng.runif(n2), rrng.rnorm(n3)])
        want = RNG["mixed"][off: off + n1 + n2 + n3]
        off += n1 + n2 + n3
        assert np.array_equal(bits(got), bits(want)), int(s)
        assert np.array_equal(rrng.get_random_seed(), RNG["stateEnd"][:, k]), int(s)
    assert off == RNG["mixed"].size


def test_qnorm_bitwise_equal_to_R(RNG) -> None:
    got = np.array([rrng.qnorm(float(p)) for p in RNG["qnorm_p"]])
    assert np.array_equal(bits(got), bits(RNG["qnorm_q"]))
    with pytest.raises(NotImplementedError):
        rrng.qnorm(1e-320)                      # r > 27 tail: not ported


def test_seed_coercion_and_state_round_trip() -> None:
    # R (checked in the generator): set.seed(3.7) == set.seed(3), set.seed(-3.7) == set.seed(-3)
    for a, b in ((3.7, 3), (-3.7, -3)):
        rrng.set_seed(a); sa = rrng.get_random_seed()
        rrng.set_seed(b)
        assert np.array_equal(sa, rrng.get_random_seed())
    for bad in (2**31, -2**31, math.nan, "1"):
        with pytest.raises(ValueError):
            rrng.set_seed(bad)
    rrng.set_seed(5); rrng.rnorm(3)
    st = rrng.get_random_seed(); x = rrng.rnorm(4)
    rrng.set_random_seed(st)
    assert np.array_equal(bits(rrng.rnorm(4)), bits(x))


def test_control_rng_mechanisms_can_fail(RNG, monkeypatch) -> None:
    """Controls: one uniform per normal (no 2^27 refinement), or another LCG
    increment in set.seed's scrambling, breaks the comparison."""
    rrng.set_seed(int(RNG["seeds"][3]))
    one = np.array([rrng.qnorm(rrng.unif_rand()) for _ in range(700)])
    assert not np.array_equal(bits(one), bits(RNG["norm"][:, 3]))
    monkeypatch.setattr(rrng, "_lcg", lambda s: (69069 * s + 3) & 0xFFFFFFFF)
    rrng.set_seed(0)
    assert not np.array_equal(rrng.get_random_seed(), RNG["state0"][:, 0])


# ---- predict ----------------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES)
def test_fit_equal_to_R(case) -> None:
    R, m = read_fixture(FX / case), fit(case)
    assert np.array_equal(bits(list(m.fixef.values())), bits(R["fixef"]))
    assert np.array_equal(bits(m.theta), bits(R["theta"]))
    assert bits(m.sigma) == bits(R["sigma"][0])


@pytest.mark.parametrize("case,key", _items("pred_"))
def test_predict_bitwise_equal_to_R(case, key) -> None:
    R = read_fixture(FX / case)
    got = P.predict(fit(case), **call_args(case, facts(case)[key]))
    assert got.shape == R[key].shape
    assert np.array_equal(bits(got), bits(R[key])), np.flatnonzero(bits(got) != bits(R[key]))


@pytest.mark.parametrize("case,key", _items("sim_"))
def test_simulate_bitwise_equal_to_R(case, key) -> None:
    R, F = read_fixture(FX / case), facts(case)
    s = P.simulate(fit(case), **call_args(case, F[key]))
    nm = key[len("sim_"):]
    want = R[key]
    assert list(s.columns) == [f"sim_{k + 1}" for k in range(want.shape[1])]
    got = np.column_stack(list(s.columns.values()))
    assert np.array_equal(bits(got), bits(want)), np.argwhere(bits(got) != bits(want))[:5]
    assert np.array_equal(s.seed, R[f"simseed_{nm}"])
    assert " ".join(s.row_names) == F[f"simrows_{nm}"]


@pytest.mark.parametrize("case,key", _items("err_"))
def test_errors_as_R(case, key) -> None:
    F = facts(case)
    spec = {"sleepstudy": {"err_nd": "newdata=TRUE", "err_sim_nd": "newdata=TRUE; seed=1"},
            "cake": {"err_nd": "newdata=TRUE", "err_nd_bad": "newdata=bad; re.form=NA"},
            "cake_ftemp": {"err_nd_bad": "newdata=bad"}}.get(case, {"err_nd": "newdata=TRUE"})[key]
    fn = P.simulate if key.startswith("err_sim") else P.predict
    with pytest.raises(ValueError) as e:
        fn(fit(case), **call_args(case, spec))
    assert str(e.value) == F[key]


def test_isRE() -> None:
    assert [P.isRE(v) for v in (None, math.nan, "~0", "~ 0", "~(1|g)", "~0 + x")] == \
        [True, False, False, False, True, True]


def test_dgemv_equal_to_R_matprod() -> None:
    """R's X %*% beta on random probes; control: a column-wise sum differs."""
    R = read_fixture(FX / "matprod")
    naive_ok = []
    for p in range(2, 7):
        X, b, y = R[f"X{p}"], R[f"b{p}"], R[f"y{p}"]
        assert np.array_equal(bits(P._dgemv(X, b)), bits(y)), p
        naive = np.zeros(X.shape[0])
        for j in range(p):
            naive = naive + X[:, j] * b[j]
        naive_ok.append(np.array_equal(bits(naive), bits(y)))
    assert not any(naive_ok[1:])


def test_control_predict_mechanisms_can_fail(monkeypatch) -> None:
    """Control: summing b * Zt per observation in reverse order (three_terms has
    3 entries per observation)."""
    R3 = read_fixture(FX / "three_terms")

    def rev(b, Zt):
        out = np.empty(Zt.shape[1])
        for j in range(Zt.shape[1]):
            acc = 0.0
            for p in reversed(range(Zt.p[j], Zt.p[j + 1])):
                acc += Zt.x[p] * b[Zt.i[p]]
            out[j] = acc
        return out
    monkeypatch.setattr(P, "_b_Zt", rev)
    got = P.predict(fit("three_terms"), re_form="~(Days|Subject) + (1|Subject:Half)")
    assert not np.array_equal(bits(got), bits(R3["pred_full"]))


def test_control_simulate_level_order_can_fail(monkeypatch) -> None:
    """Control: R orders new levels after the fit's (xlev); sorted levels instead
    give other draws to other levels in simulate(newdata=) with new levels."""
    R = read_fixture(FX / "sleepstudy")
    monkeypatch.setattr(P, "_r_term_levels",
                        lambda m, data, group: sorted(set(P._labels(np.asarray(data[group[0]])))))
    s = P.simulate(fit("sleepstudy"), **call_args("sleepstudy", facts("sleepstudy")["sim_nd"]))
    assert not np.array_equal(bits(np.column_stack(list(s.columns.values()))), bits(R["sim_nd"]))


# ---- de novo: mkDataTemplate, mkParsTemplate, simulate(<formula>) ----------------------------

def _named(F: dict, prefix: str) -> dict[str, float]:
    return dict(zip(F[prefix + "_names"].split("\t"), map(float, F[prefix + "_values"].split())))


@pytest.fixture(scope="module")
def DN():
    return read_fixture(FX / "denovo"), facts("denovo")


def _templates():
    rrng.set_seed(41)
    dt1 = P.mkDataTemplate("~ Days + (Days|Subject)", nGrps=6, nPerGrp=3, rfunc=rrng.rnorm)
    rrng.set_seed(43)
    dt2 = P.mkDataTemplate("y ~ x + (1|a) + (1|b)", nGrps=12, nPerGrp=2, rfunc=rrng.rnorm,
                           mean=5, sd=2)
    return dt1, dt2


def test_mkDataTemplate_equal_to_R(DN) -> None:
    R, _ = DN
    dt1, dt2 = _templates()
    assert list(dt1) == ["Subject", "Days"] and list(dt2) == ["a", "b", "y", "x"]
    for nm, d in (("dt1", dt1), ("dt2", dt2)):
        for col, v in d.items():
            ref = R[f"{nm}_{col}"]
            if ref.dtype == np.int32:
                assert np.array_equal(v, ref), (nm, col)
            else:
                assert np.array_equal(bits(v), bits(ref)), (nm, col)


def test_mkParsTemplate_equal_to_R(DN) -> None:
    _, F = DN
    dt1, dt2 = _templates()
    cases = {"pt1": P.mkParsTemplate("~ Days + (Days|Subject)"),
             "pt2": P.mkParsTemplate("y ~ x + (1|a) + (1|b)", dt2),
             "pt3": P.mkParsTemplate("y ~ x + f + (x|g) + (1|h)")}
    for k, pt in cases.items():
        for part in ("beta", "theta"):
            want = _named(F, f"{k}_{part}")
            assert list(pt[part]) == list(want) and pt[part] == want, (k, part)
        assert pt["sigma"] == 1.0


def test_simulate_formula_bitwise_equal_to_R(DN) -> None:
    R, F = DN
    dt1, dt2 = _templates()
    for k, form, dt, nsim, seed in ((1, "~ Days + (Days|Subject)", dt1, 2, 42),
                                    (2, "y ~ x + (1|a) + (1|b)", dt2, 3, 44)):
        pars = {"beta": _named(F, f"p{k}_beta"), "theta": _named(F, f"p{k}_theta"),
                "sigma": float(F[f"p{k}_sigma"])}
        s = P.simulate(form, nsim=nsim, seed=seed, newdata=dt, newparams=pars)
        got = np.column_stack(list(s.columns.values()))
        assert np.array_equal(bits(got), bits(R[f"sim{k}"])), k
        assert np.array_equal(s.seed, R[f"simseed{k}"])
    # control: theta in the order given (R reorders by name) changes the draws
    pars = {"beta": _named(F, "p2_beta"), "theta": list(_named(F, "p2_theta").values()),
            "sigma": float(F["p2_sigma"])}
    s = P.simulate("y ~ x + (1|a) + (1|b)", nsim=3, seed=44, newdata=dt2, newparams=pars)
    assert not np.array_equal(bits(np.column_stack(list(s.columns.values()))), bits(R["sim2"]))


def test_simulate_formula_errors_as_R(DN) -> None:
    _, F = DN
    dt1, _ = _templates()
    f1 = "~ Days + (Days|Subject)"
    p1 = {"beta": _named(F, "p1_beta"), "theta": _named(F, "p1_theta"), "sigma": 25.0}
    for key, pars in (("err_nosigma", {"beta": p1["beta"], "theta": p1["theta"]}),
                      ("err_badname", {**p1, "phi": 1.0}),
                      ("err_len", {"beta": [1.0], "theta": p1["theta"], "sigma": 1.0})):
        with pytest.raises(ValueError) as e:
            P.simulate(f1, newdata=dt1, newparams=pars)
        assert str(e.value) == F[key], key
