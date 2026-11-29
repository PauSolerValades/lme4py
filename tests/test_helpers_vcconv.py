"""Track Z2: lme4 2.0-6 vcconv.R (mlist2vec, vec2mlist, vec2STlist, Cv_to_Vv,
Cv_to_Sv, Vv_to_Cv, Sv_to_Cv) bitwise vs genuine R (tests/fixtures/helpers/vcconv,
tools/gen_fixture_helpers.R)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import vcconv as V

FX = Path(__file__).parent / "fixtures" / "helpers"


def bits(v) -> bytes:
    return np.asarray(v, dtype="<f8").tobytes()


def same_na(a, b) -> bool:
    """NA positions equal (R's NA_real_ payload differs from nan, pitfall 66), rest bitwise."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and \
        bits(a[~np.isnan(a)]) == bits(b[~np.isnan(b)])


def facts(section: str) -> dict:
    out = {}
    for line in (FX / section / "facts.txt").read_text().splitlines():
        k, *v = line.split("\t")
        out[k] = [x.replace("\\n", "\n") for x in v]
    return out


R = read_fixture(FX / "vcconv")
T = facts("vcconv")


def _cases():
    nl, n, s = R["conv_n_len"], R["conv_n"], R["conv_s"]
    offn, offin = 0, 0
    lens = {k: R[f"conv_{k}_len"] for k in ("Vv", "Sv", "CvV", "CvS")}
    offs = {k: 0 for k in lens}
    clen_off = 0
    for c in range(len(nl)):
        nn = [int(x) for x in n[offn:offn + nl[c]]]
        offn += nl[c]
        m = sum(k * (k + 1) // 2 for k in nn)
        cin = R["conv_in"][offin:offin + m]
        offin += m
        out = {}
        for k in lens:
            out[k] = R[f"conv_{k}"][offs[k]:offs[k] + lens[k][c]]
            offs[k] += lens[k][c]
        clen = R["conv_Vv_clen"][clen_off:clen_off + len(nn)]
        clen_off += len(nn)
        yield c, nn, (None if np.isnan(s[c]) else float(s[c])), cin, out, clen


CASES = list(_cases())


def test_conversions_bitwise_on_all_random_cases() -> None:
    bad = []
    for c, nn, s, cin, out, clen in CASES:
        n = nn if len(nn) > 1 else None
        Vv = V.Cv_to_Vv(cin, n, s)
        Sv = V.Cv_to_Sv(cin, n, s)
        got = {"Vv": Vv, "Sv": Sv, "CvV": V.Vv_to_Cv(Vv, n, s), "CvS": V.Sv_to_Cv(Sv, n, s)}
        for k, g in got.items():
            if bits(g) != bits(out[k]):
                bad.append((c, nn, s, k))
        assert Vv.clen == [int(x) for x in clen]
    assert not bad, f"{len(bad)} of {4 * len(CASES)} differ, first {bad[:5]}"
    assert len(CASES) == 500


def test_tcrossprod_order_matters_control() -> None:
    """Control: tcrossprod as a plain sum of products (no FMA chain) differs from R."""
    diff = 0
    for c, nn, s, cin, out, clen in CASES:
        if s is not None or len(nn) > 1 or nn[0] < 2:
            continue
        L = V.vec2mlist(cin, nn, symm=False)[0]
        k = nn[0]
        C = np.array([[sum(L[i, l] * L[j, l] for l in range(k)) for j in range(k)]
                      for i in range(k)])
        got = V.mlist2vec([C])
        diff += bits(got) != bits(out["Vv"])
    assert diff > 0


def test_safe_chol_branches() -> None:
    inputs = {"zero": [0, 0, 0], "diag": [4, 0, 9], "pd": [4, 1, 3], "psd": [1, 1, 1],
              "psd3": [1, 2, 3, 4, 6, 9], "na": [1, np.nan, 2], "one": [2.25]}
    assert T["safechol_cases"] == list(inputs)
    for k, v in inputs.items():
        r = V.Vv_to_Cv(np.array(v, float))
        assert same_na(r, R[f"safechol_{k}"]), (k, r, R[f"safechol_{k}"])
        assert r.clen == [int(x) for x in T[f"safechol_{k}_clen"]]


def test_mlist2vec() -> None:
    ml = {"lower": np.array([[1, 0], [2, 3.]]), "upper": np.array([[1, 2], [0, 3.]]),
          "sym": np.array([[1, .5], [.5, 2]]), "gen": np.array([[1, 3], [2, 4.]]),
          "mixed": [np.array([[1, 0], [2, 3.]]), np.array([[5.]]),
                    np.array([[1, 2, 4], [0, 3, 5], [0, 0, 6.]])]}
    for k, x in ml.items():
        r = V.mlist2vec(x)
        assert bits(r) == bits(R[f"mlist2vec_{k}"]), k
        assert r.clen == [int(v) for v in T[f"mlist2vec_{k}_clen"]]


def test_vec2mlist_vec2STlist() -> None:
    v = [1, 0.5, 2, 3, -1, 0.25, 0.75, 1.5, 4, 2]
    for symm in (True, False):
        L = V.vec2mlist(v, n=[2, 1, 3], symm=symm)
        assert len(L) == len(T[f"vec2mlist_{'TRUE' if symm else 'FALSE'}_names"])
        flat = np.concatenate([m.ravel(order="F") for m in L])
        assert bits(flat) == bits(R[f"vec2mlist_{'TRUE' if symm else 'FALSE'}"])
    L1 = V.vec2mlist([1, 0.5, 2])
    assert bits(L1[0].ravel(order="F")) == bits(R["vec2mlist_noN"])
    ST = V.vec2STlist(v, n=[2, 1, 3])
    assert bits(np.concatenate([m.ravel(order="F") for m in ST])) == bits(R["vec2STlist"])


def test_round_trip_through_clen_attribute() -> None:
    v = V.Cv_to_Vv([1, .5, 2, 3], n=[2, 1])
    assert v.clen == [2, 1]
    assert bits(V.Vv_to_Cv(v)) == bits(V.Vv_to_Cv(v, n=[2, 1]))     # clen read from v


def test_misuse_raises_where_R_recycles() -> None:
    """R warns and recycles (DESIGN Z2-1); we raise."""
    assert T["vec2mlist_bad_warnings"] == ["number of items to replace is not a multiple of "
                                           "replacement length"]
    assert T["cv2sv_bad_warnings"] == ["data length is not a multiple of split variable"]
    with pytest.raises(ValueError):
        V.vec2mlist([1, 2])
    with pytest.raises(ValueError):
        V.Cv_to_Sv([1, 2, 3], n=3)


def load_dataset(name: str) -> dict:
    """A dataset dumped by tools/gen_fixture_helpers.R with R's column classes:
    factor -> RFactor, character -> object array of str, integer -> int32, double."""
    from lme4python.rformula import RFactor
    d = FX / "data" / name
    A, Tn = read_fixture(d), facts(f"data/{name}")
    out = {}
    for nm in Tn["columns"]:
        cls = Tn[f"class_{nm}"][0]
        if cls == "factor":
            out[nm] = RFactor(Tn[f"levels_{nm}"], A[f"data_{nm}"].astype(np.int64),
                              ordered="ordered" in Tn[f"class_{nm}"])
        elif cls == "character":
            out[nm] = np.array(Tn[f"data_{nm}"], dtype=object)
        else:
            out[nm] = A[f"data_{nm}"]
    return out
