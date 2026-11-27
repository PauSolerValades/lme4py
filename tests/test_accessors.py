"""ranef / VarCorr / fitted / residuals vs a genuine R fit, bitwise, with names
(fixture tests/fixtures/sleepstudy_accessors, tools/gen_fixture_accessors.R).
Needs `make shared` and PyPI nlopt==2.11.0.
"""
import copy
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from test_glue_sleepstudy import load_sleepstudy
from test_lmer_sleepstudy import CASES as FIT_CASES, bits
from lme4python import VarCorr, fitted, lmer, ranef, residuals

D = Path(__file__).parent / "fixtures" / "sleepstudy_accessors"
CASES = {"sleepstudy": D, "singular": D / "singular"}


def _load(d: Path):
    return read_fixture(d), dict(l.split("\t", 1) for l in (d / "accessors.txt").read_text().splitlines())


@pytest.fixture(scope="module")
def fits():
    out = {}
    for case, d in CASES.items():
        formula, y = FIT_CASES[case][:2]
        data = dict(load_sleepstudy())
        if y is not None:
            data["y"] = y
        out[case] = (lmer(formula, data, REML=False), *_load(d))
    return out


def diffs(m, R, T) -> list[str]:
    """Names of the quantities that differ from R's (values bitwise, names exactly)."""
    bad = []

    def same(name, ok):
        if not ok:
            bad.append(name)

    re = ranef(m)
    same("ranef_names", list(re) == T["ranef_names"].split())
    for g, f in re.items():
        same(f"ranef_{g}_rownames", f.row_names == T[f"ranef_{g}_rownames"].split())
        same(f"ranef_{g}_colnames", list(f.columns) == T[f"ranef_{g}_colnames"].split())
        same(f"ranef_{g}", bits(np.column_stack(list(f.columns.values()))) == bits(R[f"ranef_{g}"]))
    vc = VarCorr(m)
    same("VarCorr_names", list(vc.groups) == T["VarCorr_names"].split())
    same("VarCorr_useSc", vc.useSc == (T["VarCorr_useSc"] == "TRUE"))
    same("VarCorr_sc", bits(vc.sc) == bits(R["VarCorr_sc"]))
    for g, v in vc.groups.items():
        dn = T[f"VarCorr_{g}_dimnames"].split()
        same(f"VarCorr_{g}_class", T[f"VarCorr_{g}_class"] == "vcmat_us matrix array")
        same(f"VarCorr_{g}_dimnames", v.names == dn and list(v.stddev) == dn)
        same(f"VarCorr_{g}_cov", bits(v.cov) == bits(R[f"VarCorr_{g}_cov"]))
        same(f"VarCorr_{g}_stddev", bits(list(v.stddev.values())) == bits(R[f"VarCorr_{g}_stddev"]))
        same(f"VarCorr_{g}_correlation", bits(v.correlation) == bits(R[f"VarCorr_{g}_correlation"]))
    fi, rs = fitted(m), residuals(m)
    rownames = [str(i + 1) for i in range(len(fi))]   # notes E2: R's names = index + 1
    same("fitted", bits(fi) == bits(R["fitted"]))
    same("residuals", bits(rs) == bits(R["residuals"]))
    same("fitted_names", T["fitted_names"].split() == rownames)
    same("residuals_names", T["residuals_names"].split() == rownames)
    return bad


@pytest.mark.parametrize("case", CASES)
def test_accessors_bitwise_equal_to_R(fits, case) -> None:
    m, R, T = fits[case]
    assert diffs(m, R, T) == []


def _arrays(case):
    return [k for k in read_fixture(CASES[case]) if k != "VarCorr_sc"] + ["VarCorr_sc"]


@pytest.mark.parametrize("case,key", [(c, k) for c in CASES for k in _arrays(c)])
def test_control_one_ulp_in_R_fixture_fails(fits, case, key) -> None:
    """Control: one value of R's fixture one ulp off (e.g. one fitted value) is caught."""
    m, R, T = fits[case]
    R2 = copy.deepcopy(R)
    a = R2[key].reshape(-1, order="F")   # view: flat column-major index into R's array
    k = a.size // 2
    a[k] = np.nextafter(a[k], np.inf)
    assert diffs(m, R2, T) == [key]


@pytest.mark.parametrize("key", ["ranef_Subject_rownames", "ranef_Subject_colnames", "fitted_names"])
def test_control_swapped_names_fail(fits, key) -> None:
    m, R, T = fits["sleepstudy"]
    v = T[key].split()
    v[0], v[1] = v[1], v[0]
    assert diffs(m, R, {**T, key: " ".join(v)}) == [key]


def test_residuals_other_types_not_ported(fits) -> None:
    m = fits["sleepstudy"][0]
    assert bits(residuals(m, "working")) == bits(residuals(m))   # same branch in R
    with pytest.raises(NotImplementedError):
        residuals(m, "pearson")
    with pytest.raises(NotImplementedError):
        ranef(m, condVar=True)


def test_tcrossprod_as_R_openblas() -> None:
    """mkVarCorr's tcrossprod(Li) (OpenBLAS dsyrk) on 2000 random 2x2 Li: ours
    bitwise; control: the plain sum t2*t2 + t3*t3 differs from R (FMA, notes E5)."""
    from lme4python.accessors import _tcrossprod
    R = read_fixture(D / "tcrossprod")
    th, tc = R["theta"], R["tcrossprod"]
    ours = np.column_stack([_tcrossprod(np.array([[t1, 0.0], [t2, t3]])).ravel(order="F")
                            for t1, t2, t3 in th.T])
    assert bits(ours) == bits(tc)
    plain = th[1] * th[1] + th[2] * th[2]
    n_plain = int(np.sum(plain != tc[3]))
    print(f"plain-sum T22 mismatches: {n_plain} / {th.shape[1]}")
    assert n_plain > 0


def test_multi_term_models_raise_until_verified() -> None:
    """Accessors are verified against R for one random-effects term only (merge of
    Tracks E+F); several terms must refuse rather than guess R's order/naming."""
    from test_shapes import facts, load
    data = load("penicillin")
    m = lmer(facts("penicillin")["formula"], data, REML=False)
    for f in (ranef, VarCorr):
        with pytest.raises(NotImplementedError, match="2 random-effects terms"):
            f(m)
