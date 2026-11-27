"""Track N (WP-DIAG): diagnostics vs R (tests/fixtures/diagnostics/<case>, written
by tools/gen_fixture_diagnostics.R from genuine lmer() fits on tests/data CSVs).
Every quantity bitwise (NaN = R's NA, compared as NaN). Needs `make shared`.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import lmer, ranef, residuals

HERE = Path(__file__).parent
FX = HERE / "fixtures" / "diagnostics"
CASES = sorted(p.name for p in FX.iterdir() if (p / "facts.txt").exists())


def facts(case: str) -> dict[str, list[str]]:
    out = {}
    for line in (FX / case / "facts.txt").read_text().splitlines():
        k, _, v = line.partition("\t")
        out[k] = v.split("\t")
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
            assert "NA" not in vals
            out[c] = np.array(vals, dtype=np.int64)
        else:
            out[c] = np.array([None if v == "NA" else v for v in vals], dtype=object)
    return out


def fit(case: str):
    F = facts(case)
    kw = {k[4:].replace(".", "_"): v[0] for k, v in F.items() if k.startswith("arg_")}
    return lmer(F["formula"][0], load(case), REML=F["REML"] == ["TRUE"], **kw)


@pytest.fixture(scope="module")
def fits():
    cache = {}

    def get(case):
        if case not in cache:
            cache[case] = (fit(case), read_fixture(FX / case), facts(case))
        return cache[case]
    return get


def bits(v) -> bytes:
    """Bits, every NaN canonical (R's NA and NaN are both NaN here)."""
    a = np.asarray(v, dtype="<f8")
    return np.where(np.isnan(a), np.nan, a).tobytes()


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype="<f8"), np.asarray(b, dtype="<f8")
    if a.ndim == 0:                                 # an R scalar is a length-1 vector
        a = a.reshape(1)
    return a.shape == b.shape and bits(a) == bits(b)


@pytest.mark.parametrize("case", CASES)
def test_fit_is_R(fits, case) -> None:
    """Precondition for every check below: the fit itself is R's, bit for bit."""
    m, R, _ = fits(case)
    assert same(list(m.fixef.values()), R["fixef"])
    assert same(m.theta, R["theta"]) and same(m.sigma, R["sigma"])


@pytest.mark.parametrize("case", CASES)
def test_ranef_condVar(fits, case) -> None:
    """attr(ranef(m)[[i]], "postVar") (condVar = TRUE is R's default), the drop = TRUE
    vectors' postVar, whichel, and condVar = FALSE (no attribute)."""
    m, R, F = fits(case)
    re = ranef(m)
    assert list(re) == F["ranef_names"]
    for i, f in enumerate(re.values(), 1):
        if f"postVar_{i}_names" in F:
            assert isinstance(f.postVar, dict) and list(f.postVar) == F[f"postVar_{i}_names"]
            for k, v in enumerate(f.postVar.values(), 1):
                assert same(v, R[f"postVar_{i}_{k}"]), (i, k)
        else:
            assert same(f.postVar, R[f"postVar_{i}"]), i
    rd = ranef(m, drop=True)
    for i, el in enumerate(rd.values(), 1):
        if f"postVardrop_{i}" in R:
            assert same(el.postVar, R[f"postVardrop_{i}"]), i
        else:
            assert len(el.columns) > 1
    last = list(re)[-1]
    w = ranef(m, whichel=[last])
    assert list(w) == [last] and bits(np.asarray(w[last].postVar if not isinstance(
        w[last].postVar, dict) else list(w[last].postVar.values())[0])) == bits(np.asarray(
            re[last].postVar if not isinstance(re[last].postVar, dict) else list(re[last].postVar.values())[0]))
    assert all(f.postVar is None for f in ranef(m, condVar=False).values())


def _lambdat_dense(m) -> np.ndarray:
    Lt = m.pp.pp.Lambdat
    B = np.zeros(Lt.shape)
    for c in range(Lt.shape[1]):
        B[Lt.i[Lt.p[c]:Lt.p[c + 1]], c] = Lt.x[Lt.p[c]:Lt.p[c + 1]]
    return B


@pytest.mark.parametrize("case", CASES)
def test_chm_solve_A(fits, case) -> None:
    """Our port of CHOLMOD's simplicial solve = Matrix's solve(L, Lambdat, "A")."""
    from lme4python.diagnostics import chm_solve
    m, R, _ = fits(case)
    assert same(chm_solve(m.pp.L(), _lambdat_dense(m), "A"), R["solveA_Lambdat"])


def test_chm_solve_kernel_control(fits) -> None:
    """Control: CHOLMOD's result depends on the block of 4 right-hand sides a
    column is solved in (no 3-column chains in the 4-column L' kernel): solving
    each column alone differs from R on multi_term, and so does using 3-chains
    for every block."""
    import lme4python.diagnostics as D
    m, R, _ = fits("multi_term")
    L, B = m.pp.L(), _lambdat_dense(m)
    alone = np.column_stack([D.chm_solve(L, B[:, [c]], "A")[:, 0] for c in range(B.shape[1])])
    assert not same(alone, R["solveA_Lambdat"])
    orig = D._ltsolve
    try:
        D._ltsolve = lambda L, X, chain3=True: orig(L, X, True)
        assert not same(D.chm_solve(L, B, "A"), R["solveA_Lambdat"])
    finally:
        D._ltsolve = orig


@pytest.mark.parametrize("case", CASES)
def test_residual_types(fits, case) -> None:
    """residuals(m, type, scaled) for every lmer type (names: tests below); "partial"
    stops with R's message; R's partial matching of type (match.arg)."""
    m, R, F = fits(case)
    for ty in ("response", "working", "pearson", "deviance"):
        assert same(residuals(m, ty), R[f"resid_{ty}"]), ty
        assert same(residuals(m, ty, scaled=True), R[f"resid_{ty}_scaled"]), ty
    assert same(residuals(m, "pear"), R["resid_pearson"])
    with pytest.raises(NotImplementedError, match=F["resid_partial_error"][0]):
        residuals(m, "partial")
    with pytest.raises(ValueError, match="should be one of"):
        residuals(m, "nonsense")


def test_residual_types_control(fits) -> None:
    """Control: with prior weights pearson (sqrt(w) (y - mu)) differs from response."""
    m, R, _ = fits("weights_na")
    assert not same(R["resid_pearson"], R["resid_response"])
    assert not same(residuals(m, "response"), R["resid_pearson"])


@pytest.mark.parametrize("case", CASES)
def test_hatvalues(fits, case) -> None:
    from lme4python.diagnostics import hatvalues
    m, R, _ = fits(case)
    assert same(hatvalues(m), R["hatvalues"])


@pytest.mark.parametrize("case", CASES)
def test_cooks_rstudent(fits, case) -> None:
    from lme4python.diagnostics import cooks_distance, rankMatrix, rstudent
    m, R, _ = fits(case)
    assert rankMatrix(m.pp.pp.X) == R["rankX"][0]
    assert same(cooks_distance(m), R["cooks"])
    assert same(rstudent(m), R["rstudent"])


def test_hatvalues_control(fits) -> None:
    """Control: crossprod(RZX, CL) summed by numpy's BLAS instead of cholmod_sdmult's
    order changes hatvalues on 3 of the R cases."""
    import lme4python.diagnostics as D
    orig = D._crossprod_dense_by
    try:
        D._crossprod_dense_by = lambda S, Dm: Dm.T @ S
        assert not same(D.hatvalues(fits("cs")[0]), fits("cs")[1]["hatvalues"])
    finally:
        D._crossprod_dense_by = orig


@pytest.mark.parametrize("case", CASES)
def test_rePCA(fits, case) -> None:
    from lme4python.diagnostics import rePCA
    m, R, F = fits(case)
    pc = rePCA(m)
    assert list(pc) == F["rePCA_names"]
    for i, p in enumerate(pc.values(), 1):
        assert same(p.sdev, R[f"rePCA_{i}_sdev"]) and same(p.rotation, R[f"rePCA_{i}_rotation"]), i
        assert p.center is False and p.scale is False
        imp = p.summary()
        assert same(imp.values, R[f"rePCA_{i}_importance"]), i
        assert imp.rownames == F[f"rePCA_{i}_importance_rownames"]
        assert imp.colnames == [c for c in F[f"rePCA_{i}_importance_colnames"] if c]


def test_rePCA_control(fits) -> None:
    """Controls: one PCA per term instead of per factor (R bdiag's a factor's terms)
    fails on the || case; unrounded proportions fail summary's importance."""
    from lme4python.diagnostics import Prcomp, _la_svd, rePCA
    m, R, _ = fits("doublebar")
    per_term = [Prcomp(*_la_svd(rc.getLambda())) for rc in m.reCovs]
    assert not same(per_term[0].sdev, R["rePCA_1_sdev"])
    p = rePCA(fits("ss_ml")[0])["Subject"]
    v = p.sdev * p.sdev
    assert not same(np.vstack([p.sdev, v / v.sum(), np.cumsum(v / v.sum())]),
                    fits("ss_ml")[1]["rePCA_1_importance"])


def test_chm_solve_refuses_supernodal(fits) -> None:
    """The port covers simplicial LL' factors only; a supernodal one must raise,
    not give numbers (R would go through BLAS there)."""
    import dataclasses
    from lme4python.diagnostics import chm_solve
    L = fits("ss_ml")[0].pp.L()
    sup = dataclasses.replace(L, type=(L.type[0], 1, 1, 1, 0, 0))
    with pytest.raises(NotImplementedError, match="supernodal"):
        chm_solve(sup, np.eye(L.Dim[0]), "A")
    with pytest.raises(NotImplementedError):
        chm_solve(L, np.eye(L.Dim[0]), "LD")
