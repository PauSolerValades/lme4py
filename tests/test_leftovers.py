"""Track U (leftovers sweep) vs genuine R (lme4 2.0-6, Matrix 1.7-5, R 4.5.3), bit for bit:
predict(se.fit = TRUE) and vcov(full = TRUE). Fixtures: tests/fixtures/leftovers/<case>/
from tools/gen_fixture_leftovers.R. Needs `make shared` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

import csv
import math
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import lmer, predict
from lme4python import inference as I

HERE = Path(__file__).parent
FX = HERE / "fixtures" / "leftovers"
CASES = sorted(p.name for p in FX.iterdir() if (p / "facts.txt").exists())


def facts(case: str) -> dict[str, str]:
    return dict(line.split("\t", 1) for line in (FX / case / "facts.txt").read_text().splitlines())


def read_csv(path: Path, classes: dict[str, str]) -> dict[str, np.ndarray]:
    """A CSV typed as R read it: NA -> nan (numeric) / None (character, factor)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert set(classes) == set(rows[0])
    out = {}
    for c, t in classes.items():
        vals = [r[c] for r in rows]
        if t in ("numeric", "integer"):
            a = np.array([np.nan if v == "NA" else float(v) for v in vals])
            out[c] = a.astype(np.int64) if t == "integer" and not np.isnan(a).any() else a
        else:
            out[c] = np.array([None if v == "NA" else v for v in vals], dtype=object) \
                if "NA" in vals else np.array(vals)
    return out


@lru_cache(maxsize=None)
def fit(case: str):
    F = facts(case)
    classes = {k[len("col_class_"):]: v for k, v in F.items() if k.startswith("col_class_")}
    kw = {"na_action": F["na_action"]} if F["na_action"] else {}
    if F["contrasts"]:
        kw["contrasts"] = dict(kv.split("=") for kv in F["contrasts"].split(";"))
    return lmer(F["formula"], read_csv(HERE / "data" / F["data"], classes),
                REML=F["REML"] == "TRUE", **kw)


def newdata(case: str, name: str):
    cls = dict(kv.split("=") for kv in facts(case)[f"ndclass_{name}"].split(";"))
    return read_csv(FX / case / f"{name}.csv", cls)


def call_args(case: str, spec: str) -> dict:
    """R's recorded arguments ('newdata=nd; re.form=~(1 | Subject)') as Python kwargs."""
    out = {}
    for item in filter(None, spec.split("; ")):
        k, v = item.split("=", 1)
        if k == "newdata":
            out["newdata"] = newdata(case, v)
        elif k == "re.form":
            out["re_form"] = math.nan if v == "NA" else v
        else:
            out[k.replace(".", "_")] = {"TRUE": True, "FALSE": False}[v]
    return out


def same(a, b) -> bool:
    """Bitwise equal, NA (R's NaN payload) and NaN compared by position (pitfall 66)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    return np.array_equal(a[~np.isnan(a)].view(np.uint64), b[~np.isnan(b)].view(np.uint64))


def se_items():
    return [(c, k[3:]) for c in CASES for k in facts(c) if k.startswith("se_")]


@pytest.mark.parametrize("case", CASES)
def test_fit_and_vcov_full_bitwise(case) -> None:
    R, F, m = read_fixture(FX / case), facts(case), fit(case)
    assert same(list(m.fixef.values()), R["fixef"]) and same(m.theta, R["theta"])
    C, names = I.vcov_full(m)
    assert same(C, R["vcov_full"])
    assert names == F["vcov_full_names"].split("\t")
    assert same(I.vcov(m, full=True), R["vcov_full"])


@pytest.mark.parametrize("case,call", se_items())
def test_predict_se_fit_as_R(case, call) -> None:
    F, m = facts(case), fit(case)
    kw = call_args(case, F[f"se_{call}"])
    if f"err_{call}" in F:
        with pytest.raises(ValueError) as e:
            predict(m, se_fit=True, **kw)
        assert str(e.value) == F[f"err_{call}"]
        return
    R = read_fixture(FX / case)
    r = predict(m, se_fit=True, **kw)
    assert same(r.fit, R[f"fit_{call}"]), "fit"
    assert same(r.se_fit, R[f"sefit_{call}"]), "se.fit"
    assert same(predict(m, **kw), R[f"fit_{call}"])          # se_fit=False: the same fit


# ---- WP-INF leftovers: terms, model.matrix attributes, getME names ----------------------

def items(F, key) -> list[str]:
    return F[key].split("\t") if F[key] else []


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("which,kw", [("terms", {}), ("termsfr", {"fixed_only": False}),
                                      ("termsre", {"random_only": True})])
def test_terms_as_R(case, which, kw) -> None:
    F, R, m = facts(case), read_fixture(FX / case), fit(case)
    from lme4python.rformula import deparse
    t = I.terms(m, **kw)
    assert [deparse(v) for v in t.variables] == items(F, f"{which}_variables")
    assert t.term_labels == items(F, f"{which}_labels")
    assert t.order == [int(x) for x in items(F, f"{which}_order")]
    assert (t.intercept, t.response) == (int(F[f"{which}_intercept"]), int(F[f"{which}_response"]))
    off = F[f"{which}_offset"]
    assert [k + 1 for k in t.offset] == ([] if off == "NULL" else [int(x) for x in off.split("\t")])
    assert np.array_equal(t.factors, R[f"{which}_factors"])


@pytest.mark.parametrize("case", CASES)
def test_model_matrix_attributes_as_R(case) -> None:
    F, R, m = facts(case), read_fixture(FX / case), fit(case)
    X = I.model_matrix(m)
    assert isinstance(X, I.ModelMatrix) and same(X, R["mm_X"])
    assert X.colnames == items(F, "mm_colnames")
    assert X.assign == [int(a) for a in items(F, "mm_assign")]
    ctr = "NULL" if X.contrasts is None else ";".join(f"{k}={v}" for k, v in X.contrasts.items())
    assert ctr == F["mm_contrasts"]
    assert X[:, :1].assign is None                        # R drops attributes on subsetting
    Z = I.model_matrix(m, "random")
    assert same(Z.x, I.getME(m, "Z").x) and I.model_matrix(m, "nonsense") is None


def _names(v) -> list:
    return [k for k, _ in v] if isinstance(v, list) else list(v)


def _vals(v) -> list:
    return [x for _, x in v] if isinstance(v, list) else list(v.values())


@pytest.mark.parametrize("case", CASES)
def test_getME_names_as_R(case) -> None:
    F, R, m = facts(case), read_fixture(FX / case), fit(case)
    L = I.getME(m, "L")
    assert same(L.x, R["L_x"]) and np.array_equal(L.perm, R["L_perm"])
    for nm in ("ST", "Tlist"):
        v = I.getME(m, nm)
        assert _names(v) == items(F, f"{nm}_names")
        for k, a in enumerate(_vals(v), 1):
            assert same(a, R[f"{nm}_{k}"]), (nm, k)
    zl = I.getME(m, "Ztlist")
    assert [("NA" if k is None else k) for k in _names(zl)] == items(F, "Ztlist_names")
    for k, A in enumerate(_vals(zl), 1):
        r = R[f"Ztlist_{k}"]
        assert A.shape == r["shape"] and same(A.x, r["x"])
        assert np.array_equal(A.i, r["i"]) and np.array_equal(A.p, r["p"])
    mm = I.getME(m, "mmList")
    assert _names(mm) == items(F, "mmList_names")
    for k, X in enumerate(_vals(mm), 1):
        assert same(X, R[f"mmList_{k}"]) and X.colnames == items(F, f"mmList_{k}_colnames")
        assert X.assign == [int(a) for a in items(F, f"mmList_{k}_assign")]
        ctr = "NULL" if X.contrasts is None else ";".join(f"{a}={b}" for a, b in X.contrasts.items())
        assert ctr == F[f"mmList_{k}_contrasts"]
    da = I.getME(m, "devarg")
    assert list(da) == items(F, "devarg_names") and same(list(da.values()), R["devarg"])
    assert math.isnan(I.getME(m, "glmer.nb.theta")) and F["nb_theta"] == "NA"
    assert list(I.getME(m, "ALL")) == items(F, "ALL_names")


@pytest.mark.parametrize("case", CASES)
def test_getME_devfun_as_R(case) -> None:
    """getME(m, "devfun") works on the fit's own C objects: evaluating it moves the
    fit's live state (u) as in R. A fresh fit, so other tests keep theirs."""
    fit.cache_clear()
    try:
        R, m = read_fixture(FX / case), fit(case)
        df = I.getME(m, "devfun")
        da = np.array(list(I.getME(m, "devarg").values()))
        assert same([df(da), df(da * 1.1 + 0.01)], R["devfun_at"])
        for nm in ("u", "b", "mu", "RX"):
            assert same(np.ravel(I.getME(m, nm), order="F"), R[f"{nm}_after_devfun"]), nm
        assert same(I.getME(m, "Lambdat").x, R["Lambdat_after_devfun"])
    finally:
        fit.cache_clear()


# ---- controls: each mechanism the port copies from R must be visible in the fixtures ----

def test_control_numpy_quadratic_form_fails() -> None:
    """quad.tdiag in numpy's order (ZX @ C, then a row sum) is not R's bits."""
    from lme4python.inference import _csc_dense, _vcov_full
    bad = 0
    for case in CASES:
        m, r = fit(case), read_fixture(FX / case)["sefit_default"]
        C = _vcov_full(m, m.sigma)[0]
        ZX = np.hstack([_csc_dense(m.pp.pp.Zt).T, m.pp.pp.X])
        if len(r) == ZX.shape[0]:
            bad += not same(np.sqrt(((ZX @ C) * ZX).sum(1)), r)
    assert bad >= 7


def test_control_numpy_crossprod_fails() -> None:
    """vcov_full's crossprod(Minv) as numpy's M.T @ M (BLAS) is not cholmod_aat's bits."""
    from lme4python import inference
    orig, bad = inference._crossprod_sparse, 0
    try:
        inference._crossprod_sparse = lambda M, Mm: (M.T @ M, Mm.T.astype(int) @ Mm.astype(int) > 0)
        bad = sum(not same(I.vcov_full(fit(c))[0], read_fixture(FX / c)["vcov_full"]) for c in CASES)
    finally:
        inference._crossprod_sparse = orig
    assert bad >= 5


def test_control_unpadded_fit_fails() -> None:
    """predict(re.form = NA) of an na.exclude fit is napredict()-padded, as R."""
    from lme4python.prediction import _predict
    m = fit("na_exclude")
    assert len(_predict(m, None, None, False, False)) == 166
    assert len(read_fixture(FX / "na_exclude")["fit_NA_"]) == 180


def test_control_intended_subset_fails() -> None:
    """R's se.fit for re.form = ~(1|sample) on Penicillin keeps Cmat's first 6 rows
    (plate's), not sample's (keep_idx[seq_along(mask)]): the 'intended' subset differs."""
    from lme4python.inference import _csc_dense, _vcov_full
    m = fit("penicillin")
    C, _, names = _vcov_full(m, m.sigma)
    keep = [k for k, n in enumerate(names) if n.startswith("sample.") or n == "(Intercept)"]
    C = C[np.ix_(keep, keep)]
    ZX = np.hstack([_csc_dense(m.pp.pp.Zt).T[:, 24:], m.pp.pp.X])
    tc = np.zeros(ZX.shape)
    for k in range(ZX.shape[1]):
        tc += ZX[:, k][:, None] * C[k][None, :]
    acc = np.zeros(ZX.shape[0])
    for j in range(ZX.shape[1]):
        acc += (tc * ZX)[:, j]
    assert not same(np.sqrt(acc), read_fixture(FX / "penicillin")["sefit_sample"])


def test_control_frame_terms_need_expanded_formula() -> None:
    """R's frame formula is (x || g) expanded: subbars of `(0 + Days | Subject)` drops
    the intercept; the unexpanded formula keeps it."""
    from lme4python.rformula import no_specials_, parse, subbars, terms_formula
    m = fit("dblvert")
    t = terms_formula(subbars(no_specials_(parse(m.call["formula"]))))
    assert t.intercept == 1 and facts("dblvert")["termsfr_intercept"] == "0"


def test_control_rankdef_assign_needs_keep() -> None:
    """chkRank.drop.cols keeps asgn[keep]: the model.matrix assign before the drop is longer."""
    from lme4python.rformula import fixed_part
    m, info = fit("cake_rankdef"), {}
    c = m.call
    fixed_part(c["formula"], c["data"], assign_out=info)
    assert info["assign"] != [int(a) for a in items(facts("cake_rankdef"), "mm_assign")]


def test_control_devfun_live_u_and_sorted_mmList_fail() -> None:
    """After devfun the live u is not R's u slot; mmList unsorted is not R's order;
    ST without diag(ST) <- diag(L) is not R's."""
    fit.cache_clear()
    try:
        m = fit("sleepstudy")
        df = I.getME(m, "devfun")
        df(np.array(list(I.getME(m, "devarg").values())) * 1.1 + 0.01)
        assert not same(m.pp.u(1.0), read_fixture(FX / "sleepstudy")["u_after_devfun"])
    finally:
        fit.cache_clear()
    from lme4python.modular import parse_formula
    m = fit("three_terms")
    assert [b.name for b in parse_formula(m.call["formula"]).bars] != items(facts("three_terms"), "mmList_names")
    st = I.getME(fit("sleepstudy"), "ST")["Subject"]
    L = np.array([[m_ := fit("sleepstudy").theta[0], 0], fit("sleepstudy").theta[1:]])
    assert not same(L @ np.diag(1 / np.diag(L)), read_fixture(FX / "sleepstudy")["ST_1"])
    assert same(st, read_fixture(FX / "sleepstudy")["ST_1"]) and m_ > 0


# ---- CHOLMOD error-handler parity (DESIGN D6 open; docs/tracks/ESCALATION_U.md) ------------

CH = FX / "cholmod_notposdef"


def _cholmod_calls():
    F = dict(line.split("\t", 1) for line in (CH / "cholmod.txt").read_text().splitlines())
    R = read_fixture(CH)
    m = fit("sleepstudy")                 # the same genuine fit (REML) as R's
    df = I.getME(m, "devfun")
    out = []
    for k in range(1, 6):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                got = ("dev", df(R[f"theta_{k}"]))
            except RuntimeError as e:
                got = ("error", str(e))
        want = ("error", F[f"error_{k}"]) if f"error_{k}" in F else ("dev", R[f"dev_{k}"][0])
        out.append((got, want, [str(x.message) for x in w], F[f"warnings_{k}"]))
    fit.cache_clear()                     # devfun moved the cached fit's C objects
    return out


def test_cholmod_not_posdef_values_as_R() -> None:
    """At theta where L L' = LamtUt LamtUt' + I is numerically not positive definite
    CHOLMOD continues with a zero pivot: the deviance (NaN) and R's later
    'Downdated VtV' errors are R's."""
    for got, want, _, _ in _cholmod_calls():
        assert got[0] == want[0]
        assert got[1] == want[1] if got[0] == "error" else same(got[1], want[1])


@pytest.mark.xfail(strict=True, reason="ESCALATION_U: R's Matrix installs a CHOLMOD error "
                   "handler (warnings 'CHOLMOD warning ...'); the core's cholmod_start has none")
def test_cholmod_warnings_as_R() -> None:
    for _, _, w, rw in _cholmod_calls():
        assert w == (rw.split("\t") if rw else [])
