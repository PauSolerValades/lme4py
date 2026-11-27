"""Track U (leftovers sweep) vs genuine R (lme4 2.0-6, Matrix 1.7-5, R 4.5.3), bit for bit:
predict(se.fit = TRUE) and vcov(full = TRUE). Fixtures: tests/fixtures/leftovers/<case>/
from tools/gen_fixture_leftovers.R. Needs `make shared` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

import csv
import math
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
