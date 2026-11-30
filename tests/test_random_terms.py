"""Track J (WP-RE): random-effects breadth vs R (tests/fixtures/random/<case>,
written by tools/gen_fixture_random.R from genuine lFormula()/lmer(REML=FALSE)
calls and the accessors of that fit). Data: tests/data/<dataset>.csv typed per
R's column classes (facts.txt). Needs `zig build` and PyPI nlopt==2.11.0.
"""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import numpy as np
import pytest

import lme4python.driver as driver
from fixtures_io import read_fixture
from lme4python import VarCorr, fitted, lFormula, lmer, ranef, residuals
from test_lmer_sleepstudy import bits, describe, first_trace_diff

HERE = Path(__file__).parent
FX = HERE / "fixtures" / "random"
_TYPES = {"numeric": np.float64, "integer": np.int64, "factor": str, "character": str}
ALL = sorted(p.name for p in FX.iterdir() if (p / "facts.txt").exists())
FULL = [c for c in ALL if not c.startswith("acc_")]


def facts(case: str) -> dict[str, list[str]]:
    """key -> items (TAB-separated in the file; the literal NA -> None)."""
    out = {}
    for line in (FX / case / "facts.txt").read_text().splitlines():
        k, _, v = line.partition("\t")
        out[k] = [None if x == "NA" else x for x in v.split("\t")]
    return out


def one(F, key) -> str:
    return "\t".join(F[key])


def load(case: str) -> dict[str, np.ndarray]:
    F = facts(case)
    with open(HERE / "data" / one(F, "data"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    classes = {k[len("col_class_"):]: one(F, k) for k in F if k.startswith("col_class_")}
    assert set(classes) == set(rows[0])
    return {c: np.array([r[c] for r in rows]).astype(_TYPES[t]) for c, t in classes.items()}


def _csc_equal(m, ref) -> bool:
    return (m.shape == ref["shape"] and all(
        getattr(m, k).dtype == ref[k].dtype and np.array_equal(getattr(m, k), ref[k])
        for k in ("x", "i", "p")))


def lformula_mismatches(case: str, formula: str | None = None, data=None) -> list[str]:
    R, F = read_fixture(FX / case), facts(case)
    lf = lFormula(formula or one(F, "formula"), load(case) if data is None else data, REML=False)
    rt = lf.reTrms
    dense = {"X": lf.X, "y": lf.y.astype(np.float64), "Lind": rt.Lind, "theta0": rt.theta,
             "par0": getattr(rt, "par", rt.theta), "lower": rt.lower, "upper": rt.upper}
    bad = [k for k, v in dense.items()
           if not (v.dtype == R[k].dtype and v.shape == R[k].shape and np.array_equal(v, R[k]))]
    bad += [k for k in ("Zt", "Lambdat") if not _csc_equal(getattr(rt, k), R[k])]
    gn = list(rt.flist)
    meta = {"X_colnames": lf.X_colnames, "cnms_names": [g for g, _ in rt.cnms],
            "term_names": rt.term_names, "flist": gn,
            "flist_assign": [str(gn.index(g) + 1) for g, _ in rt.cnms],
            "nl": [str(v) for v in rt.nl]}
    meta.update({f"cnms_{i + 1}": c for i, (_, c) in enumerate(rt.cnms)})
    meta.update({f"levels_{i + 1}": list(f.levels) for i, f in enumerate(rt.flist.values())})
    bad += [k for k, v in meta.items() if F.get(k) != list(v)]
    return sorted(bad)


def fit(case: str, formula: str | None = None, data=None):
    driver.TRACE = []
    try:
        m = lmer(formula or one(facts(case), "formula"), load(case) if data is None else data,
                 REML=False)
        # the R tracer records `rho$pp$theta + 0`, which turns -0 into +0 (cs: 0 * rho < 0)
        return m, [(ph, th + 0.0, d) for ph, th, d in driver.TRACE]
    finally:
        driver.TRACE = None


def accessor_diffs(m, R, F) -> list[str]:
    """Names of the accessor quantities that differ from R's (values bitwise,
    names exactly)."""
    bad = []

    def same(name, ok):
        if not ok:
            bad.append(name)

    re = ranef(m)
    same("ranef_names", list(re) == F["ranef_names"])
    for i, f in enumerate(re.values(), 1):
        same(f"ranef_{i}_rownames", f.row_names == F[f"ranef_{i}_rownames"])
        same(f"ranef_{i}_colnames", list(f.columns) == F[f"ranef_{i}_colnames"])
        same(f"ranef_{i}", bits(np.column_stack(list(f.columns.values()))) == bits(R[f"ranef_{i}"]))
    rd = ranef(m, drop=True)
    for i, (g, el) in enumerate(rd.items(), 1):
        kind = F[f"ranefdrop_{i}_kind"]
        if isinstance(el, dict):        # R named numeric vector
            ok = kind == ["numeric"] and list(el) == F[f"ranefdrop_{i}_names"] and \
                bits(list(el.values())) == bits(next(iter(re[g].columns.values())))  # R: identical()
        else:
            ok = kind == ["data.frame"] and el.row_names == re[g].row_names
        same(f"ranefdrop_{i}", ok)
    same("ranef_whichel_last", list(ranef(m, whichel=[list(re)[-1]])) == F["ranef_whichel_last"])
    vc = VarCorr(m)
    same("VarCorr_names", list(vc.groups) == F["VarCorr_names"])
    same("VarCorr_useSc", vc.useSc == (F["VarCorr_useSc"] == ["TRUE"]))
    same("VarCorr_sc", bits(vc.sc) == bits(R["VarCorr_sc"]))
    for i, v in enumerate(vc.groups.values(), 1):
        dn = F[f"VarCorr_{i}_dimnames"]
        same(f"VarCorr_{i}_class", F[f"VarCorr_{i}_class"] == [f"vcmat_{getattr(v, 'type', 'us')}",
                                                                 "matrix", "array"])
        same(f"VarCorr_{i}_dimnames", v.names == dn and list(v.stddev) == dn)
        same(f"VarCorr_{i}_cov", bits(v.cov) == bits(R[f"VarCorr_{i}_cov"]))
        same(f"VarCorr_{i}_stddev", bits(list(v.stddev.values())) == bits(R[f"VarCorr_{i}_stddev"]))
        same(f"VarCorr_{i}_correlation", bits(v.correlation) == bits(R[f"VarCorr_{i}_correlation"]))
    for order in ("cov.last", "lower.tri"):
        k = "vcdf_" + order.replace(".", "_")
        d = vc.as_data_frame(order)
        for col in ("grp", "var1", "var2"):
            same(f"{k}_{col}", d[col] == F[f"{k}_{col}"])
        for col in ("vcov", "sdcor"):
            same(f"{k}_{col}", bits(d[col]) == bits(R[f"{k}_{col}"]))
    fi, rs = fitted(m), residuals(m)
    rownames = [str(i + 1) for i in range(len(fi))]     # D11 E2: R's names = index + 1
    same("fitted", bits(fi) == bits(R["fitted"]))
    same("residuals", bits(rs) == bits(R["residuals"]))
    same("fitted_names", F["fitted_names"] == rownames)
    same("residuals_names", F["residuals_names"] == rownames)
    return bad


@pytest.fixture(scope="module")
def fits():
    cache = {}

    def get(case):
        if case not in cache:
            cache[case] = fit(case)
        return cache[case]
    return get


# ---- R cases ----------------------------------------------------------------------

@pytest.mark.parametrize("case", FULL)
def test_lformula_arrays_equal_R(case) -> None:
    assert lformula_mismatches(case) == []


@pytest.mark.parametrize("case", FULL)
def test_devfun_trace_bitwise_equal_to_R(fits, case) -> None:
    R = read_fixture(FX / case)
    m, trace = fits(case)
    k = first_trace_diff(trace, R)
    print(f"{case}: calls ours {len(trace)}, R {len(R['trace_deviance'])}")
    assert k is None, describe(trace, k, R)


@pytest.mark.parametrize("case", FULL)
def test_fit_bitwise_equal_to_R(fits, case) -> None:
    R, F = read_fixture(FX / case), facts(case)
    m, _ = fits(case)
    assert list(m.fixef) == F["X_colnames"]
    assert bits(list(m.fixef.values())) == bits(R["fixef"])
    assert bits(m.theta) == bits(R["theta"])
    for k in ("sigma", "logLik", "deviance"):
        assert bits(getattr(m, k)) == bits(R[k][0]), k
    oi = m.optinfo
    assert oi.feval == int(R["optinfo_feval"][0])
    assert oi.conv.opt == int(R["optinfo_conv_opt"][0])
    assert oi.message == one(F, "optinfo_message")
    assert len(oi.warnings) == int(one(F, "optinfo_warnings_count"))
    assert " | ".join(f"messages={x}" for x in oi.conv.lme4.messages) == one(F, "optinfo_conv_lme4")
    assert bits(oi.val) == bits(R["optinfo_val"])
    if "optinfo_derivs_gradient" in R:
        assert bits(oi.derivs.gradient) == bits(R["optinfo_derivs_gradient"])
        assert bits(oi.derivs.Hessian) == bits(R["optinfo_derivs_Hessian"])
    else:
        assert oi.derivs is None


@pytest.mark.parametrize("case", ALL)
def test_accessors_bitwise_equal_to_R(fits, case) -> None:
    m, _ = fits(case)
    assert accessor_diffs(m, read_fixture(FX / case), facts(case)) == []


# ---- controls -----------------------------------------------------------------------

@pytest.mark.parametrize("case", ["repeated_names", "crossed_slope"])
def test_control_one_ulp_in_R_fixture_fails(fits, case) -> None:
    """One value of each accessor array one ulp off is caught as exactly that key."""
    m, _ = fits(case)
    R, F = read_fixture(FX / case), facts(case)
    keys = [k for k in R if k.startswith(("ranef_", "VarCorr_", "vcdf_", "fitted", "residuals"))]
    assert len(keys) > 10
    for key in keys:
        R2 = copy.deepcopy(R)
        a = R2[key].reshape(-1, order="F")
        a[a.size // 2] = np.nextafter(a[a.size // 2], np.inf)
        assert accessor_diffs(m, R2, F) == [key], key


def test_control_make_names(fits, monkeypatch) -> None:
    """VarCorr names with a repeated factor are R's make.names(unique = TRUE)
    (Subject.Half, Subject, Subject.1); plain names would repeat Subject."""
    import lme4python.accessors as acc
    monkeypatch.setattr(acc, "make_names", lambda n, unique=False: [f"{x}#{i}" for i, x in enumerate(n)])
    m, _ = fits("repeated_names")
    bad = accessor_diffs(m, read_fixture(FX / "repeated_names"), facts("repeated_names"))
    assert bad == ["VarCorr_names", "vcdf_cov_last_grp", "vcdf_lower_tri_grp"]


def test_control_ranef_term_order(fits) -> None:
    """ranef of a repeated factor: columns in term order; swapped -> caught."""
    m, _ = fits("repeated_names")
    F = facts("repeated_names")
    i = F["ranef_names"].index("Subject") + 1
    F[f"ranef_{i}_colnames"] = F[f"ranef_{i}_colnames"][::-1]
    assert accessor_diffs(m, read_fixture(FX / "repeated_names"), F) == [f"ranef_{i}_colnames"]


def test_make_names_as_R() -> None:
    """R 4.5.3: make.names(x, unique = TRUE), make.unique (run by hand, notes)."""
    from lme4python.accessors import make_names, make_unique
    x = ["a:b", "a", "a", "a.1", "1x", ".2a", "if", "_z", "a b", "Subject.Half", "Subject:Half",
         "Subject", "Subject", "TRUE", "...", "..1", "é:x", ""]
    assert make_names(x, unique=True) == [
        "a.b", "a", "a.2", "a.1", "X1x", "X.2a", "if.", "X_z", "a.b.1", "Subject.Half",
        "Subject.Half.1", "Subject", "Subject.1", "TRUE.", "...", "..1", "é.x", "X"]
    assert make_unique(["a", "a", "a.1", "a", "b", "b.1", "b"]) == \
        ["a", "a.2", "a.1", "a.3", "b", "b.1", "b.2"]


def test_deparse_as_R() -> None:
    """Column names of transformed random-term variables = R's deparse()
    (R facts: tests/fixtures/random/deparse.txt)."""
    from lme4python.modular import _deparse, _parse_expr
    lines = (FX / "deparse.txt").read_text().splitlines()
    assert len(lines) > 20
    for line in lines:
        src, r = line.split("\t")
        assert _deparse(_parse_expr(src)) == r, src


def test_tcrossprod_nc3_nc4_as_R_openblas() -> None:
    """mkVarCorr's tcrossprod(Li) for nc = 3, 4 (3000 random Li each): ours bitwise
    (Track E verified nc = 2 only). Control: the chain without FMA differs."""
    from lme4python.accessors import _tcrossprod
    R = read_fixture(FX / "tcrossprod")
    for nc in (3, 4):
        th, tc = R[f"theta_nc{nc}"], R[f"tcrossprod_nc{nc}"]
        r, c = np.triu_indices(nc)
        ours, plain = [], []
        for t in th.T:
            L = np.zeros((nc, nc))
            L[c, r] = t
            ours.append(_tcrossprod(L).ravel(order="F"))
            P = np.empty((nc, nc))
            for i in range(nc):
                for j in range(nc):
                    acc = L[i, 0] * L[j, 0]
                    for k in range(1, nc):
                        acc = acc + L[j, k] * L[i, k]
                    P[i, j] = acc
            plain.append(P.ravel(order="F"))
        assert bits(np.column_stack(ours)) == bits(tc)
        n_plain = sum(not np.array_equal(p, t) for p, t in zip(plain, tc.T))
        print(f"nc={nc}: plain-sum mismatches {n_plain} / {th.shape[1]}")
        assert n_plain > 0


@pytest.mark.parametrize("case, formula, expect", [
    # (0 + x | g) vs (x | g)
    ("zero_slope", "Reaction ~ Days + (Days|Subject)",
     ["Lambdat", "Lind", "Zt", "cnms_1", "lower", "par0", "term_names", "theta0", "upper"]),
    # no intercept: the first factor gets every level; with one, treatment contrasts
    ("factor_full", "angle ~ temp + (recipe|replicate)", ["Zt", "cnms_1", "term_names"]),
    # model.matrix column order follows the formula
    ("factor_numeric", "Reaction ~ Days + (0 + Half + Days|Subject)", ["Zt", "cnms_1", "term_names"]),
    # || with a factor: (1|g) + (0 + f|g), f with every level
    ("factor_double", "angle ~ temp + (recipe|replicate)",
     ["Lambdat", "Lind", "Zt", "cnms_1", "cnms_names", "flist_assign", "lower", "nl", "par0",
      "term_names", "theta0", "upper"]),
])
def test_control_random_lhs(case, formula, expect) -> None:
    assert lformula_mismatches(case, formula) == expect


def test_control_transform_values_one_ulp(monkeypatch) -> None:
    """log(Days + 1) one ulp off (libm log * (1 + 2^-52)): Zt and the trace differ."""
    import math
    import lme4python.modular as modular
    monkeypatch.setitem(modular._FUNS, "log", lambda v: math.log(v) * (1 + 2.0 ** -52))
    assert lformula_mismatches("transform_log") == ["Zt"]
    _, trace = fit("transform_log")
    assert first_trace_diff(trace, read_fixture(FX / "transform_log")) is not None


def test_transform_spelling_irrelevant_as_R() -> None:
    """R deparses the call: log(Days+1) and log( Days + 1 ) are the same column."""
    assert lformula_mismatches("transform_log", "Reaction ~ Days + (log( Days+1 ) | Subject)") == []


# ---- covariance structures (lme4 2.x Covariance classes) ----------------------------

COV = FX / "covariance"


def covariance_mismatches(key: str, Rc=None) -> list[str]:
    """Covariance methods vs R on 40 random par (fixture random/covariance)."""
    from lme4python.modular import Covariance
    Rc = read_fixture(COV) if Rc is None else Rc
    kind, *mid, ncs = key.split("_")
    hom = {"het": False, "hom": True}.get(mid[0], False) if mid else False
    nc = int(ncs[2:])
    obj = Covariance(kind, nc, hom)
    bad = []
    for name, ours in [("par0", obj.par), ("lower", obj.getLower()), ("upper", obj.getUpper()),
                       ("thetaIndex", obj.getThetaIndex()), ("dp", obj.getLambdat_dp()),
                       ("i", obj.getLambdat_i())]:
        R = Rc[f"{key}_{name}"]
        if not (len(ours) == len(R) and bits(np.asarray(ours, float)) == bits(R.astype(float))):
            bad.append(name)
    P = Rc[f"{key}_par"]
    th = [obj.setPar(p).getTheta() for p in P.T]
    pb = [obj.setTheta(t).par for t in Rc[f"{key}_theta"].T]
    la = [obj.setTheta(t).getLambda().ravel(order="F") for t in Rc[f"{key}_theta"].T]
    for name, ours in [("theta", th), ("parback", pb), ("Lambda", la)]:
        if bits(np.column_stack(ours)) != bits(Rc[f"{key}_{name}"]):
            bad.append(name)
    return bad


@pytest.mark.parametrize("key", (COV / "keys.txt").read_text().split())
def test_covariance_methods_as_R(key) -> None:
    assert covariance_mismatches(key) == []


def test_covariance_control_one_ulp_in_R_fixture_fails() -> None:
    Rc = read_fixture(COV)
    for key in ("cs_het_nc3", "ar1_hom_nc4", "diag_het_nc2", "us_nc3"):
        for name in ("theta", "parback", "Lambda"):
            R2 = copy.deepcopy(Rc)
            a = R2[f"{key}_{name}"].reshape(-1, order="F")
            k = int(np.flatnonzero(a)[len(np.flatnonzero(a)) // 2])
            a[k] = np.nextafter(a[k], np.inf)
            bad = covariance_mismatches(key, R2)
            # R's theta is also the input of setTheta (parback, Lambda)
            assert bad == [name] if name != "theta" else bad[0] == "theta", (key, name, bad)


def test_control_r_pow_one_ulp(monkeypatch) -> None:
    """ar1's rho^k (R_pow) one ulp off: getTheta differs, and the ar1 fit's trace."""
    import lme4python.modular as modular
    orig = modular._r_pow
    monkeypatch.setattr(modular, "_r_pow", lambda x, y: orig(x, y) * (1 + 2.0 ** -52))
    assert "theta" in covariance_mismatches("ar1_hom_nc4")
    _, trace = fit("ar1_hom")
    assert first_trace_diff(trace, read_fixture(FX / "ar1_hom")) is not None


def test_control_r_log_one_ulp(fits, monkeypatch) -> None:
    """ar1 setTheta (hom = FALSE) uses exp(log|v| - k log|rho|): log one ulp off
    changes par (and VarCorr, which reads getLambda(setTheta(theta)))."""
    import lme4python.modular as modular
    orig = modular._r_log
    monkeypatch.setattr(modular, "_r_log", lambda x: orig(x) * (1 + 2.0 ** -52))
    assert "parback" in covariance_mismatches("ar1_het_nc4")


@pytest.mark.parametrize("case, formula, expect", [
    ("diag_slope", "Reaction ~ Days + (Days|Subject)",
     ["Lambdat", "Lind", "lower", "par0", "theta0", "upper"]),
    # ar1's hom default is TRUE (diag/cs: FALSE)
    ("ar1_hom", "Reaction ~ Days + ar1(0 + Phase|Subject, hom = FALSE)",
     ["Lambdat", "Lind", "lower", "par0", "theta0", "upper"]),
    ("cs_factor", "angle ~ temp + cs(0 + recipe|replicate, hom = TRUE)",
     ["Lambdat", "Lind", "lower", "par0", "theta0", "upper"]),
])
def test_control_covariance_structure(case, formula, expect) -> None:
    assert lformula_mismatches(case, formula) == expect


def test_control_vcmat_class(fits) -> None:
    m, _ = fits("cs_hom")
    F = facts("cs_hom")
    F["VarCorr_1_class"] = ["vcmat_cs", "matrix", "array"]
    assert accessor_diffs(m, read_fixture(FX / "cs_hom"), F) == ["VarCorr_1_class"]


def test_structured_skips_nobs_vs_nRE_as_R() -> None:
    """R (generator): 180 random effects for 180 observations pass lFormula with
    diag() (.anyStructured -> check.nobs.vs.nRE ignored) and stop with us."""
    data = load("ar1_hom")
    assert lFormula("Reaction ~ Days + diag(0 + fDays|Subject)", data).reTrms.Zt.shape[0] == 180
    with pytest.raises(ValueError, match=r"^number of observations \(=180\) <= number of random "
                       r"effects \(=180\) for term \(0 \+ fDays \| Subject\)"):
        lFormula("Reaction ~ Days + (0 + fDays|Subject)", data)


def test_special_arguments() -> None:
    data = load("ar1_hom")
    with pytest.raises(ValueError, match="'hom' is not TRUE or FALSE"):
        lFormula("Reaction ~ Days + diag(Days|Subject, hom = 1)", data)
    with pytest.warns(UserWarning, match="ignored"):
        lFormula("Reaction ~ Days + diag(Days|Subject, foo = 1)", data)
    with pytest.raises(NotImplementedError, match=r"`\|\|` inside cs\(\)"):
        lFormula("Reaction ~ Days + cs(Days||Subject)", data)


def test_control_ranef_drop(fits) -> None:
    """drop=True: penicillin's one-column frames are vectors in R; claiming a
    frame (or a vector for a two-column frame) is caught."""
    m, _ = fits("acc_penicillin")
    F = facts("acc_penicillin")
    F["ranefdrop_1_kind"] = ["data.frame"]
    assert accessor_diffs(m, read_fixture(FX / "acc_penicillin"), F) == ["ranefdrop_1"]
    m, _ = fits("crossed_slope")
    F = facts("crossed_slope")
    F["ranefdrop_1_kind"] = ["numeric"]
    assert accessor_diffs(m, read_fixture(FX / "crossed_slope"), F) == ["ranefdrop_1"]


def test_dummy_arguments_as_R() -> None:
    from lme4python.modular import _dummy_parse
    assert _dummy_parse("dummy( recipe ,'B')")[0] == 'dummy(recipe, "B")'
    assert _dummy_parse('dummy(recipe, c("C","A"))')[0] == 'dummy(recipe, c("C", "A"))'
    data = load("dummy_one")
    with pytest.raises(ValueError, match="all of the levelsToKeep must be levels of f"):
        lFormula('angle ~ temp + (0 + dummy(recipe, c("B", "Z"))|replicate)', data)


def test_control_dummy_level_order() -> None:
    """dummy(f, c("C", "A")): columns in levelsToKeep order, not level order."""
    assert lformula_mismatches("dummy_two", 'angle ~ temp + (0 + dummy(recipe, c("A", "C"))|replicate)') \
        == ["Zt", "cnms_1", "term_names"]


def test_control_mkPar_setTheta(monkeypatch) -> None:
    """mkLmerDevfun evaluates devfun(mkPar(pp$theta)) first: a setTheta (theta ->
    par) one ulp off changes call 0 of a cs fit."""
    import lme4python.modular as modular
    orig = modular.Covariance.setTheta
    monkeypatch.setattr(modular.Covariance, "setTheta",
                        lambda self, v: self.setPar(orig(self, v).par * (1 + 2.0 ** -52)))
    _, trace = fit("cs_slope")
    assert first_trace_diff(trace, read_fixture(FX / "cs_slope")) == 0


def _fallback_cases() -> dict:
    """random/covariance/fallback.txt (lme4 2.1-0 .rhoFallback): key -> fields."""
    out: dict = {}
    for line in (COV / "fallback.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        k, v = line.split("\t")
        key, field = k.rsplit("_", 1)
        out.setdefault(key, {})[field] = v
    return out


def _fallback_mismatches(rhoFallback=None) -> list:
    """setTheta on R's theta for each fallback case vs R's par (NA = R's NA_real_ bits),
    getTheta(par) vs R's theta, and the warnings, in order."""
    import warnings
    import lme4python.modular as modular
    from lme4python.lmfit import NA_REAL
    num = lambda t: np.array([NA_REAL if x == "NA" else float(x) for x in t.split()])
    bad = []
    for key, f in _fallback_cases().items():
        kind, nc = key.split("_")[0], int(key.split("_")[1][2:])
        c = modular.Covariance(kind, nc, False)
        if bits(c.setPar(num(f["par"])).getTheta()) != bits(num(f["theta"])):
            bad.append((key, "theta"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pb = c.setTheta(num(f["theta"])).par
        if bits(pb) != bits(num(f["parback"])):
            bad.append((key, "parback"))
        if "\\n".join(str(x.message) for x in w) != f.get("warnings", ""):
            bad.append((key, "warnings"))
    return bad


def test_setTheta_fallback_as_R() -> None:
    """lme4 2.1-0: the sigma[2] == 0 fallback uses the closest pair of nonzero rows (ar1:
    signed k-th root, 2.0-6 raised on rho < 0) and gives NA + R's warning when no pair of
    nonzero sds exists (2.0-6: an error). 7 genuine R cases, bitwise."""
    assert len(_fallback_cases()) == 7
    assert _fallback_mismatches() == []


def test_control_setTheta_fallback(monkeypatch) -> None:
    """Controls: rho one ulp off breaks the cases with a rho; and squaring in long double
    (rowSums(L * L) squares in double; a bug the 2.0-6 port had) breaks cs_nc4_1_0_2_0_-0.2."""
    import lme4python.modular as modular
    orig = modular._rhoFallback
    monkeypatch.setattr(modular, "_rhoFallback",
                        lambda L, ar1=False: (lambda d, r: (d, r * (1 + 2.0 ** -52)))(*orig(L, ar1)))
    bad = {k for k, f in _fallback_mismatches() if f == "parback"}
    assert {"ar1_nc4_1_0_1_2_-0.5", "ar1_nc4_1_0_0_2_-0.5", "ar1_nc3_1_0_2_-0.7",
            "cs_nc4_1_0_2_0_-0.2"} <= bad
    src = __import__("inspect").getsource(orig).replace("_LD(x * x)", "_LD(x) * x")
    ns = dict(vars(modular))
    exec(src, ns)
    monkeypatch.setattr(modular, "_rhoFallback", ns["_rhoFallback"])
    assert ("cs_nc4_1_0_2_0_-0.2", "parback") in _fallback_mismatches()
