"""Track O (WP-CI): confint vs genuine R (tests/fixtures/confint/<case>/,
generator tools/gen_fixture_confint.R). Every value bitwise (0 ulps)."""
from __future__ import annotations

import csv
import logging
import math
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
    if src == "sleepstudy_cor1":                  # Track M1 (written by the generator)
        with open(FX / "sleepstudy_cor1.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        return {"y": np.array([float(r["y"]) for r in rows]),
                "Days": np.array([float(r["Days"]) for r in rows]),
                "Subject": np.array([r["Subject"] for r in rows])}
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



# ---- profile (item 2) -------------------------------------------------------------

@lru_cache(maxsize=None)
def prof(name: str):
    from lme4python.profiling import profile
    m, R, T = fit(name)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pr = profile(m)
    return pr, [str(x.message) for x in w]


@pytest.mark.parametrize("name", CASES)
def test_profile_table(name):
    m, R, T = fit(name)
    pr, conds = prof(name)
    assert ["W: " + c for c in conds] == [c for c in T["profile_conditions"] if c]
    assert list(pr.columns) == T["prof_colnames"]
    assert pr.par == T["prof_par"]
    M = np.column_stack(list(pr.columns.values()))
    assert M.shape == R["prof"].shape
    assert nan_bits(M.ravel(order="F")) == nan_bits(R["prof"].ravel(order="F"))
    assert nan_bits(pr.lower) == nan_bits([float(v) for v in T["prof_lower"]])
    assert nan_bits(pr.upper) == nan_bits([float(v) for v in T["prof_upper"]])


@pytest.mark.parametrize("name", CASES)
def test_profile_splines(name):
    m, R, T = fit(name)
    pr, _ = prof(name)
    assert list(pr.forward) == T["spline_names"] == list(pr.backward)
    for i, nm in enumerate(T["spline_names"], 1):
        f, b = pr.forward[nm], pr.backward[nm]
        assert nan_bits(f.knots) == nan_bits(R[f"fk{i}"])
        assert nan_bits(f.coefficients.ravel(order="F")) == nan_bits(R[f"fc{i}"].ravel(order="F"))
        assert f"bw_error{i}" not in T            # no failed backSpline in these cases
        assert nan_bits(b.knots) == nan_bits(R[f"bk{i}"])
        assert nan_bits(b.coefficients.ravel(order="F")) == nan_bits(R[f"bc{i}"].ravel(order="F"))


@pytest.mark.parametrize("name", CASES)
def test_confint_profile(name):
    from lme4python.confint import confint_profile
    m, R, T = fit(name)
    pr, _ = prof(name)
    check_ci(confint_profile(pr), R, T, "ci_prof")
    check_ci(confint_profile(pr, level=0.9), R, T, "ci_prof90")


@pytest.mark.parametrize("name", ["dyestuff", "dyestuff2"])
def test_confint_method_profile(name):
    """confint(m) (R's default method) profiles again and gives R's table."""
    m, R, T = fit(name)
    check_ci(confint(m, quiet=True), R, T, "ci_prof_m")


@pytest.mark.parametrize("name", CASES)
def test_confint_profile_parm(name):
    """confint(m, parm = c(".sigma", "(Intercept)"), level = 0.9): profile(which=)."""
    m, R, T = fit(name)
    check_ci(confint(m, parm=[".sigma", "(Intercept)"], level=0.9, quiet=True), R, T, "ci_prof_parm")


def test_profile_control(monkeypatch):
    """Control: one ulp off profile()'s step size (delta) moves the table's bits."""
    from lme4python.profiling import profile
    import lme4python.profiling as P
    m, R, T = fit("dyestuff")
    delta = math.sqrt(P.qchisq(0.99, 3)) / 8
    pr = profile(m, delta=np.nextafter(delta, 1))
    M = np.column_stack(list(pr.columns.values()))
    assert M.shape != R["prof"].shape or nan_bits(M.ravel(order="F")) != nan_bits(R["prof"].ravel(order="F"))
    assert nan_bits(np.column_stack(list(profile(m, delta=delta).columns.values())).ravel(order="F")) \
        == nan_bits(R["prof"].ravel(order="F"))


def _semichol_mismatches(fn) -> int:
    R = read_fixture(FX / "semichol")
    return sum(np.ravel(fn(R[f"S{k}"]), order="F").view("<i8").tolist()
               != R[f"R{k}"].ravel(order="F").view("<i8").tolist() for k in range(1, 17))


def test_semichol():
    """semichol (us setVC): chol for PD, eigen + LINPACK QR for singular (2x2 |r| = 1,
    3x3 of rank 1 and 2), incl. R's signed zeros."""
    from lme4python.profiling import semichol
    assert _semichol_mismatches(semichol) == 0


def test_semichol_control():
    """Control: numpy's QR (Householder, LAPACK) for the singular branch differs."""
    from lme4python.profiling import semichol
    from lme4python.rlapack import eigen_sym

    def alt(S):
        try:
            return semichol(S) if np.all(np.linalg.eigvalsh(S + np.triu(S, 1).T) > 1e-12) else None
        except Exception:
            return None
    def numpy_semichol(S):
        r = alt(S)
        if r is not None:
            return r
        v, V = eigen_sym(S.T)
        return np.linalg.qr(np.sqrt(np.maximum(v, 0))[:, None] * V.T, mode="r")
    assert _semichol_mismatches(numpy_semichol) > 0


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("tr", ["var", "log"])
def test_variance_log_prof(name, tr):
    """varianceProf / logProf: table, splines, confint (or R's error)."""
    from lme4python.confint import confint_profile
    from lme4python.profiling import logProf, varianceProf
    m, R, T = fit(name)
    pr, _ = prof(name)
    f = varianceProf if tr == "var" else logProf
    if f"{tr}_error" in T:
        with pytest.raises(ValueError, match=T[f"{tr}_error"][0]):
            f(pr)
        return
    q = f(pr)
    assert list(q.columns) == T[f"{tr}_colnames"] and q.par == T[f"{tr}_par"]
    M = np.column_stack(list(q.columns.values()))
    assert nan_bits(M.ravel(order="F")) == nan_bits(R[f"{tr}_prof"].ravel(order="F"))
    assert list(q.forward) == T[f"{tr}_spline_names"]
    for i, nm in enumerate(T[f"{tr}_spline_names"], 1):
        assert nan_bits(q.forward[nm].coefficients.ravel(order="F")) == nan_bits(R[f"{tr}_fc{i}"].ravel(order="F"))
        if f"{tr}_bw_error{i}" in T:              # lme4 2.1-0: profSplines keeps R's error
            assert isinstance(q.backward[nm], Exception)
            assert str(q.backward[nm]) == T[f"{tr}_bw_error{i}"][0]
            continue
        assert nan_bits(q.backward[nm].knots) == nan_bits(R[f"{tr}_bk{i}"])
        assert nan_bits(q.backward[nm].coefficients.ravel(order="F")) == nan_bits(R[f"{tr}_bc{i}"].ravel(order="F"))
    check_ci(confint_profile(q), R, T, f"{tr}_ci")


# ---- bootMer / confint(method = "boot") (item 3) ------------------------------------

def _fun0(x):
    return {**x.fixef, "sigma": x.sigma}            # R: c(fixef(x), sigma = sigma(x))


@lru_cache(maxsize=None)
def boot(name: str):
    from lme4python.bootmer import bootMer
    m, R, T = fit(name)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        bb = bootMer(m, _fun0, nsim=int(T["boot_nsim"][0]), seed=101)
    return bb, ["W: " + str(x.message) for x in w]


@pytest.mark.parametrize("name", CASES)
def test_bootmer(name):
    m, R, T = fit(name)
    bb, conds = boot(name)
    assert conds == [c for c in T["boot_conditions"] if c]
    assert bb.names == T["boot_names"]
    assert nan_bits(bb.t0) == nan_bits(R["boot_t0"])
    assert nan_bits(bb.t.ravel(order="F")) == nan_bits(R["boot_t"].ravel(order="F"))
    assert np.array_equal(bb.seed, R["boot_seed"])
    for ty in ("message", "warning", "error"):
        tab = bb.boot_all_msgs[ty]
        assert list(tab) == [s for s in T[f"boot_msgs_{ty}"] if s]
        assert [str(v) for v in tab.values()] == [s for s in T[f"boot_counts_{ty}"] if s]


@pytest.mark.parametrize("name", CASES)
def test_confint_bootmer(name):
    from lme4python.bootmer import confint_bootMer
    m, R, T = fit(name)
    bb, _ = boot(name)
    for ty in ("perc", "norm", "basic"):
        for lv in (95, 90):
            nm = f"bootci_{ty}_{lv}"
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                ci = confint_bootMer(bb, type=ty, level=lv / 100)
            assert [str(x.message) for x in w] == [s for s in T[nm + "_warnings"] if s]
            check_ci(ci, R, T, nm)


class _Msgs(logging.Handler):
    def __init__(self):
        super().__init__()
        self.out = []

    def emit(self, record):
        self.out.append("M: " + record.getMessage() + "\n")


@pytest.mark.parametrize("name", CASES)
def test_confint_method_boot(name):
    """confint(m, method = "boot", nsim, seed): R's default bootFun (sd/cor scale,
    sigma, fixef), conditions incl. print.bootWarnings' message."""
    m, R, T = fit(name)
    lg = logging.getLogger("lme4python")
    h = _Msgs()
    old = lg.handlers[:]
    lg.handlers = [h]
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ci = confint(m, method="boot", nsim=int(T["boot_nsim"][0]), seed=202)
    finally:
        lg.handlers = old
    got = [s.replace("\n", "\\n") for s in h.out] + ["W: " + str(x.message) for x in w]
    assert got == [c for c in T["ci_boot_conditions"] if c]
    check_ci(ci, R, T, "ci_boot")


def test_bootmer_control():
    """Control: another seed gives other replicates (the RNG path is what matches)."""
    from lme4python.bootmer import bootMer
    m, R, T = fit("dyestuff")
    bb = bootMer(m, _fun0, nsim=int(T["boot_nsim"][0]), seed=102)
    assert nan_bits(bb.t.ravel(order="F")) != nan_bits(R["boot_t"].ravel(order="F"))


def test_varianceprof_control(monkeypatch):
    """Control: keeping the sd-scale splines (not refitting them on the variance
    scale) gives other intervals than R's varianceProf."""
    import lme4python.profiling as P
    from lme4python.confint import confint_profile
    m, R, T = fit("dyestuff")
    pr, _ = prof("dyestuff")
    monkeypatch.setattr(P, "_refit_splines", lambda x, nm, rows: None)
    q = P.varianceProf(pr)
    q.forward = {k.replace("sig01", "sigsq01").replace(".sigma", ".sigmasq"): v for k, v in pr.forward.items()}
    q.backward = {k.replace("sig01", "sigsq01").replace(".sigma", ".sigmasq"): v for k, v in pr.backward.items()}
    ci = confint_profile(q)
    assert nan_bits(ci.values.ravel(order="F")) != nan_bits(R["var_ci"].ravel(order="F"))


def test_norm_inter_control():
    """Control: numpy's percentile (linear interpolation) for boot's normal-scale
    order-statistic interpolation gives other percentile limits."""
    m, R, T = fit("penicillin")
    bb, _ = boot("penicillin")
    alt = np.array([np.percentile(bb.t[:, i], [2.5, 97.5]) for i in range(bb.t.shape[1])])
    assert nan_bits(alt.ravel(order="F")) != nan_bits(R["bootci_perc_95"].ravel(order="F"))


def test_control_profile_shiftpar_on_bound(monkeypatch):
    """Control (Track M1): without lme4 2.1-0's shiftpar rule (pw*1.01 past the bound of
    a correlation estimated at 1), cor1_ml's profile differs (R 2.0-6 stopped there, ours continues)."""
    import inspect
    from lme4python import profiling
    m, R, T = fit("cor1_ml")
    src = inspect.getsource(profiling.profile)
    assert "if shiftpar >= upcut:" in src
    old = src.replace("if shiftpar >= upcut:", "if False:", 1)
    ns = dict(vars(profiling))
    exec(old, ns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = ns["profile"](m)
    M = np.column_stack(list(pr.columns.values()))
    assert nan_bits(M.ravel(order="F")) != nan_bits(R["prof"].ravel(order="F"))
