"""Track T: combination matrix, post-fit functions x fit options, vs genuine R
(tests/fixtures/matrix/<config>/, tools/gen_fixture_matrix.R). A cell passes if every
value is bitwise equal to R's and every text byte-exact (minus R's ``Data:`` /
``Control:`` lines, DESIGN H6), or, where R stops, if we raise R's message; and the
warnings and messages R signalled are ours, in order.
Profile cells are ``slow`` (~5 s each) and skipped unless selected:
``pytest -m slow tests/test_matrix.py``.
Needs ``zig build``."""
from __future__ import annotations

import csv
import logging
import math
import re
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
import lme4python as L

HERE = Path(__file__).parent
FX = HERE / "fixtures" / "matrix"
CFGS = sorted(p.name for p in FX.iterdir() if (p / "facts.txt").exists())

# R's lmer() arguments as written in the generator -> our keyword arguments
ARGS = {"weights": {"w": {"weights": "w"}},
        "offset": {"off": {"offset": "off"}},
        "subset": {v: {"subset": v} for v in ("obs > 15", "junk > 0")},
        "na.action": {"na.exclude": {"na_action": "na.exclude"}},
        "control": {f'lmerControl(optimizer = "{o}")': {"control": L.lmerControl(optimizer=o)}
                    for o in ("bobyqa", "Nelder_Mead", "nlminbwrap")}}


@lru_cache(maxsize=None)
def facts(cfg: str) -> dict[str, list[str]]:
    out = {}
    for line in (FX / cfg / "facts.txt").read_text().splitlines():
        k, _, v = line.partition("\t")
        out[k] = [s.replace("\\n", "\n").replace("\\t", "\t") for s in v.split("\t")] if v else []
    return out


@lru_cache(maxsize=None)
def R(cfg: str) -> dict:
    return read_fixture(FX / cfg)


def load(cfg: str) -> dict[str, np.ndarray]:
    """The CSV typed as R read it (colClasses; R's NA -> nan / None)."""
    F = facts(cfg)
    with open(HERE / "data" / F["data"][0], newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for k, (t,) in ((k, v) for k, v in F.items() if k.startswith("col_class_")):
        c = k[len("col_class_"):]
        vals = [r[c] for r in rows]
        if t == "numeric":
            out[c] = np.array([np.nan if v == "NA" else float(v) for v in vals])
        elif t == "integer":
            out[c] = np.array(vals, dtype=np.int64)
        else:
            out[c] = np.array([None if v == "NA" else v for v in vals], dtype=object)
    return out


@lru_cache(maxsize=None)
def fit(cfg: str):
    F = facts(cfg)
    kw = {}
    for k, (v,) in ((k, v) for k, v in F.items() if k.startswith("arg_")):
        kw.update(ARGS[k[4:]][v])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return L.lmer(F["formula"][0], load(cfg), REML=F["REML"] == ["TRUE"], **kw)


# ---- comparison helpers ------------------------------------------------------------------

def bits(v) -> bytes:
    a = np.asarray(v, dtype="<f8")
    return np.where(np.isnan(a), np.nan, a).tobytes()      # R's NA payload: NaN (pitfall 66)


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype="<f8"), np.asarray(b, dtype="<f8")
    if a.ndim == 0:
        a = a.reshape(1)
    return a.shape == b.shape and bits(a) == bits(b)


class Diff(list):
    def chk(self, what: str, ok: bool) -> None:
        if not ok:
            self.append(what)


def r_text(cfg: str, name: str, drop: tuple[str, ...]) -> str:
    """R's printed text minus the lines DESIGN H6 leaves out (each must be there once)."""
    lines = (FX / cfg / f"{name}.txt").read_text().splitlines(True)
    for p in drop:
        assert sum(l.startswith(p) for l in lines) <= 1, p
    return "".join(l for l in lines if not l.startswith(drop))


def chk_fit(d: Diff, cfg: str, prefix: str, f) -> None:
    Rv, F = R(cfg), facts(cfg)
    d.chk(f"{prefix} fixef names", list(f.fixef) == F[f"{prefix}_fixef_names"])
    d.chk(f"{prefix} fixef", same(list(f.fixef.values()), Rv[f"{prefix}_fixef"]))
    d.chk(f"{prefix} theta", same(f.theta, Rv[f"{prefix}_theta"]))
    d.chk(f"{prefix} sigma", same(f.sigma, Rv[f"{prefix}_sigma"]))
    d.chk(f"{prefix} logLik", same(float(L.logLik(f)), Rv[f"{prefix}_logLik"]))
    d.chk(f"{prefix} REML", [str(L.isREML(f)).upper()] == F[f"{prefix}_REML"])


def chk_mat(d: Diff, cfg: str, name: str, values, rownames, colnames) -> None:
    F = facts(cfg)
    d.chk(f"{name} values", same(values, R(cfg)[name]))
    if rownames is not None:
        d.chk(f"{name} rownames", list(rownames) == F[f"{name}_rownames"])
    d.chk(f"{name} colnames", list(colnames) == F[f"{name}_colnames"])


def chk_ci(d: Diff, cfg: str, name: str, ci) -> None:
    chk_mat(d, cfg, name, ci.values, ci.rownames, ci.colnames)


def newdata(cfg: str) -> dict:
    return {k: v[20:30] for k, v in load(cfg).items()}         # R: dat[21:30, ]


# ---- cells: run ours, return the differences from R ---------------------------------------

def c_summary(cfg, m, d):
    d.chk("text", L.print_summary(L.summary(m))
          == r_text(cfg, "summary", ("   Data: ", "Control: ")))


def c_print(cfg, m, d):
    d.chk("text", L.print_merMod(m) == r_text(cfg, "print", ("   Data: ", "Control: ")))


def c_vcov(cfg, m, d):
    chk_mat(d, cfg, "vcov", L.vcov(m), list(m.fixef), list(m.fixef))


def c_wald(cfg, m, d):
    chk_ci(d, cfg, "wald", L.confint(m, method="Wald"))


def c_profile(cfg, m, d):
    chk_ci(d, cfg, "profile", L.confint(m))


def c_boot(cfg, m, d):
    chk_ci(d, cfg, "boot", L.confint(m, method="boot", nsim=20, seed=101))


def c_update(cfg, m, d):
    chk_fit(d, cfg, "update", L.update(m, facts(cfg)["red"][0]))


def c_anova(cfg, m, d):
    a = L.anova(L.update(m, facts(cfg)["red"][0]), m, model_names=["m0", "m"])
    F, Rv = facts(cfg), R(cfg)
    d.chk("colnames", list(a.columns) == F["anova_colnames"])
    d.chk("rownames", a.row_names == F["anova_rownames"])
    for k, v in a.columns.items():
        d.chk(f"column {k}", same(v, Rv["anova_" + re.sub("[^A-Za-z0-9]", "_", k)]))
    d.chk("text", L.print_anova(a) == r_text(cfg, "anova", ("Data: ",)))


def c_refitML(cfg, m, d):
    f = L.refitML(m)
    chk_fit(d, cfg, "refitML", f)
    d.chk("deviance", same(f.deviance, R(cfg)["refitML_deviance"]))


def c_refit(cfg, m, d):
    chk_fit(d, cfg, "refit", L.refit(m, L.simulate(m, seed=1)))


def c_refit_vec(cfg, m, d):
    """lme4 2.1-0: refit(m, simulate(m, seed = 1)[[1]]), a vector without na.action."""
    from lme4python.prediction import sim_list
    chk_fit(d, cfg, "refit_vec", L.refit(m, sim_list(L.simulate(m, seed=1))[0][1]))


def c_predict(cfg, m, d):
    d.chk("values", same(L.predict(m), R(cfg)["predict"]))


def c_predict_nd(cfg, m, d):
    d.chk("values", same(L.predict(m, newdata=newdata(cfg)), R(cfg)["predict_nd"]))


def c_predict_nd_fixed(cfg, m, d):
    d.chk("values", same(L.predict(m, newdata=newdata(cfg), re_form=math.nan),
                         R(cfg)["predict_nd_fixed"]))


def c_simulate(cfg, m, d):
    s = L.simulate(m, nsim=2, seed=42)
    chk_mat(d, cfg, "simulate", np.column_stack(list(s.columns.values())), s.row_names,
            list(s.columns))


def c_ranef(cfg, m, d):
    re_ = L.ranef(m, condVar=True)
    d.chk("names", list(re_) == facts(cfg)["ranef_names"])
    for i, f in enumerate(re_.values(), 1):
        chk_mat(d, cfg, f"ranef{i}", np.column_stack(list(f.columns.values())), f.row_names,
                list(f.columns))
        d.chk(f"ranef{i} postVar", same(f.postVar, R(cfg)[f"ranef{i}_postVar"]))


def c_influence(cfg, m, d):
    F = facts(cfg)
    inf = L.influence(m, groups=F["grp"][0])
    chk_mat(d, cfg, "influence_fixed_sub", inf.fixed_effects_sub, None, list(inf.fixed_effects))
    chk_mat(d, cfg, "influence_vc_sub", inf.var_cov_comps_sub, None, list(inf.var_cov_comps))
    d.chk("rownames", [str(v) for v in inf.deleted] == F["influence_fixed_sub_rownames"])
    d.chk("function_evals", same(inf.function_evals, R(cfg)["influence_function_evals"]))


@lru_cache(maxsize=None)
def _allfit(cfg):
    return L.allFit(fit(cfg), verbose=False)


def c_allFit(cfg, m, d):
    af, F = _allfit(cfg), facts(cfg)
    d.chk("names", list(af.fits) == F["allFit_names"])
    for i, f in enumerate(af.fits.values(), 1):
        if isinstance(f, Exception):
            d.chk(f"fit {i} error", [str(f)] == F.get(f"allFit{i}_error"))
        else:
            chk_fit(d, cfg, f"allFit{i}", f)


def c_allFit_summary(cfg, m, d):
    s, F = L.summary_allFit(_allfit(cfg)), facts(cfg)
    d.chk("which_OK", [str(v).upper() for v in s.which_OK.values()] == F["allFit_which_OK"])
    d.chk("llik", same(list(s.llik.values()), R(cfg)["allFit_llik"]))
    chk_mat(d, cfg, "allFit_fixef", s.fixef, s.fit_names, s.fixef_names)
    chk_mat(d, cfg, "allFit_theta", s.theta, s.fit_names, s.theta_names)


def c_allFit_print(cfg, m, d):
    d.chk("text", L.print_allFit(_allfit(cfg)) == r_text(cfg, "allFit_print", ("data: ",)))


CELLS = {k[2:]: v for k, v in globals().items() if k.startswith("c_")}
SLOW = {"profile"}


def _cells():
    out = []
    for cfg in CFGS:
        for k in facts(cfg):
            if k.startswith("status_"):
                cell = k[len("status_"):]
                marks = [pytest.mark.slow] if cell in SLOW else []
                out.append(pytest.param(cfg, cell, id=f"{cfg}-{cell}", marks=marks))
    return out


class _Conds(logging.Handler):
    """R's conditions in signalling order: our logger messages (R message(), C4) and
    warnings, as the generator records them ("message: ..." / "warning: ...")."""
    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []

    def emit(self, r) -> None:
        self.out.append("message: " + r.getMessage())


def run_cell(cfg: str, cell: str):
    """None if the cell matches R (values, text or error, and the warnings and messages
    R signalled, in order), else a description of the difference."""
    F = facts(cfg)
    m = fit(cfg)
    d = Diff()
    chk_fit(d, cfg, "fit", m)
    if d:
        return f"fit differs: {d}"
    lg, h = logging.getLogger("lme4python"), _Conds()
    old = lg.handlers[:]
    lg.handlers = [h]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = lambda msg, *a, **k: h.out.append(f"warning: {msg}")
            err = None
            try:
                CELLS[cell](cfg, m, d)
            except Exception as e:                       # noqa: BLE001  R's stop() -> any error
                err = e
    finally:
        lg.handlers = old
    if F[f"status_{cell}"] == ["error"]:
        want = F[f"error_{cell}"][0]
        if err is None:
            return f"no error; R: {want!r}"
        if str(err) != want:
            return f"error {str(err)!r} != R's {want!r}"
    elif err is not None:
        raise err
    d.chk(f"conditions {h.out} != R's {F[f'cond_{cell}']}", h.out == F[f"cond_{cell}"])
    return f"differs: {d}" if d else None


@pytest.mark.parametrize("cfg,cell", _cells())
def test_cell(cfg, cell, request) -> None:
    # slow cells (~70 s together) run only when selected: pytest -m slow tests/test_matrix.py
    if cell in SLOW and "slow" not in (request.config.getoption("markexpr") or ""):
        pytest.skip("slow cell: run with -m slow")
    assert run_cell(cfg, cell) is None


# ---- controls: the harness sees a one-ulp change of R's values, a changed byte of R's
# text and a changed R error message --------------------------------------------------------

@pytest.mark.parametrize("cfg,cell,key", [("ss_w_reml", "refitML", "refitML_theta"),
                                          ("ss_naexcl_reml", "simulate", "simulate"),
                                          ("ss_reml", "vcov", "vcov")])
def test_control_one_ulp(cfg, cell, key, monkeypatch) -> None:
    assert run_cell(cfg, cell) is None
    bad = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in R(cfg).items()}
    a = bad[key].reshape(-1, order="F")
    a[1] = np.nextafter(a[1], np.inf)
    bad[key] = a.reshape(bad[key].shape, order="F")
    monkeypatch.setattr(__import__(__name__), "R", lambda c: bad)
    assert run_cell(cfg, cell) is not None


def test_control_text_and_error(monkeypatch) -> None:
    real_text, real_facts = r_text, facts
    monkeypatch.setattr(__import__(__name__), "r_text",
                        lambda c, n, d: real_text(c, n, d).replace("Subset: ", "Subset:  "))
    assert run_cell("ss_sub_ml", "anova") is not None          # R: "Subset: obs > 15"
    monkeypatch.setattr(__import__(__name__), "r_text", real_text)
    F = dict(real_facts("ss_naexcl_reml"))
    F["error_refit"] = ["replacement has 180 rows, data has 165"]
    monkeypatch.setattr(__import__(__name__), "facts", lambda c: F)
    assert run_cell("ss_naexcl_reml", "refit") is not None
    # conditions: one warning fewer than R signalled
    F = dict(real_facts("ss_reml"))
    assert F["cond_boot"][-1] == "warning: extreme order statistics used as endpoints"
    F["cond_boot"] = F["cond_boot"][:-1]
    monkeypatch.setattr(__import__(__name__), "facts", lambda c: F)
    assert "conditions" in run_cell("ss_reml", "boot")


def test_control_refit_vec_2_0_6(monkeypatch) -> None:
    """Control (Track M1): 2.0-6 dropped the na.action rows from every newresp without
    the attribute, so refit(m, simulate(m)[[1]]) failed on an na.omit fit."""
    import numpy as np
    from lme4python import compare

    def rows_2_0_6(m, newresp, na_attr, nrows):
        if m.na_action is not None and na_attr is None:
            newresp = np.delete(newresp, [i for i in m.na_action.omit - 1
                                          if i < newresp.shape[0]], axis=0)
        if newresp.shape[0] != nrows:
            raise ValueError(f"replacement has {newresp.shape[0]} rows, data has {nrows}")
        return newresp
    assert run_cell("ss_naomit_ml", "refit_vec") is None
    monkeypatch.setattr(compare, "refit_newresp_rows", rows_2_0_6)
    with pytest.raises(ValueError, match="^replacement has 152 rows, data has 166$"):
        run_cell("ss_naomit_ml", "refit_vec")     # R 2.1-0 refits (status ok)
