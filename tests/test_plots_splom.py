"""Track P1: splom(profile(m)) (splom.thpr) vs genuine R (tests/fixtures/plots/splom_*/,
generator tools/gen_fixture_plots.R). Every drawing call R makes when printing the
plot, cell by cell, bitwise; labels, warnings and R's errors byte-equal."""
from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np
import pytest

from test_confint import load_src
from test_plots import fixture, nan_bits
from test_random_terms import load

from lme4python import lmer
from lme4python import plots
from lme4python.profiling import logProf, profile

CASES = {"splom_sleepstudy": ("Reaction ~ Days + (Days | Subject)", lambda: load("acc_intercept")),
         "splom_penicillin": ("diameter ~ 1 + (1 | plate) + (1 | sample)",
                              lambda: load("acc_penicillin")),
         "splom_dyestuff2": ("Yield ~ 1 + (1 | Batch)", lambda: load_src("Dyestuff2"))}
# the R calls of each plot key (tools/gen_fixture_plots.R, SPLOM)
CALLS = {"splom": {}, "splom_conf": {"conf": (0.9, 0.5), "which": "theta_"},
         "splom_one": {"which": "Days"},
         "splom_up": {"which": [".sigma", "(Intercept)", ".sig01"], "draw_lower": False},
         "splom_low": {"which": [".sig02", ".sigma"], "draw_upper": False},
         "splom_log": {}}


@lru_cache(maxsize=None)
def prof(case: str):
    form, data = CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = lmer(form, data())
        R, _ = fixture(case)
        assert nan_bits(list(m.fixef.values())) == nan_bits(R["fixef"])
        assert nan_bits(m.theta) == nan_bits(R["theta"])
        return profile(m)


def r_cells(case: str, k: str) -> dict:
    """R's drawing calls per (i, j) cell (0-based), with the limits seen at each call."""
    R, T = fixture(case)
    cells: dict = {}
    for n, call in enumerate(T[k + "_calls"], start=1):
        if not call:
            continue
        ij, fn = call.split(":")
        i, j = (int(v) - 1 for v in ij.split(","))
        a = {s: R[f"{k}_c{n}_{s}"] for s in ("x", "y", "x0", "y0", "x1", "y1", "h", "v")
             if f"{k}_c{n}_{s}" in R}
        if fn == "grid":
            a = {"h": int(a["h"][0]), "v": int(a["v"][0])}
        elif fn == "segments":
            m = max(len(v) for v in a.values())
            a = {s: np.resize(v, m) for s, v in a.items()}
        cells.setdefault((i, j), []).append((fn, a, R[f"{k}_c{n}_xlim"], R[f"{k}_c{n}_ylim"]))
    return cells


def splom_diffs(d: dict, case: str, k: str) -> list[str]:
    R, T = fixture(case)
    bad = []
    if d["xlab"] != T[k + "_xlab"][0] or d["varnames"] != T[k + "_varnames"]:
        bad.append(f"labels {d['xlab']!r} {d['varnames']}")
    nv = len(d["varnames"])
    for v in range(nv):
        if nan_bits(d["panels"][v * nv + v]["x"]) != nan_bits(R[f"{k}_z{v + 1}"]):
            bad.append(f"z{v + 1}")
    rc = r_cells(case, k)
    for p in d["panels"]:
        ij = (p["i"], p["j"])
        r = rc.pop(ij, [])
        if [c[0] for c in r] != [c[0] for c in p["draw"]]:
            bad.append(f"cell {ij}: {[c[0] for c in p['draw']]} != {[c[0] for c in r]}")
            continue
        for (kind, a), (_, b, xl, yl) in zip(p["draw"], r):
            if kind == "grid":
                bad += [f"cell {ij} grid"] if a != b else []
                continue
            if set(a) != set(b):
                bad.append(f"cell {ij} {kind} keys")
            bad += [f"cell {ij} {kind} {s}" for s in a if nan_bits(a[s]) != nan_bits(b[s])]
            # the limits R draws in: lattice's (upper) or the panel's own viewport (lower)
            if (nan_bits(plots._panel_xrange(p["xlim"])) != nan_bits(xl)
                    or nan_bits(plots._panel_xrange(p["ylim"])) != nan_bits(yl)):
                bad.append(f"cell {ij} limits")
    return bad + [f"R cell {ij} not drawn" for ij in rc]


def run(case: str, k: str):
    pr = prof(case)
    if k == "splom_log":
        pr = logProf(pr)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out = plots.splom_profile_data(pr, **CALLS[k])
        except ValueError as e:
            out = e
    return out, [f"W: {x.message}" for x in w]


KEYS = [(c, k) for c in CASES for k in fixture(c)[1]["plots"]]


@pytest.mark.parametrize("case,k", KEYS)
def test_splom_profile(case, k):
    _, T = fixture(case)
    d, cond = run(case, k)
    assert cond == [c for c in T[k + "_conditions"] if c]
    if k + "_error" in T:
        assert isinstance(d, ValueError) and str(d) == T[k + "_error"][0]
        return
    assert splom_diffs(d, case, k) == []
    kinds = [p["kind"] for p in d["panels"]]
    assert kinds.count("diag") == len(d["varnames"])


def test_splom_controls(monkeypatch):
    """Each mechanism can fail: conf levels, the lower panel's tick length (its viewport),
    the periodic contour spline (nseg), the backward map of the upper panels."""
    case = "splom_penicillin"
    pr = prof(case)
    assert splom_diffs(plots.splom_profile_data(pr, conf=(0.5, 0.8, 0.9, 0.95, 0.98)), case,
                       "splom") != []
    d = plots.splom_profile_data(pr)
    lower = next(p for p in d["panels"] if p["kind"] == "lower")
    lower["ylim"] = lower["ylim"] * 1.0000001
    assert any("limits" in s for s in splom_diffs(d, case, "splom"))
    real = plots._periodic_spline_grid
    monkeypatch.setattr(plots, "_periodic_spline_grid", lambda x, y, n: real(x, y, n - 1))
    assert splom_diffs(plots.splom_profile_data(pr), case, "splom") != []
    monkeypatch.setattr(plots, "_periodic_spline_grid", real)
    monkeypatch.setattr(plots, "_predy", lambda sp, v: np.asarray(v, dtype=np.float64))
    bad = splom_diffs(plots.splom_profile_data(pr), case, "splom")
    assert any(s.startswith("cell (1, 0) lines") for s in bad)        # an upper cell


def test_seq_int():
    """R 4.5.3's seq.int(a, b, length.out = n) = seq.default's a + k * (b - a)/(n - 1)."""
    R, _ = fixture("seq_int")
    out = np.concatenate([plots._seq_len_out(a, b, int(n))
                          for a, b, n in zip(R["from"], R["to"], R["n"])])
    assert out.tobytes() == R["seq"].tobytes()
    # control: a symmetric fill (counting back from b in the second half) differs
    sym = []
    for a, b, n in zip(R["from"], R["to"], R["n"]):
        n = int(n)
        by = (b - a) / (n - 1)
        sym += [a] + [a + i * by if i < n // 2 else b - (n - 1 - i) * by for i in range(1, n - 1)] + [b]
    assert np.array(sym).tobytes() != R["seq"].tobytes()


@lru_cache(maxsize=None)
def ranef3():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = lmer("Reaction ~ Days + (Days + I(Days^2) | Subject)", load("acc_intercept"))
    R, _ = fixture("splom_ranef3")
    assert nan_bits(list(m.fixef.values())) == nan_bits(R["fixef"])
    assert nan_bits(m.theta) == nan_bits(R["theta"])
    return m


def test_plot_ranef_splom():
    """plot(ranef(m)) and plot(coef(m)) with 3 varying terms: lattice's splom(~ x)."""
    from lme4python import coef, ranef
    m = ranef3()
    assert splom_diffs(plots.plot_ranef_data(ranef(m))["Subject"], "splom_ranef3", "plotre") == []
    assert splom_diffs(plots.plot_coef_data(coef(m))["Subject"], "splom_ranef3", "plotcoef") == []
    # control: another term order (R's column order decides the cells)
    re = ranef(m)
    f = re["Subject"]
    f.columns = dict(reversed(list(f.columns.items())))
    assert splom_diffs(plots.plot_ranef_data(re)["Subject"], "splom_ranef3", "plotre") != []
