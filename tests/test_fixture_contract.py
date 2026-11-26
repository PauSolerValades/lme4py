"""Grade a Python lmer implementation against the R-generated fixture.

There is no Python implementation yet — this is the objective contract the
implementation must satisfy. It parses the fixture and exposes the tolerance
checks so a future `lme4python.lmer(...)` result can be graded.

Run with the R oracle to (re)print the reference values:
    tools/gen_fixture_lmer_sleepstudy.sh
"""
from __future__ import annotations

import math
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "lmer_sleepstudy_ml.yaml"

# The tolerance contract (AGENTS.md). Single source: do not duplicate in fixtures.
TOL = {"fixef": 1e-4, "theta": 1e-4, "sigma": 1e-4, "logLik": 1e-4}  # logLik absolute, rest relative


def load_fixture(path: Path = FIXTURE) -> dict:
    # Minimal parser: the fixture is a small, known file shape. If it grows,
    # switch to PyYAML rather than extending this by hand.
    data: dict = {"quantities": {"fixef": {}, "theta": []}}
    section = None
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line:
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0 and line.endswith(":"):
            section = line[:-1]
            continue
        if indent == 0 and ":" in line:
            key, val = line.split(":", 1)
            data[key.strip()] = val.strip()
            continue
        if section == "quantities":
            if line.strip() == "fixef:":
                data["quantities"]["_f"] = True
                continue
            if data["quantities"].get("_f") and ":" in line and indent >= 4:
                k, v = line.split(":", 1)
                data["quantities"]["fixef"][k.strip().strip('"')] = float(v)
                continue
            if line.strip() == "theta:":
                data["quantities"]["_f"] = False
                continue
            if line.strip().startswith("- "):
                data["quantities"]["theta"].append(float(line.strip()[2:]))
                continue
            if ":" in line and indent >= 2:
                k, v = line.split(":", 1)
                k, v = k.strip(), v.strip()
                if k in ("sigma", "logLik"):
                    data["quantities"][k] = float(v)
    return data


def rel_close(got: float, want: float, tol: float) -> bool:
    return math.isclose(got, want, rel_tol=tol, abs_tol=0.0)


def abs_close(got: float, want: float, tol: float) -> bool:
    return math.isclose(got, want, rel_tol=0.0, abs_tol=tol)


def check_fixef(got: dict, fixture: dict, tol: float = TOL["fixef"]) -> list[str]:
    fails = []
    want = fixture["quantities"]["fixef"]
    for name, w in want.items():
        if name not in got:
            fails.append(f"fixef missing {name!r}")
        elif not rel_close(float(got[name]), w, tol):
            fails.append(f"fixef[{name}]: got {got[name]!r} want {w!r} (rel {tol})")
    return fails


def check_vector(got, want, label: str, tol: float = TOL["theta"]) -> list[str]:
    fails = []
    if len(got) != len(want):
        return [f"{label}: length {len(got)} != {len(want)}"]
    for i, (g, w) in enumerate(zip(got, want)):
        if not rel_close(float(g), w, tol):
            fails.append(f"{label}[{i}]: got {g!r} want {w!r} (rel {tol})")
    return fails


def check_all(result: dict, fixture: dict | None = None) -> list[str]:
    """Return a list of failure strings; empty means within tolerance."""
    fixture = fixture or load_fixture()
    q = fixture["quantities"]
    fails = []
    fails += check_fixef(result["fixef"], fixture)
    fails += check_vector(result["theta"], q["theta"], "theta")
    if not rel_close(float(result["sigma"]), q["sigma"], TOL["sigma"]):
        fails.append(f"sigma: got {result['sigma']!r} want {q['sigma']!r}")
    if not abs_close(float(result["logLik"]), q["logLik"], TOL["logLik"]):
        fails.append(f"logLik: got {result['logLik']!r} want {q['logLik']!r}")
    return fails


def test_fixture_self_check() -> None:
    """The fixture parser must read the known values back exactly."""
    fx = load_fixture()
    assert rel_close(fx["quantities"]["fixef"]["Days"], 10.467285959595767, 0.0)
    assert rel_close(fx["quantities"]["sigma"], 25.591907036486965, 0.0)
    assert abs_close(fx["quantities"]["logLik"], -875.96967224449543, 0.0)
    assert len(fx["quantities"]["theta"]) == 3
    # A copy of the fixture values must pass the checker.
    echo = {
        "fixef": dict(fx["quantities"]["fixef"]),
        "theta": list(fx["quantities"]["theta"]),
        "sigma": fx["quantities"]["sigma"],
        "logLik": fx["quantities"]["logLik"],
    }
    assert check_all(echo, fx) == []


def test_checker_rejects_wrong_values() -> None:
    fx = load_fixture()
    bad = {
        "fixef": {"(Intercept)": 251.0, "Days": 10.4672859595958},
        "theta": list(fx["quantities"]["theta"]),
        "sigma": fx["quantities"]["sigma"],
        "logLik": fx["quantities"]["logLik"],
    }
    assert any("Intercept" in f for f in check_all(bad, fx))


if __name__ == "__main__":
    fx = load_fixture()
    print("fixture loaded OK:", fx["quantities"])