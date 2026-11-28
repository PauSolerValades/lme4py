"""Track V (E5): a CHOLMOD *error* inside the devfun is R's error, from a genuine
out-of-memory, in R and here. Fixture: tests/fixtures/cholmod_handler/oom/facts.txt
(tools/gen_fixture_cholmod_oom.R: R's devfun under an address-space limit just above
R's size, so CHOLMOD's own allocation fails; R: Rf_error from Matrix's handler).
Here the same model, the same limits (RLIMIT_AS), the same scan: Python must raise
RuntimeError with R's text, never crash, and the devfun must work again afterwards
(R's did: recovered TRUE). Warnings: tests/test_leftovers.py::test_cholmod_warnings_as_R;
C level: tests/c/test_cholmod_handler.cpp (zig build test-cholmod-handler).

Slow (~30 s, ~2 GB): runs only when selected: pytest -m slow tests/test_cholmod_handler.py
"""
from __future__ import annotations

import resource
import sys
from pathlib import Path

import numpy as np
import pytest

from lme4python import lFormula, lmerControl, mkLmerDevfun

F = dict(line.split("\t", 1) for line in
         (Path(__file__).parent / "fixtures" / "cholmod_handler" / "oom" / "facts.txt")
         .read_text().splitlines())
PRE = "CHOLMOD error 'out of memory' at file '"
pytestmark = pytest.mark.slow


def vm() -> int:
    """VmSize in bytes (R's generator reads the same /proc line)."""
    for line in open("/proc/self/status"):
        if line.startswith("VmSize:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("no VmSize")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc and RLIMIT_AS")
def test_cholmod_oom_error_as_R(request) -> None:
    if "slow" not in (request.config.getoption("markexpr") or ""):
        pytest.skip("slow: run with -m slow")
    n, ngr = int(F["n"]), int(F["groups"])
    i = np.arange(1, n + 1)
    d = {"g": np.array([f"{v:03d}" for v in i % ngr]), "y": np.cos(i)}   # R's recipe
    for k in range(1, 10):
        d[f"x{k}"] = np.sin(i * k)
    devfun = mkLmerDevfun(lFormula(F["formula"], d,
                                   control=lmerControl(check_nobs_vs_nRE="ignore")))
    pp = devfun.rho.pp
    assert pp.LamtUt.x.size == int(F["nnz_LamtUt"])
    th = pp.theta.copy()
    before = devfun(th)
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    seen, last = [], None
    for fac in np.arange(60, -1, -1) * 0.05:          # R: seq(3, 0, by = -0.05)
        resource.setrlimit(resource.RLIMIT_AS, (int(vm() + fac * pp.LamtUt.x.size * 12), hard))
        try:
            devfun(th)
            last = None
        except (RuntimeError, MemoryError) as e:
            last = str(e)
        finally:
            resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
        if last is None:
            continue
        if not last.startswith("CHOLMOD error"):
            break                                       # Eigen's std::bad_alloc: R stops too
        seen.append(last)
    assert last is not None and not last.startswith("CHOLMOD"), "scan never reached bad_alloc"
    assert all(s.startswith(PRE) for s in seen), set(seen)
    assert F["error"] in seen, (F["error"], set(seen))  # byte-equal to R's
    assert F["recovered"] == "TRUE" and devfun(th) == before
