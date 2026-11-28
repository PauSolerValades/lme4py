"""Packaging checks (Track X). Run against an installed wheel/sdist with
LME4PYTHON_TEST_INSTALLED=1 (and a pytest config without ``pythonpath = .``, or
the repository's lme4python is imported instead; docs/tracks/TRACK_X_NOTES.md).
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import lme4python
from lme4python import _capi, lmer
from test_fixture_contract import FIXTURE, load_fixture
from test_glue_sleepstudy import load_sleepstudy

INSTALLED = os.environ.get("LME4PYTHON_TEST_INSTALLED") == "1"
PKG = Path(lme4python.__file__).resolve().parent


def mapped_libs() -> list[str]:
    """Shared objects loaded in this process (paths, as the loader resolved them)."""
    paths = {line.split()[-1] for line in open("/proc/self/maps") if ".so" in line}
    return sorted(p for p in paths if p.startswith("/"))


def test_imported_copy_and_loaded_libraries() -> None:
    core = [p for p in mapped_libs() if "liblme4core" in p]
    # numpy's own ILP64 OpenBLAS (numpy.libs/) is a separate library with other names.
    blas = [p for p in mapped_libs() if re.search(r"blas|lapack|gfortran|quadmath", p)
            and "numpy.libs" not in p]
    print(f"\nlme4python.__file__ = {lme4python.__file__}\ncore = {core}\nblas = {blas}")
    assert len(core) == 1
    if not INSTALLED:
        pytest.skip("dev run (set LME4PYTHON_TEST_INSTALLED=1 for an installed package)")
    assert "site-packages" in lme4python.__file__
    assert Path(core[0]).parent == PKG / "_lib"
    assert blas and all(Path(p).parent == PKG / "_lib" for p in blas)
    assert not [p for p in mapped_libs() if "conda" in p]


def test_wheel_core_has_no_fma() -> None:
    """DESIGN D28: baseline x86-64 (R's gcc build has no FMA)."""
    if not INSTALLED:
        pytest.skip("installed package only")
    if shutil.which("objdump") is None:
        pytest.skip("objdump not available")
    asm = subprocess.run(["objdump", "-d", "--no-show-raw-insn", str(PKG / "_lib" / "liblme4core.so")],
                         capture_output=True, text=True, check=True).stdout
    n = len(re.findall(r"\svfn?m(?:add|sub)\w*\s", asm))
    print(f"\nFMA instructions in liblme4core.so: {n}")
    assert n == 0


def test_sleepstudy_ml_bitwise_vs_fixture() -> None:
    R = load_fixture(FIXTURE)["quantities"]
    m = lmer("Reaction ~ Days + (Days|Subject)", load_sleepstudy(), REML=False)
    print(f"\nfixef {m.fixef}\ntheta {list(m.theta)}\nsigma {m.sigma!r} logLik {m.logLik!r}")
    assert m.fixef == R["fixef"]
    assert list(m.theta) == R["theta"]
    assert (m.sigma, m.logLik) == (R["sigma"], R["logLik"])
    assert _capi._lib.lme4_capi_version() == _capi.CAPI_VERSION
