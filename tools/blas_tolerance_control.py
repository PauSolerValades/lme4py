"""Control for tests/blas_tolerance.py (DESIGN E6 option A).

On an installed wheel (``blas_kind() == "scipy-openblas"``) dividing the documented
tolerances by 100 must make the affected tests fail; on the dev build the tests stay
bitwise and this control does nothing. Needs the installed wheel on
``$LME4PYTHON_LIB`` or a wheel install; run:

    LME4PYTHON_LIB=<pkg>/_lib/liblme4core.so python tools/blas_tolerance_control.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import blas_tolerance as B                                              # noqa: E402


def main() -> None:
    if not B.IS_SCIPY:
        print("blas_kind()==system: tests stay bitwise, nothing to tighten")
        return
    for k, (rtol, atol) in B.TOL.items():
        B.TOL[k] = (rtol / 100, atol / 100)
    import pytest
    rc = pytest.main(["-q", "-x", "--no-header", "-p", "no:cacheprovider",
                      str(ROOT / "tests" / "test_fixed_formula.py"),
                      str(ROOT / "tests" / "test_nlminb.py"),
                      str(ROOT / "tests" / "test_nlminb_lmer.py")])
    assert rc != 0, "100x tighter tolerances should fail on an installed wheel"
    print("control ok: the wheel tests fail with 100x tighter tolerances")


if __name__ == "__main__":
    main()