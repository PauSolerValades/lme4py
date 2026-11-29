"""Track Z2: R's nmath pt / dt / qt (TOMS 708 bratio) bitwise vs genuine R
(tests/fixtures/helpers/nmath_t)."""
from __future__ import annotations

import numpy as np

from fixtures_io import read_fixture
from lme4python.pt import dt, pt, qt
from test_helpers_vcconv import FX, bits

R = read_fixture(FX / "nmath_t")


def _bad(f, *cols, want):
    got = np.array([f(*a) for a in zip(*cols)])
    ok = (np.isnan(got) & np.isnan(want)) | (got.view(np.int64) == want.view(np.int64))
    return np.flatnonzero(~ok), got


def test_pt_bitwise() -> None:
    for tail, key in ((True, "pt_lower"), (False, "pt_upper")):
        bad, got = _bad(lambda x, d: pt(x, d, tail), R["pt_x"], R["pt_df"], want=R[key])
        assert len(bad) == 0, (key, len(bad), [(R["pt_x"][i], R["pt_df"][i], got[i],
                                                R[key][i]) for i in bad[:5]])
    assert len(R["pt_x"]) > 7000


def test_dt_bitwise() -> None:
    bad, got = _bad(dt, R["pt_x"], R["pt_df"], want=R["dt"])
    assert len(bad) == 0, (len(bad), [(R["pt_x"][i], R["pt_df"][i], got[i], R["dt"][i])
                                      for i in bad[:5]])


def test_qt_bitwise() -> None:
    bad, got = _bad(qt, R["qt_p"], R["qt_df"], want=R["qt"])
    assert len(bad) == 0, (len(bad), [(R["qt_p"][i], R["qt_df"][i], got[i], R["qt"][i])
                                      for i in bad[:5]])


def test_control_symmetry_is_not_bitwise() -> None:
    """Control: 1 - pt(-x) (mathematically pt(x)) differs from R's bits somewhere."""
    bad, _ = _bad(lambda x, d: 1 - pt(-x, d), R["pt_x"], R["pt_df"], want=R["pt_lower"])
    assert len(bad) > 0
