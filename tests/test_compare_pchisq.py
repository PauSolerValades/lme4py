"""Track M: R's pchisq (lme4python/pchisq.py, port of R 4.5.3 nmath pgamma) vs R
on 4307 random (x, df) covering every pgamma_raw branch, both tails, log.p
(tests/fixtures/compare/pchisq, tools/gen_fixture_compare.R)."""
from pathlib import Path

import math

import numpy as np
import pytest

import lme4python.pchisq as P
from fixtures_io import read_fixture

R = read_fixture(Path(__file__).parent / "fixtures" / "compare" / "pchisq")
KINDS = {"upper": (False, False), "lower": (True, False), "upper_log": (False, True),
         "lower_log": (True, True)}


def mismatches(key: str) -> int:
    lt, lg = KINDS[key]
    got = np.array([P.pchisq(x, d, lt, lg) for x, d in zip(R["x"], R["df"])])
    return int(np.sum(got.view("<i8") != R[key].view("<i8")))


@pytest.mark.parametrize("key", KINDS)
def test_pchisq_bitwise_equal_to_R(key) -> None:
    assert len(R["x"]) == 4307
    assert mismatches(key) == 0


def test_control_cpython_lgamma_differs(monkeypatch) -> None:
    """Control: stirlerr's C99 lgamma taken from CPython (its own algorithm)
    instead of glibc changes R's bits."""
    monkeypatch.setattr(P, "_c_lgamma", math.lgamma)
    assert mismatches("upper") > 0
