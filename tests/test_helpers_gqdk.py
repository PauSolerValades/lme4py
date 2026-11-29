"""Track Z2: GQdk (lme4 sparsegrid.R) bitwise vs genuine R, with lme4's GQN table
entries taken from the fixture (tests/fixtures/helpers/GQdk). The table itself is
not shipped (ESCALATION_Z2 item 1)."""
from __future__ import annotations

import re

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python.helpers import GQdk
from test_helpers_vcconv import FX, bits, facts

R = read_fixture(FX / "GQdk")
T = facts("GQdk")


def table(d: int, k: int):
    if (d, k) == (2, 1):
        return np.array([float(v) for v in T["GQN_2_1"]])     # R stores a vector here
    return R[f"GQN_{d}_{k}"]


@pytest.mark.parametrize("case", T["cases"])
def test_GQdk_bitwise(case) -> None:
    d, k = (int(v) for v in case.split(","))
    got = GQdk(d, k, GQN=table)
    want = R[f"GQdk_{d}_{k}"]
    assert got.shape == want.shape
    assert bits(got.ravel(order="F")) == bits(want.ravel(order="F"))


def test_GQdk_errors() -> None:
    for key, args in (("vec", (2, 1)), ("d21", (21, 1)), ("k26", (2, 26)), ("d0", (0, 1))):
        with pytest.raises(ValueError, match=re.escape(T[f"error_{key}"][0])):
            GQdk(*args, GQN=table)
    with pytest.raises(NotImplementedError, match="ESCALATION_Z2"):
        GQdk(2, 2)


def test_control_exact_unique_differs() -> None:
    """Control: bitwise row uniqueness (not R's 15-digit strings) keeps more rows."""
    from lme4python import helpers
    old = helpers._as_char15
    helpers._as_char15 = lambda v: repr(float(v))
    try:
        n = sum(GQdk(*(int(v) for v in c.split(",")), GQN=table).shape[0] for c in T["cases"])
    finally:
        helpers._as_char15 = old
    assert n != sum(R[f"GQdk_{c.replace(',', '_')}"].shape[0] for c in T["cases"])
