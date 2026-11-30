"""Track Z2: GQdk (lme4 sparsegrid.R) and the shipped GQN table (owner decision E8,
lme4python/data, tools/gen_gqn_table.R) bitwise vs genuine R
(tests/fixtures/helpers/GQdk)."""
from __future__ import annotations

import re

import numpy as np
import pytest

from fixtures_io import read_fixture
import hashlib

from lme4python import helpers
from lme4python.helpers import GQN, GQdk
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
    want = R[f"GQdk_{d}_{k}"]
    for got in (GQdk(d, k, GQN=table), GQdk(d, k)):        # fixture entries, shipped table
        assert got.shape == want.shape
        assert bits(got.ravel(order="F")) == bits(want.ravel(order="F"))


def test_shipped_GQN_equals_R() -> None:
    """All 326,359 numbers of R's GQN (md5 of R's float64 bytes, d then k order),
    the entry counts per d, R's vector entries and the fixture's matrices."""
    tab = helpers._gqn_table()
    keys = sorted(tab)
    flat = np.concatenate([tab[k].ravel(order="F") for k in keys]).astype("<f8")
    assert flat.size == 326359
    assert hashlib.md5(flat.tobytes()).hexdigest() == T["GQN_md5"][0]
    assert [sum(1 for d, _ in keys if d == dd) for dd in range(1, 21)] == \
        [int(v) for v in T["GQN_lengths"]]
    assert GQN(2, 1).ndim == 1 and bits(GQN(2, 1)) == bits([float(v) for v in T["GQN_2_1"]])
    for c in T["cases"]:
        d, k = (int(v) for v in c.split(","))
        assert bits(GQN(d, k).ravel(order="F")) == bits(R[f"GQN_{d}_{k}"].ravel(order="F"))


def test_GQdk_errors() -> None:
    for key, args in (("vec", (2, 1)), ("d21", (21, 1)), ("k26", (2, 26)), ("d0", (0, 1))):
        with pytest.raises(ValueError, match=re.escape(T[f"error_{key}"][0])):
            GQdk(*args, GQN=table)
        with pytest.raises(ValueError, match=re.escape(T[f"error_{key}"][0])):
            GQdk(*args)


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
