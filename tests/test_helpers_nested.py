"""Track Z2: isNested and factorize vs genuine R (tests/fixtures/helpers/nested)."""
from __future__ import annotations

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python.formula_tools import factorize, isNested
from lme4python.rformula import RFactor
from test_helpers_vcconv import FX, facts, load_dataset

T = facts("nested")
R = read_fixture(FX / "nested")


def test_isNested_equals_R() -> None:
    want = [v == "TRUE" for v in T["isNested"]]
    got = []
    for case in T["isNested_cases"]:
        ds, a, b = case.split(":")
        d = load_dataset(ds)
        got.append(isNested(d[a], d[b]))
    assert got == want
    assert True in want and False in want             # both answers covered


def test_isNested_length_error() -> None:
    with pytest.raises(ValueError, match=T["isNested_lengths_error"][0].replace("(", r"\(")
                       .replace(")", r"\)")):
        isNested(load_dataset("sleepstudy")["Days"], load_dataset("cbpp")["herd"])


def test_factorize_equals_R() -> None:
    for i, case in enumerate(T["factorize_cases"], start=1):
        ds, rest = case.split("|", 1)
        form, char_only = rest.rsplit("|", 1)
        out = factorize(form, load_dataset(ds), char_only=char_only == "TRUE")
        assert list(out) == T[f"factorize_{i}_names"]
        for nm in out:
            is_fac = T[f"factorize_{i}_class_{nm}"] == ["factor"]
            assert isinstance(out[nm], RFactor) == is_fac, (case, nm)
            if is_fac:
                assert out[nm].levels == T[f"factorize_{i}_levels_{nm}"], (case, nm)
                assert np.array_equal(out[nm].codes, R[f"factorize_{i}_codes_{nm}"]), (case, nm)
