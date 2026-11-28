"""Owner decision E2 (DESIGN D15): integer `subset=` = Python 0-based indices with
numpy semantics. Python index k behaves as R's row k + 1. R values (R 4.5.3 /
lme4 2.0-6, %.17g) from the equivalent 1-based R calls, e.g.
  lmer(Reaction ~ Days + (Days|Subject), sleepstudy, subset = c(3,1,1,2,4:180))
"""
import numpy as np
import pytest

import lme4python as L
from test_glue_sleepstudy import load_sleepstudy

F = "Reaction ~ Days + (Days|Subject)"
CASES = {   # python 0-based index array -> (R values theta, fixef, sigma, REMLcrit; first names; nobs)
    "repeats_and_order": (np.r_[2, 0, 0, 1, np.arange(3, 180)],
        [0.96923687547485904, 0.014405053235175425, 0.23241170095227154, 251.34276432528634,
         10.477129200100658, 25.505176495493259, 1752.1744923177907],
        ["3", "1", "1.1", "2", "4", "5"], 181),
    "negative_from_end": (np.r_[-1, -2, np.arange(0, 170)],
        [0.96440064613554766, 0.008983425892339433, 0.22861111565552522, 250.80201518137957,
         10.551092688426131, 26.115940022385342, 1673.5796496028124],
        ["180", "179", "1", "2", "3", "4"], 172),
}


@pytest.mark.parametrize("case", CASES)
def test_integer_subset_as_R_row_plus_one(case) -> None:
    idx, want, names, nobs = CASES[case]
    m = L.lmer(F, load_sleepstudy(), subset=idx)
    got = np.r_[m.theta, list(m.fixef.values()), m.sigma, L.REMLcrit(m)]
    assert got.tobytes() == np.array(want).tobytes()
    assert m.row_names[:6] == names and L.nobs(m) == nobs


def test_out_of_bounds_and_float_indices_raise() -> None:
    with pytest.raises(IndexError, match="180 is out of bounds for 180 rows"):
        L.lmer(F, load_sleepstudy(), subset=np.arange(181))
    with pytest.raises(TypeError, match="integers"):
        L.lmer(F, load_sleepstudy(), subset=np.array([0.0, 1.0]))


def test_control_one_based_reading_differs() -> None:
    """Reading the same array as R's 1-based indices would fit other rows."""
    idx, want, _, _ = CASES["repeats_and_order"]
    m = L.lmer(F, load_sleepstudy(), subset=idx - 1)       # what idx means in R
    assert np.r_[m.theta].tobytes() != np.array(want[:3]).tobytes()
