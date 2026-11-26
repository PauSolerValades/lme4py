"""Self-checks of the binary array fixture and its reader (no R needed)."""
from pathlib import Path

import numpy as np

from fixtures_io import read_fixture
from test_fixture_contract import load_fixture

FX = read_fixture(Path(__file__).parent / "fixtures" / "sleepstudy_ml")


def test_shapes_and_known_values() -> None:
    assert FX["X"].shape == (180, 2)
    assert np.all(FX["X"][:, 0] == 1.0)                       # intercept column
    assert np.array_equal(FX["X"][:10, 1], np.arange(10.0))   # Days 0..9, column-major read
    assert FX["y"][0] == 249.56                               # sleepstudy$Reaction[1]
    assert FX["Zt"]["shape"] == (36, 180) and FX["Zt"]["x"].size == 342
    assert FX["Lind"].min() == 1 and FX["Lind"].max() == 3    # 1-based, as R
    assert list(FX["theta0"]) == [1.0, 0.0, 1.0]
    assert FX["lower"][1] == -np.inf


def test_agrees_with_scalar_fixture() -> None:
    """Both fixtures come from the same R fit: theta and -2*logLik must match exactly."""
    q = load_fixture()["quantities"]
    assert list(FX["theta_hat"]) == q["theta"]
    assert FX["deviance_hat"][0] == -2 * q["logLik"]
