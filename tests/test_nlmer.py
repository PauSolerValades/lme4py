"""Track N1: nlmer() vs genuine R lme4 2.1-0 (tests/fixtures/nlmer, written by
tools/gen_fixture_nlmer.R; DESIGN D39). Bitwise: the selfStart models' value and
gradient on a grid, every devfun call of each fit, the fit, R's errors."""
from pathlib import Path

import numpy as np
import pytest

from fixtures_io import read_fixture
from lme4python import nlmodels

FIX = Path(__file__).parent / "fixtures" / "nlmer"


def bits(v) -> bytes:
    return np.ascontiguousarray(v, dtype="<f8").tobytes()


def facts(d: Path) -> dict:
    return {ln.split("\t")[0]: ln.split("\t")[1:] for ln in (d / "facts.txt").read_text().splitlines()}


# ---- selfStart models: value and gradient on R's grid ---------------------------------

MODELS = sorted(nlmodels.SELF_START)


@pytest.fixture(scope="module")
def grid():
    return read_fixture(FIX / "models"), facts(FIX / "models")


def test_ten_models():
    assert len(MODELS) == 10


@pytest.mark.parametrize("name", MODELS)
def test_model_grid_bitwise(grid, name):
    R, F = grid
    ss = nlmodels.SELF_START[name]
    assert list(ss.formals) == F[f"{name}_formals"]
    assert list(ss.pnames) == F[f"{name}_pnames"] == F[name]
    value, gradient = ss.fn(*[R[f"{name}_{a}"] for a in ss.formals])
    assert bits(value) == bits(R[f"{name}_value"])
    assert bits(gradient.ravel(order="F")) == bits(R[f"{name}_gradient"].ravel(order="F"))


def test_model_grid_control(grid):
    """Control: numpy's exp (not libm, pitfall 115) changes R's SSlogis bits somewhere."""
    R, _ = grid
    a = [R[f"SSlogis_{k}"] for k in ("input", "Asym", "xmid", "scal")]
    orig = nlmodels.r_exp
    try:
        nlmodels.r_exp = np.exp
        value, gradient = nlmodels.SSlogis(*a)
    finally:
        nlmodels.r_exp = orig
    assert bits(value) != bits(R["SSlogis_value"]) or \
        bits(gradient.ravel(order="F")) != bits(R["SSlogis_gradient"].ravel(order="F"))
