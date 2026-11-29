"""Track Y4: glmer.nb() vs genuine R lme4 2.0-6 / MASS 7.3-65 (fixtures
tests/fixtures/glmer_nb/, tools/gen_fixture_glmer_nb.R). Needs `zig build` and
PyPI nlopt==2.11.0. Everything is compared bitwise (0 ulps)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from fixtures_io import read_fixture
from test_lmer_sleepstudy import bits

from lme4python import glmernb

FX = Path(__file__).parent / "fixtures" / "glmer_nb"


# ---- nmath digamma / trigamma ------------------------------------------------------

def test_digamma_trigamma_bitwise() -> None:
    R = read_fixture(FX / "nmath")
    x = [float(v) for v in R["x"]]
    assert bits([glmernb.digamma(v) for v in x]) == bits(R["digamma"])
    assert bits([glmernb.trigamma(v) for v in x]) == bits(R["trigamma"])


def test_digamma_control_can_fail() -> None:
    """Control: the same asymptotic series without the backward recurrence's
    PR#13714 summation order (forward instead of backward) is not R's bits."""
    R = read_fixture(FX / "nmath")
    x = [float(v) for v in R["x"]]
    orig = glmernb._dpsifn1

    def forward(xx, n):     # digamma via 1/x + 1/(x+1) + ... in the other order
        if n != 0 or not (0 < xx < 8):
            return orig(xx, n)
        k = int(8 - xx) + 1
        return orig(xx + k, n) + sum(1.0 / (xx + i) for i in range(k))
    glmernb._dpsifn1 = forward
    try:
        assert bits([glmernb.digamma(v) for v in x]) != bits(R["digamma"])
    finally:
        glmernb._dpsifn1 = orig
