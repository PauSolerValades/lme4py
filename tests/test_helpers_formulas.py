"""Track Z2: formula tools (findbars, nobars, subbars, expandDoubleVerts, reOnly)
byte-equal to R's deparse1() of lme4 2.0-6 results (tests/fixtures/helpers/formulas,
tools/gen_fixture_helpers.R)."""
from __future__ import annotations

import pytest

from lme4python import formula_tools as F
from lme4python.inference import deparse_lines
from test_helpers_vcconv import facts

T = facts("formulas")
FORMULAS = T["formulas"]
CASES = [(k + 1, f) for k, f in enumerate(FORMULAS)]
FUNS = {
    "findbars": F.findbars, "nobars": F.nobars, "subbars": F.subbars,
    "expandDoubleVerts": F.expandDoubleVerts, "reOnly": F.reOnly,
    "reOnly_response": lambda f: F.reOnly(f, response=True),
}


def expected(k: int, fn: str):
    key = f"{k}_{fn}"
    if key + "_error" in T:
        return ("error", T[key + "_error"][0])
    return T.get(key)


@pytest.mark.parametrize("fn", list(FUNS))
def test_formula_function_equals_R(fn) -> None:
    n = 0
    for k, f in CASES:
        want = expected(k, fn)
        if want is None:                  # reOnly only on formulas
            continue
        got = FUNS[fn](f)
        if fn == "findbars":
            got = ["NULL"] if got is None else got
        else:
            got = [got]
        assert got == want, (f, fn, got, want)
        n += 1
    assert n >= 20


def test_deparse_lines_match_R_line_breaks() -> None:
    """Multi-line R deparse (width.cutoff 60) of each result via inference.deparse_lines."""
    for k, f in CASES:
        for fn in FUNS:
            want = T.get(f"{k}_{fn}_lines")
            if want is None:
                continue
            got = FUNS[fn](f)
            assert deparse_lines(got) == [w.replace("\t", "") for w in want], (f, fn)


def test_controls() -> None:
    """Controls: without the a/b reversal or the || split the results differ from R."""
    assert F.findbars("y ~ 1 + (1 | a/b)") == ["1 | b:a", "1 | a"]
    assert F.findbars_x(F._ast("y ~ (x || g)"), default_special=None) == [F._ast("diag(x | g)")]
    assert F.reOnly("y ~ x") == "~NULL"


def test_reOnly_misuse() -> None:
    with pytest.raises(TypeError):        # R: formal argument "doublevert_split" matched twice
        F.reOnly("y ~ (1 | g)", doublevert_split=False)
    with pytest.raises(NotImplementedError):
        F.reOnly("y ~ (1 | g)", bracket=False)
