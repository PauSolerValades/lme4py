"""Python-usability deviations from R chosen by the owner (DESIGN D10, C3/C4)."""
import logging

import pytest

from lme4python import lmer, lmerControl
from test_glue_sleepstudy import load_sleepstudy
from test_lmer_sleepstudy import CASES, FORMULA


def singular_data():
    data = dict(load_sleepstudy())
    data["y"] = CASES["singular"][1]
    return data


def test_message_visible_by_default(capsys) -> None:
    lmer(CASES["singular"][0], singular_data(), REML=False)
    assert "boundary (singular) fit" in capsys.readouterr().err      # as R prints it


def test_message_can_be_silenced(capsys) -> None:
    lg = logging.getLogger("lme4python")
    old = lg.level
    lg.setLevel(logging.WARNING)
    try:
        lmer(CASES["singular"][0], singular_data(), REML=False)
    finally:
        lg.setLevel(old)
    assert "boundary (singular) fit" not in capsys.readouterr().err


def test_unknown_optCtrl_name_warns_and_changes_nothing() -> None:
    ref = lmer(FORMULA, load_sleepstudy(), REML=False)
    with pytest.warns(UserWarning, match=r"unknown NLopt option\(s\) \['xtol_rell'\]"):
        m = lmer(FORMULA, load_sleepstudy(), REML=False,
                 control=lmerControl(optCtrl={"xtol_rell": 1e-12}))
    assert m.theta.tobytes() == ref.theta.tobytes()                 # ignored, as in R


def test_message_follows_redirected_stderr() -> None:
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):                 # redirected after import
        lmer(CASES["singular"][0], singular_data(), REML=False)
    assert "boundary (singular) fit" in buf.getvalue()


def test_check_level_as_string_like_R() -> None:
    """R chk.cconv: lmerControl(check.conv.grad = "stop") = default list, action "stop"."""
    from lme4python.driver import _makeCC, getSingTol
    c = lmerControl(check_conv_grad="stop", check_conv_singular="ignore", check_conv_hess="message")
    assert c.check_conv_grad == _makeCC("stop", 2e-3, relTol=None)
    assert c.check_conv_singular == _makeCC("ignore", getSingTol())
    assert c.check_conv_hess == _makeCC("message", 1e-6)


def test_check_level_string_reproduces_R_stop() -> None:
    """End to end: Track G's grad_stop case (R's error text) with the string form."""
    from test_branches import mismatches, run
    out = run("grad_stop", control=lmerControl(check_conv_grad="stop", optCtrl={"maxeval": 40}))
    assert isinstance(out[0], RuntimeError)
    assert mismatches("grad_stop", *out) == []
