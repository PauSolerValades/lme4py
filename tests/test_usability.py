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
