"""Cross-track behaviour that exists only after merges (orchestrator).

Values from R 4.5.3 / lme4 2.0-6, printed with %.17g:
  d <- sleepstudy; d$w <- 1 + (d$Days %% 3)
  m  <- lmer(Reaction ~ Days + (Days|Subject), d, weights = w, subset = Days > 0)
  m2 <- update(m, REML = FALSE); anova(m2)
"""
import numpy as np

import lme4python as L
from test_glue_sleepstudy import load_sleepstudy

R_VALUES = np.array([
    0.8908746549627842,
    -0.04518428663296917,
    0.20961118029222678,
    248.23468201398464,
    10.95538296773187,
    0.8575143111808146,
    -0.041639230610663866,
    0.2030111382248683,
    248.23468201398416,
    10.955382967732364,
    32.136780800559684,
    -784.5811267508259,
    40.5932660012869])   # theta(m), fixef(m), theta(m2), fixef(m2), sigma(m2), logLik(m2), anova F


def _fit():
    d = dict(load_sleepstudy())
    w = 1 + (d["Days"] % 3)
    return L.lmer("Reaction ~ Days + (Days|Subject)", d, weights=w, subset=d["Days"] > 0)


def test_update_keeps_track_K_arguments_and_matches_R() -> None:
    """Tracks K (weights/subset) x M (update/anova): update() must re-use them."""
    m = _fit()
    m2 = L.update(m, REML=False)
    a = L.anova(m2)
    fv = np.asarray(a.columns["F value"] if hasattr(a, "columns") else a["F value"], float)
    got = np.concatenate([m.theta, list(m.fixef.values()), m2.theta, list(m2.fixef.values()),
                          [m2.sigma, float(m2.logLik)], fv])
    assert got.tobytes() == R_VALUES.tobytes()
    assert L.nobs(m2) == 162


def test_control_update_without_weights_differs() -> None:
    m = _fit()
    m.call.pop("weights")                      # the pre-merge behaviour
    m2 = L.update(m, REML=False)
    assert m2.theta.tobytes() != R_VALUES[5:8].tobytes()
