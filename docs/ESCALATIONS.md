# ESCALATIONS — decisions waiting for the owner

Workers stop on items that need a human (docs/tracks/COMMON.md, "Escalation") and
file them here via the orchestrator. Each entry: status, the worker's full file,
and the orchestrator's recommendation. Nothing here blocks other work unless noted.

## E1 — p = 0 models (`y ~ 0 + (1|g)`): uninitialized `ldRX2` in R's own lme4 `OPEN`

- From: Track I (WP-FIX), full text `docs/tracks/ESCALATION_I.md`.
- Finding: lme4 2.0-6 never initializes `merPredD::d_ldRX2` when there are no fixed
  effects; R reports memory garbage (`5.4e-312`, `5.2e-310` in two runs), and so would
  our port. Fit, trace, theta, sigma, logLik are unaffected and match R bitwise.
- Current state: p = 0 raises `NotImplementedError` (safe).
- Options: (1) keep raising; (2) initialize `d_ldRX2 = 0` in the C++ core (one line,
  deviates from upstream source, removes undefined behaviour); (3) set 0 in the
  Python glue only.
- Worker's recommendation: (2), and report the bug upstream.
- Orchestrator: agree with (2). It is the mathematically right value
  (log det of a 0x0 matrix) and equals R whenever R's garbage is negligible, as
  observed. Needs your OK because it changes the C core.
