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

## E2 — `subset=` with integer indices: R (1-based) or Python (0-based)? `OPEN`

- From: Track K (WP-DATA), full text `docs/tracks/ESCALATION_K.md` §1.
- Either convention silently fits different rows for someone (R scripts ported
  verbatim vs Python users).
- Current state (safe): only boolean masks or an R expression string (`"Days > 0"`)
  are accepted; integer arrays raise with a message showing how to build a mask.
- Options: (A) numpy semantics; (B) R semantics; (C) masks only (current).
- Worker and orchestrator: keep (C); add (A) later only if users ask, documented
  as a deviation from R.

## E3 — names on `fitted()`/`residuals()` (would reverse D11 E2) `OPEN`

- From: Track K, `docs/tracks/ESCALATION_K.md` §2.
- R returns named vectors (frame row names; with `na.exclude`, omitted rows
  inserted). We return a plain `ndarray` (D11 E2); names are on the model
  (`m.row_names`, `na_action(m)`), tested against R on 12 fits.
- Options: (A) keep ndarray + names on the model (current); (B) dict name -> value
  for all accessors; (C) ndarray subclass with `.names`; (D) `names=True` keyword.
- Worker and orchestrator: (A), optionally a `rownames(m)` helper. Only choose (B)
  if you want R's named vectors everywhere (then all accessors in one wave).

## E4 — make the unused R-RNG shim abort if ever called? `OPEN` (optional)

- From: Track R, `docs/tracks/ESCALATION_R.md`. Its main question is **resolved**:
  the premise (R's METIS reads R's RNG) was false; METIS uses GKlib's own seeded
  MT, our METIS orderings equal R's bitwise; D4 and the shim comment corrected (A).
- Remaining option C: make `src/compat/R_ext/Random.h`'s `unif_rand` abort, so a
  future SuiteSparse that starts calling it crashes loudly instead of silently
  differing from R. Changes build behaviour; bits today unchanged.
- Orchestrator: optional; `make test-metis-rng` already catches an ordering change.

## E5 — CHOLMOD error handler (R installs one; we don't) `OPEN`

- From: Track U, full text `docs/tracks/ESCALATION_U.md`.
- Numbers are identical either way. Differences: (1) at numerically degenerate
  theta R emits `CHOLMOD warning 'not positive definite' ...` twice per devfun
  call, we are silent (test kept as strict xfail); (2) on CHOLMOD out-of-memory R
  raises an R error, our core would **segfault** the Python process (not reproduced).
- Options: (A) leave and document; (B) install a handler in the core + a C API
  warning channel (`lme4_last_warning()`, version bump) so warnings reach Python
  with R's text and errors become exceptions.
- Worker and orchestrator: (B). It is a C core / C API change, hence yours.

