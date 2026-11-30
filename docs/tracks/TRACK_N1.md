# Track N1 — `nlmer()`: callback C API, nlsResp/nlmerLaplace, selfStart models

Rules: `docs/tracks/COMMON.md` (commit after every verified step; one step at a time).
Build `zig build` (debug/safe/fast must all be bitwise, AGENTS.md), pytest
`/tmp/lme4venv/bin/python -m pytest -q`. **Read DESIGN D39 first (owner decision).**

**Exceptions granted:** you may add to `src/` (port lme4's nlsResp + nlmer C++ into
the existing ported files, logging changes at the top as now), extend the C API
(`src/lme4_capi.h`, `src/capi/`, `lme4python/_capi.py`; bump v10 -> v11), and add
fixtures. Upstream: **lme4 2.1-0** at `/home/psoler/.local/src/lme4-2.1-0`
(CRAN tarball; never GitHub master). R oracle: the main conda R (lme4 2.1.0;
generators must keep the `stopifnot(packageVersion("lme4") == "2.1.0")` guard).

## Goal

`lme4python.nlmer(formula, data, start, ...)` equals R's `nlmer()` bitwise:
same devfun calls in order (Track C tracing pattern), same fit (fixef, theta,
sigma, logLik, deviance, u, devcomp).

1. **C++**: `nlsResp` (respModule) and `nlmerLaplace` with `prssUpdate`/`nstepFac`
   (external.cpp), `nls_Create`/`nls_Laplace`/`nls_updateMu`. Where R does
   `d_nlmod.eval(d_nlenv)` call a **callback** (C function pointer + `void *` user
   data) that, given the per-parameter vectors (R copies `lp` into the env by
   `d_pnames`), fills `mu` (n) and the gradient (n x npar, R's column order).
   Errors from the callback must propagate as C API errors (no longjmp, no abort).
2. **Python glue**: `nlmer`, `nlformula` (three-part formula `y ~ nlmodel ~ fixed |
   group`, R's parsing and errors, e.g. `start` required, `start$nlpars`),
   `nlmerControl` (R defaults), the `mkdevfun` nlsResp branch (nAGQ 0 and 1; nAGQ > 1:
   R's error text), optimizer path as R (Nelder_Mead default), result object
   (`nlmerMod`-like on the existing LmerMod; `isNLMM`).
3. **Models**: R 4.5.3's 10 `stats` selfStart models (D39 list) — their
   value + gradient code ported operation for operation (read the code from R:
   `deparse(SSlogis)` etc., or `src/library/stats/R/zzModels.R` of the R 4.5.3
   source). Only the model function, not their `initial` (self-start) algorithms
   unless nlmer itself calls them (check). Plus a **Python callable** API for custom
   models: `f(params: dict[str, ndarray], data) -> (value, gradient)`; DESIGN entry
   for the exact signature.

## Fixtures (genuine R 2.1-0; generator under tools/; D8)

`Orange` (SSlogis, `Asym | Tree`, and `Asym + xmid | Tree`), lme4's own nlmer test
cases (`tests/nlmer*.R` in the lme4 source), and at least 3 other selfStart models
on datasets R ships (e.g. `Puromycin`/SSmicmen, `Loblolly`/SSasymp, `Theoph`/SSfol)
where nlmer converges; `nAGQ = 0`; a custom model via `deriv()` (to grade the
Python-callable path: write the same arithmetic in Python). Traces of every devfun
call, the fit, and R's errors (`nAGQ = 2`, missing `start`).

## Acceptance

1. Traces and fits bitwise for every case; each selfStart model's value and
   gradient bitwise vs R on a grid of inputs; R's errors reproduced.
2. A control per mechanism (wrong model, perturbed start, nAGQ); callback errors
   surface as Python exceptions (test it).
3. `zig build test` + full pytest bitwise in debug, safe and fast; pyflakes +
   import check. Notes with DESIGN / pitfalls / ROADMAP blocks (next free: D40,
   pitfall 143). Post-fit (summary text, vcov, ...) is Track N2 — not here.
