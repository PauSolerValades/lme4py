# Track Q1 — E10 = A: family/link callbacks, so cloglog / sqrt / 1/mu^2 fit

Rules: `docs/tracks/COMMON.md` (commit after every verified step; one step at a time).
Build `zig build` (debug/safe/fast must all be bitwise, AGENTS.md), pytest
`/tmp/lme4venv/bin/python -m pytest -q`. Read **DESIGN D42**, `docs/C_API_ABI.md`
(§2 contract, §4.2 callback rules) and D39's nlmer callback first.
Upstream: lme4 2.1-0 at `/home/psoler/.local/src/lme4-2.1-0`; R oracle = main conda R
(generators keep `stopifnot(packageVersion("lme4") == "2.1.0")`).

**Exceptions granted:** you may edit `src/core/glmFamily.{cpp,h}` (add the callback
members`), extend the C API (`src/lme4_capi.h`, `src/capi/lme4_capi.cpp`,
`lme4python/_capi.py`; **v11 -> v12**, changelog entry in the header) and add
fixtures. Everything else per COMMON.md.

## Goal

`glmer(..., family = binomial("cloglog"))`, `poisson("sqrt")` and
`inverse.gaussian` (link `1/mu^2`) fit **bitwise** like R 2.1-0, instead of
raising `RuntimeError: link ... not supported` (E10).

1. **C++**: in `glmLink`/`glmDist`, replace the throwing base implementations with
   a call to a C function pointer supplied at construction (five operations:
   `linkfun`, `linkinv`, `mu.eta`, `variance`, `dev.resids`; check in R's
   `glmFamily.cpp`/`external.cpp` exactly which are called and where, and whether
   `aic` is reachable from the fitting path). Same contract as `lme4_nlmod_fn`
   (`src/lme4_capi.h`): writes into caller buffers, returns 0, must not unwind;
   nonzero -> `LME4_ERR_RUNTIME`. Keep the native C++ links on their existing
   virtual methods, untouched — the callback is only the base-class fallback, as
   in R.
2. **C API v12**: `lme4_glmFamily_Create` (or equivalent) grows the five callbacks
   + `void *env`, mirroring R's family list; the changelog entry says exactly what
   moved. Any entry that constructs a family without callbacks must keep working
   for the native links (R does not need them there either).
3. **Python**: `_capi.py` family construction passes the callbacks (module-level
   `ctypes.CFUNCTYPE`s, buffers preallocated per call, no allocation per element);
   the closures are ports of R 4.5.3 `stats::make.link()`/`family()` for the three
   links (`cloglog`: `log(-log1p(-mu))`, `-expm1(-exp(eta))`, ...; `sqrt`;
   `1/mu^2`) — port them **verbatim**, and reuse `glmer.linkinv` (P1) where it is
   the same function. Handle R's `mu` clamping exactly as the closures do.
4. **Keep the refusal honest**: a family/link we have no closure for still raises
   R's own message, not a crash; the nlmer path and the native links must be
   unaffected (their fixtures are the guardrail).

## Fixtures (genuine R 2.1-0; generator under tools/; D8)

`tests/fixtures/p1/errors/` already holds R's fixef/theta for the three fits
(`tools/gen_fixture_p1.R` section 2) — extend that generator (or add one) to
record the full trace (every devfun call: par, value, phase), the fit quantities,
`summary` text and R's warnings, for:
- `cbpp`, `binomial("cloglog")`, `(1 | herd)`, `nAGQ` 0 and 1;
- `grouseticks`, `poisson("sqrt")` (with offset + weights, as the existing case);
- `sleepstudy`, `inverse.gaussian` (link `1/mu^2`);
- one case per link where PIRLS needs a step-halving (pick a dataset that shows it,
  or record that none does), and one `nAGQ = 2`.

## Acceptance

1. Traces and fits bitwise for all cases; summary text byte-exact; R's warnings.
2. The five callback operations are also tested directly against R's closures on a
   dense grid (e.g. `tools/gen_fixture_q1_links.R` + a test), independent of the
   fits — a wrong `mu.eta` must fail there first.
3. Controls: a deliberately perturbed `mu.eta` (or clamping) must break the fit
   test; a family with no closure still raises R's message.
4. Callback errors surface as Python exceptions with the original type/message, and
   the process survives (as N1 tested for nlmer).
5. `zig build test` + full pytest bitwise in debug, safe and fast; pyflakes +
   import check. Notes with DESIGN / pitfalls / ROADMAP blocks (next free: D43,
   pitfall 163).
