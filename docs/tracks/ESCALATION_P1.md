# ESCALATION P1 — Track P1 (polish / re-audit)

## 1. glmer links that lme4 evaluates through R closures (cloglog, sqrt, 1/mu^2)

**Question.** R 2.1-0 fits `glmer(..., binomial(link = "cloglog"))`,
`glmer(..., poisson(link = "sqrt"))` and `glmer(..., inverse.gaussian)` (link `1/mu^2`).
lme4python refuses them with `RuntimeError: link ... not supported` from the C core.
Should the C core get a way to evaluate these links?

**Why a human is needed.** It changes the C++ core (`src/core/glmFamily.*`) and the C API,
which COMMON.md reserves to the owner. lme4's C++ has classes for logit, probit, cauchit,
log, identity, inverse and (without `linkFun`) cloglog; everything else (sqrt, 1/mu^2,
cloglog's `linkFun`, any non-standard family) falls back to *R closures* stored in the
family object (`glmLink::linkFun` etc. call `d_linkFun(mu)` in R). Our port made those
base methods throw (D30: "R-callback paths throw 'family/link not supported'").

**Options.**
- **A. Callback (as D39 did for nlmer).** The C API gets family/link callbacks (function
  pointers + user data) for the base `glmLink`/`glmDist` methods; Python supplies R 4.5.3's
  `make.link()`/`family()` closures ported (`linkfun`, `linkinv`, `mu.eta`, `variance`,
  `dev.resids`, `aic`). Same mechanism as R, covers any family/link R accepts. Larger change
  (C API version bump; one Python call per PIRLS step).
- **B. New C++ link classes** (`sqrtLink`, `cloglogLink::linkFun`, an `inverseSquareLink`).
  Small, no callback; but not R's mechanism (R runs its closures), so bitwise equality
  must be shown case by case; other families/links stay refused.
- **C. Keep refusing** (document it as a deviation).

**Recommendation.** A, consistent with D39 (R's evaluation path, general).

**Evidence.** `tools/gen_fixture_p1.R` section 2 (`tests/fixtures/p1/errors/`: R's fixef
and theta for the three fits, no warnings); `tests/test_p1_predict.py::
test_closure_links_escalated` (R fits; ours raises "not supported"). The R stats-family
*inverse* links used after the fit (`predict(type = "response")`, `simulate`) are already
ported for all of them (`glmer.linkinv`, Track P1), so only fitting is missing.
