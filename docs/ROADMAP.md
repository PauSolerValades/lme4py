# ROADMAP — user-facing lme4 features, ranked

Scope reference: lme4 **2.0-6** (119 exported names, 61 `merMod` methods, 12 `lmer()`
arguments, 24 `lmerControl()` options). The numerical engine is done and bitwise
equal to R for everything below that is marked ✅ (DESIGN D6–D11).

Ranking = how much a typical lmer user notices it missing (1 = blocks most real
analyses). Work packages (WP) group items that touch the same code, so one worker
holds one context. Status: ✅ done · 🔄 in progress (track) · ⛔ blocked (see
`docs/ESCALATIONS.md`) · 👤 needs owner go-ahead before starting · ⬜ todo.

| WP | rank | area | status |
|---|---|---|---|
| WP-INF | 1 | inference & summary (vcov, summary, coef, AIC/BIC...) | ✅ items 1–7 incl. multi-term (H, M) |
| WP-FIX | 1 | fixed-effects formula breadth (interactions, `0+`, `I()`, transforms, poly, ordered factors) | ✅ items 1–7, p = 0 models (E1 fix) |
| WP-DATA | 2 | data handling (NA, subset, weights, offset, contrasts, explicit levels) | ✅ items 1–8 (K; contrasts by I) · integer `subset` ⛔ E2 · fitted names ⛔ E3 |
| WP-RE | 2 | random-effects breadth + multi-term accessors + covariance structures | ✅ items 1–5 (ngrps in WP-INF) |
| WP-PRED | 3 | predict / simulate (incl. R's RNG) | ✅ items 1–3 (L), newdata NA/levels (Q), se.fit (U) |
| WP-CMP | 3 | model comparison (anova, update, refit, refitML, drop1) | ✅ items 1–3 (M) |
| WP-CI | 4 | confidence intervals (Wald, profile, bootstrap) | ✅ Wald, profile (+varianceProf/logProf), bootMer + boot CIs (O); weighted/NA/subset fits (T) |
| WP-DIAG | 5 | diagnostics (hatvalues, cooks, influence, rstudent, condVar, rePCA) | ✅ items 1–2, rePCA (N), influence/dfbeta(s) (Q) · plots 👤 (dependency) |
| WP-OPT | 5 | other optimizers (bobyqa/minqa, Nelder_Mead, nlminbwrap, allFit) | ✅ bobyqa, Nelder_Mead, None, start=, verbose=, allFit (P), nlminbwrap (S) · optimx out of scope |
| WP-HARD | 6 | engine hardening (CHOLMOD error handler, runtime-error path, METIS RNG, scale) | ✅ large models, METIS/supernodal, runtime-error path (R), trace thread-safety (U), CHOLMOD error handler (V), E1 ldRX2 fix, E4 tripwire |
| WP-PKG | 6 | packaging / distribution | ✅ Linux x86_64 wheel (py3-none-manylinux_2_28) + sdist, ziglang build, scipy-openblas32 bundled, clean-install suite 1863 + 33 slow (X) · macOS/Windows, PyPI upload 👤 |
| WP-GLMM | 7 | glmer (families, PIRLS, nAGQ), glmer.nb | 👤 phase 2 |
| WP-NLMM | 8 | nlmer, lmList, misc | 👤 phase 2 |

## Done (for orientation)

✅ `lmer(formula, data, REML=, control=)` ML/REML; nloptwrap with every branch;
shapes `(x|g)`, `(1|g)`, crossed, nested `/`, `||`, several terms per factor,
treatment-contrast factors in the fixed part; `fixef`, `theta`, `sigma`, `logLik`,
`deviance`, `REMLcrit`, `devCrit`, `devcomp`, `optinfo`; single-term `ranef`,
`VarCorr`, `fitted`, `residuals`; `lmerControl` subset incl. check levels as strings.

## Items per work package (in priority order within each WP)

### WP-INF — inference & summary (rank 1)
1. `vcov(m)` (fixed effects; needs `RX`/`unsc` from the core: C getters
   `merPredDunsc`, `merPredDRX` exist in lme4's CALLDEF — additive C API).
2. `summary(m)` object: fixed-effects table (Estimate, Std. Error, t value),
   random-effects table, scaled residual quantiles, AIC/BIC/logLik/deviance/df.resid,
   correlation of fixed effects, convergence messages; `print`/`str` text as R's.
3. `print(m)` / `show` text as R's.
4. `coef(m)` (fixef + ranef per level), `nobs`, `ngrps`, `df.residual`,
   `logLik` df attribute, `AIC`, `BIC`, `extractAIC`, `llikAIC`.
5. `isSingular`, `isREML`, `isLMM`/`isGLMM`/`isNLMM`.
6. `getME(m, name)` for the common names (X, Z, Zt, theta, Lambda, Lambdat,
   beta, b, u, L, RX, flist, cnms, n, p, q, ...), `formula`, `model.matrix`,
   `model.frame`, `terms`, `weights`, `na.action`, `family`.
7. `methTitle`, `formatVC`, `cov2sdcor`/`sdcor2cov`.

### WP-FIX — fixed-effects formula breadth (rank 1)
1. Interactions `a*b`, `a:b`, `(a+b)^2`, numeric×factor, factor×factor (R's
   `terms.formula` ordering and model.matrix column naming/order).
2. `0 +` / `- 1` / `+ 0` (no intercept), term subtraction `- x`.
3. `I()` and arithmetic in formulas; math functions (`log`, `exp`, `sqrt`, `abs`,
   ...) on covariates and on the response.
4. `poly(x, k)` (orthogonal, as R's `poly`), `poly(x, k, raw=TRUE)`, `scale(x)`.
5. Ordered factors (`contr.poly`) and other contrasts (`contr.sum`,
   `contr.helmert`, `contr.SAS`) — needs explicit levels/ordered in the input
   (D9 B2 "later": duck-typed pandas Categorical, no pandas dependency).
6. `.` in formulas, `offset()` terms.
7. Logical covariates (R codes them like factors, `xTRUE`).

### WP-DATA — data handling (rank 2)
1. Missing values: `na.action = na.omit` (R default) / `na.exclude` / `na.fail`,
   incl. fitted/residual names and padding for `na.exclude`.
2. `subset=`.
3. `weights=` (prior weights; core supports them; D10 TD4 shortcut `ldW = 0`).
4. `offset=` argument.
5. `contrasts=` argument.
6. Explicit factor levels (D9 B2 "later"), if not done in WP-FIX.
7. Rank-deficient X: drop columns with R's message (`chkRank.drop.cols`).
8. Remaining `lmerControl` checks: `check.nobs.vs.rankZ`, `check.nlev.gtreq.5`,
   `check.rankX` variants, `check.formula.LHS`, `standardize.X`, `sparseX`.

### WP-RE — random-effects breadth (rank 2)
1. Multi-term `ranef`/`VarCorr` (crossed, nested, `||`; R's order and names);
   `as.data.frame(VarCorr)` shape.
2. `(0 + x | g)`, `(x1 + x2 | g)`, transformed covariates in random terms.
3. Factors inside random terms `(f | g)`, `(0 + f | g)`.
4. lme4 2.x covariance structures: `diag()`, `cs()`, `ar1()` specials
   (`Covariance.diag/cs/ar1`; `mkTheta`/`mkPar` no longer identity).
5. `dummy()`, `ranef(..., drop=, whichel=)`, `ngrps` per factor.

### WP-PRED — predict / simulate (rank 3)
1. `predict(m)` (re.form = NULL / NA / ~0), `predict(m, newdata)` incl.
   `allow.new.levels`; fixed-only predictions.
2. `simulate(m, nsim, seed)` with **R's RNG ported** (Mersenne-Twister +
   Inversion normal) so results equal R's for the same seed.
3. `simulate.formula`, `mkDataTemplate`, `mkParsTemplate`.

### WP-CMP — model comparison (rank 3)
1. `anova(m1, m2, ...)` (LRT; refits REML models with ML like R, `refit = TRUE`).
2. `update(m, formula/args)`, `refit(m, newresp)`, `refitML(m)`.
3. `drop1(m)`; `anova(m)` (single model: sequential F table).

### WP-CI — confidence intervals (rank 4)
1. `confint(m, method="Wald")`.
2. `profile(m)` + `confint(m, method="profile")` (devfun2, splines).
3. `bootMer` + `confint(method="boot")` (needs WP-PRED RNG).

### WP-DIAG — diagnostics (rank 5)
1. `ranef(m, condVar=TRUE)` (core `condVar`, removed in Track A: C port).
2. `hatvalues`, `cooks.distance`, `influence`, `rstudent`, `residuals(type=
   "pearson"/"deviance")`, `rePCA`.
3. Plots (`plot`, `dotplot.ranef.mer`, `qqmath`): 👤 needs a plotting dependency.

### WP-OPT — optimizers (rank 5)
1. `optimizer="bobyqa"` (minqa's Fortran BOBYQA), `"Nelder_Mead"` (lme4's own C++),
   `nlminbwrap`, `optimx`; `allFit`.
2. `start=`, `verbose=`.

### WP-HARD — engine hardening (rank 6)
CHOLMOD error handler parity (D6 open), `LME4_ERR_RUNTIME` path, METIS RNG (D4),
large-model timing vs R, thread-safety of the trace hook.

### WP-PKG (owner deferred), WP-GLMM / WP-NLMM (phase 2, owner go-ahead)
pip build backend, wheels, BLAS discovery; `glmer` (families, PIRLS in C++,
nAGQ/AGQ, `glmerControl`), `glmer.nb`, `nlmer`, `lmList`, `allFit` for glmer.

## Wave log (orchestrator)

| wave | tracks | WPs | result |
|---|---|---|---|
| 1 | H, I, J | WP-INF, WP-FIX, WP-RE | merged (674 tests); 3 merge-only bugs fixed by orchestrator; E1 escalated |
| 2 | K, L, M (+N started) | WP-DATA, WP-PRED, WP-CMP | merged (1028 tests); rate-limit outage survived (supervisor now unbounded); 2 merge-only fixes (`_column`, update() keeping K's args) + integration test vs R; E2, E3 escalated |
| 3 | N, O, P, Q, R | WP-DIAG, WP-CI, WP-OPT, follow-ups, WP-HARD | N, P, Q merged (1234 tests); ~4.5 h rate-limit window survived by the unbounded supervisor; C API v6 (N and P both bumped to 5); P's getStart kept over Q's duplicate; O, R running |
| 3b | O, R, S (+allFit nlminbwrap) | WP-CI, WP-HARD, WP-OPT | merged (1393 tests); D4 METIS claim corrected by R; found: refitML/profile on weighted fits raises -> Track T |
| 4 | T | combination matrix (19 fit configs x 18 post-fit functions) | merged (1700 tests + 32 slow); 322/322 cells equal R, 80 failed before T's fixes |
| 5 | U | leftovers (se.fit, WP-INF rest, trace hook, CHOLMOD handler analysis) | merged; E5 escalated; autonomous backlog drained |
| 6 | V + owner decisions | E1–E5 | merged (1860 tests, 7 C); E1 core fix + upstream issue, E2 0-based subset, E3 keep, E4 tripwire, E5 handler; Makefile header-dependency bug fixed |
| 7 | W (DeepSeek-V4.1-Flash, idealab) | build: Makefile -> build.zig (Zig 0.17.1) | merged; baseline-CPU (native fails bitwise: control); header tracking bug in Zig's batched addCSourceFiles found by strace, fixed per file; 0 FMA/AVX, 38 exports, 1860 + 7 C |
| 8 | X (Opus -> DeepSeek handoff) | WP-PKG | merged; wheel + sdist pass full suite installed (orchestrator re-ran in scrubbed env); E6 option A (measured tolerances, BLAS-dependent tests only) |
| 9 | Y1 (DeepSeek) + orchestrator review | WP-GLMM core | merged; plogis port bug found via PIRLS replay and fixed (bitwise, both families); nmath bitwise test added by orchestrator (4487 values); 8 C tests, 1867 pytest |
| 10 | Y2 (DeepSeek, 21 rate-limit retries) | WP-GLMM driver | merged; glmer() bitwise vs R (cbpp nAGQ 0/1/2, poisson + offset + weights); orchestrator cross-checked a case outside the fixtures (Nelder_Mead first stage): 0 ulps |
| 11 | Y3 (DeepSeek; one gateway content_filter kill, resumed) | WP-GLMM post-fit | merged; summary/print, accessors, predict, simulate (rbinom/rpois/rgamma/rnorm) bitwise vs R; orchestrator replaced a 1e-4 Gamma tolerance by the real fix (core wrss, C API v9): 0 ulps |
| 12 | Y4 (Claude Opus; DeepSeek key returned 403) | WP-GLMM glmer.nb | merged; glmer.nb + MASS theta.ml + optimize() + rnbinom bitwise vs R; orchestrator cross-check outside fixtures (grouseticks, (1|LOCATION)): 0 ulps |
| 13 | Z1 (Claude) | GLMM inference | merged; profile/confint(profile, boot)/bootMer/refit(newresp) for glmer + glmer.nb bitwise vs R; E7 (Lambdat copy, upstream draft); orchestrator cross-check intercept-only cbpp confint(profile): 0 ulps |
| 14 | Z3 (Claude) | Plots (D34) | merged; *_data for 11 lattice/ggplot methods bitwise vs R draw-time calls (incl. profile splines); 5 tier-1 matplotlib renderers, optional, tested by data; splom.thpr, lmList plots deferred |
| 15 | Z2 (Claude) | Helpers | merged; lmList, isNested, getData, fortify, as.data.frame(VarCorr), formula tools, glFormula, mkVarCorr, getL, GQN/GQdk (table shipped, E8), Cv/Sv/Vv conversions, getReCovs bitwise vs R; E9 wheel tolerances; GQdk(4,6) from installed wheel = R |
| 16 | M1 (Claude) | Upstream 2.0-6 -> 2.1-0 | merged; oracle lme4 2.1-0 (main conda lib; 2.0-6 kept at ~/.local/R-lme4-2.0-6); 1535 fixtures moved, 246 failing tests ported back to bitwise (C API v10); debug/safe/fast bitwise; orchestrator cross-check vs live 2.1-0 (poisson (1|LOCATION), Gamma-log): 0 ulps |
| 17 | N1 (Claude) | nlmer fit | merged; callback C API (v11), nlsResp/nlmerLaplace, nlmer()/nlformula/nlmerControl, 10 selfStart models + Python callables (D39) bitwise vs R 2.1-0; orchestrator cross-check SSgompertz/DNase (10000 NM evals): 0 ulps; callback exception propagates |
| 18 | N2 (Claude) | nlmer post-fit | merged; summary/print text, accessors, Hessian vcov, Wald confint, anova, update, plot data on nlmer fits bitwise vs R 2.1-0; R's unimplemented features raise R's message; orchestrator cross-check SSmicmen/Duromycin (vcov 0 ulps, print text = R's modulo documented H6 Data: line) |
| 19 | P1 (Claude) | Leftovers | merged; splom.thpr, lmList plots, ranef/coef 3+ terms, re-audit of earlier deviations vs R 2.1-0 (predict(newdata) via R stats linkinv, id labels, panel errors), GQN build-time attempt documented; E10 open (closure links) |
| 20 | Q1 (Claude) | E10 + E11 | merged; family/link callbacks (C API v12): cloglog/sqrt/1/mu^2 fit bitwise vs R 2.1-0 (traces, fits, summary text); R's error taxonomy restored (RcppStopped / invalid_argument / retryable runtime_error) so fatal core errors propagate as Python RuntimeError with R's text; orchestrator cross-check cbpp cloglog: 0 ulps |
