# Draft upstream issue (lme4 2.0-6): profile()/confint() of a glmerMod overwrite the fit's Lambdat

**Summary.** After `profile(m)` (hence `confint(m)`, default method "profile") or
`getME(m, "devfun")` + a call, on a **glmer** fit, the fitted object is silently
modified: its live `pp$Lambdat` holds the last theta the profile evaluated, so later
accessors (`ranef`, `predict`, `bootMer(use.u = TRUE)`, ...) return wrong results.
The `@theta` slot is unchanged, so the object is internally inconsistent.

**Reproducible example** (R 4.5.3, lme4 2.0-6):

```r
library(lme4)
m <- glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), cbpp, binomial)
ranef(m)$herd[1:3, 1]               # 0.5896294 -0.2990933 0.4058658
invisible(profile(m, which = "theta_"))
ranef(m)$herd[1:3, 1]               # 0 0 0
getME(m, "theta")                   # 0.6420699 (slot unchanged)
getME(m, "Lambdat")@x[1]            # 0  (last theta of the profile)
```

**Cause.** `devfun2()`'s GLMM branch calls `getME(fm, "devfun")` (R/lmer.R:2147),
which calls `mkGlmerDevfun(..., reTrms = getME(object, c("Zt", "theta", "Lambdat", ...)))`.
`getME(object, "Lambdat")` returns the fit's own `pp$Lambdat` (not a copy);
`merPredD$new` maps its `@x`, and every `setTheta` of the profile writes into it.

**Suggested fix.** Copy `Lambdat` (e.g. `Lambdat = Matrix::copy(...)`/`+0`) before
building the new merPredD in `getME(., "devfun")`/`devfun2`, or restore `theta` on exit.

Found while porting lme4 to Python (lme4python, Track Z1); evidence generator:
`tools/gen_fixture_glmm_inference.R` in that project.
