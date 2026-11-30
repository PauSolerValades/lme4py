# ESCALATION Z1 — R's profile()/confint() of a GLMM overwrite the fit's Lambdat

## Question

After `profile(m)` (and so after `confint(m)`, whose default method is "profile") or
`getME(m, "devfun")` on a **glmer** fit, R's `m` is silently changed: its live
`Lambdat` holds the last theta the profile tried. Should lme4python reproduce that?

## Why a human is needed

The R-faithful choice reproduces an lme4 bug that corrupts what users read next; the
safe choice deviates from R. Two accepted decisions point in different directions:
D9 ("Buffers are copied, unlike R": lFormula's Lambdat aliasing not reproduced) and
U5 (`getME(m, "devfun")` of an lmer fit runs on the fit's live C objects "exactly as
in R"). Neither covers this case; it changes user-visible results.

## Mechanism (lme4 2.0-6)

`devfun2()`'s GLMM branch calls `getME(fm, "devfun")` (lmer.R:2147), which calls
`mkGlmerDevfun(..., reTrms = getME(object, c("Zt", "theta", "Lambdat", ...)))`.
`getME(object, "Lambdat")` is the fit's own `pp$Lambdat` (an R object, not copied);
`merPredD$new` maps its `@x` and every `setTheta` of the profile writes into it. The
fit's `@theta` slot is untouched, but everything reading the live `pp` changes.

## Options

- **A. Keep the copy (current, consistent with D9).** `m` is unchanged after
  profile/confint/getME(devfun); `ranef(m)` etc. stay correct. Deviation from R only
  in *later* calls on the same object (all profile/confint/bootMer values are R's).
  Fixtures are generated in an order that avoids R's side effect (profiles last).
- **B. Reproduce R.** Build the GLMM devfun's merPredD on the fit's Lambdat buffer, so
  the fit's C object sees the writes, as R. Bitwise with R in every call sequence,
  but `ranef(m)` after `confint(m)` returns zeros (as R does).
- **C. A + warning.** As A, plus a one-time note that R would have changed `m`.

## Recommendation

**A** (implemented). The values R returns from profile/confint are reproduced bitwise;
copying the buffer only avoids a state corruption no user wants. Report upstream.

## Evidence

R 4.5.3, lme4 2.0-6 (`cbpp`, `cbind(incidence, size - incidence) ~ period + (1 | herd)`):

```
r0 <- ranef(m)$herd[1:3, 1]          # 0.5896294 -0.2990933 0.4058658
invisible(profile(m, which = "theta_"))
r1 <- ranef(m)$herd[1:3, 1]          # 0 0 0
getME(m, "theta")                    # 0.6420699 (slot, unchanged)
getME(m, "Lambdat")@x[1]             # 0 (last theta of the profile)
```

`bootMer(m, FUN, seed = 102, use.u = TRUE)` after a profile returns other replicates
in R than on a fresh fit (first fixture run of `tools/gen_fixture_glmm_inference.R`;
the generator now runs profiles last). `getME(m, "devfun")` then `d(1.1 * par)` leaves
`Lambdat@x` = 1.1 * theta (generator: `put_devfun` runs last for the same reason).
