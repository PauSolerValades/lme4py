# ESCALATION I — models with no fixed effects (`y ~ 0 + (1|g)`, p = 0)

## Question

R fits `lmer(Reaction ~ 0 + (1|Subject), sleepstudy)` (X is 180 x 0). Our port can
do the same, bit for bit, except for one value that is **uninitialized memory in
R's own lme4**: `merPredD::d_ldRX2`. How should we handle p = 0?

## Why a human is needed

The fix is a change to the C++ core's logic (or a deliberate deviation from R in
the glue), and R's value cannot be matched: it is whatever was in memory.

- lme4 2.0-6 `src/predModule.cpp` (our `src/core/predModule.cpp:256-272`):
  `d_ldRX2` is only assigned inside `if (d_p > 0)` in `updateDecomp`, and the
  constructor never initializes it (`predModule.h:46`).
- R shows the garbage: `m@devcomp$cmp["ldRX2"]` = `5.4113379383530795e-312`
  (REML fit) and `5.1819669102466292e-310` (ML fit) in two runs of the same R
  session (R 4.5.3, lme4 2.0-6).
- In our port the same field held `7.27e-292` in one run and a value whose bytes
  are the ASCII text `edArrays` in another, so `REMLcrit(m)` / `devCrit(m, TRUE)`
  / `devcomp.cmp["ldRX2"]` are garbage, sometimes huge.

## What is unaffected (evidence)

With p = 0, `REMLpass = p = 0`, so even a "REML" fit is an ML fit in the C++
(`isREML(m)` is FALSE in R too), and the ML deviance does not read `ldRX2`.
`tests/test_fixed_formula.py::test_no_fixed_effects_ml_fit_matches_R_when_allowed`
(bypassing our guard) shows the devfun-call trace (52 calls), theta, sigma and
logLik equal R's genuine `lmer()` bitwise (fixture `tests/fixtures/fixed/no_fixed/`,
generator `tools/gen_fixture_fixed.R`). R's REML criterion for that fit is
`1985.6796909429975` = ML deviance + tiny garbage.

## Options

1. **Keep raising `NotImplementedError` for p = 0** (current state). Safe; loses a
   shape R supports (rarely used: random-effects-only models with no intercept).
2. **Initialize `d_ldRX2 = 0` in the C++ core** (constructor, or `else` branch of
   `if (d_p > 0)`): log(det(0 x 0)) = 0 mathematically; equals R to the bit
   whenever R's garbage is below half an ulp of the other terms (both observed
   R values are ~1e-310). Deviates from upstream source (one line), C-core change.
3. **Set `ldRX2 = 0` in the Python glue** (`driver.mkMerMod`, when p = 0) and
   leave the core as is; same results as 2 for users; the C getter still returns
   garbage.

## Recommendation

Option 2 (it is the mathematically right value, removes undefined behaviour from
the core, and matches R whenever R is not itself reading large garbage); then
lift the guard in `rformula.model_matrix` (return `np.zeros((n, 0))`), add
`no_fixed` back to the generic cases in `tests/test_fixed_formula.py`, and report
the bug upstream.
