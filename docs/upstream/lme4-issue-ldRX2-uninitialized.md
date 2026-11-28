# Upstream issue (ready to file at https://github.com/lme4/lme4/issues)

**Title:** `merPredD::d_ldRX2` is read uninitialized when the model has no fixed effects (`REMLcrit()` can return garbage, e.g. `-8.4e+298`)

---

### Summary

For a model without fixed effects (`p = ncol(X) = 0`, e.g. `y ~ 0 + (1 | g)`),
`merPredD::d_ldRX2` is never assigned, but it is read afterwards: it is copied into
`m@devcomp$cmp[["ldRX2"]]` and used by `REMLcrit()` (and therefore
`logLik(m, REML = TRUE)` / `deviance(m, REML = TRUE)` on such fits). Reading an
uninitialized `double` is undefined behaviour in C++; in practice the value is
whatever was left in that heap slot, so it changes from fit to fit within a session.
The deviance and the fit itself are not affected (the ML criterion does not use
`ldRX2`, and `REMLpass = p = 0`).

### Reproducible example

```r
library(lme4)
f <- function() lmer(Reaction ~ 0 + (1 | Subject), sleepstudy, REML = FALSE)
for (i in 1:4) {
  m <- f()
  junk <- lapply(1:20, function(j) rnorm(1e4))   # disturb the heap a little
  cat(sprintf("fit %d: ldRX2 = %-24.17g REMLcrit = %-22.17g deviance = %.17g\n", i,
              m@devcomp$cmp[["ldRX2"]], REMLcrit(m), deviance(m)))
}
```

Output (R 4.5.3, lme4 2.0-6, Matrix 1.7-5, x86_64 Linux, conda build):

```
fit 1: ldRX2 = -8.3711610560127231e+298 REMLcrit = -8.3711610560127231e+298 deviance = 1985.6796909429975
fit 2: ldRX2 = 5.1828614596109839e-310  REMLcrit = 1985.6796909429975     deviance = 1985.6796909429975
fit 3: ldRX2 = 5.1828614596109839e-310  REMLcrit = 1985.6796909429975     deviance = 1985.6796909429975
fit 4: ldRX2 = 2.1054176988483561e-314  REMLcrit = 1985.6796909429975     deviance = 1985.6796909429975
```

The same model, refitted, gives a different `ldRX2` each time; when the leftover
bytes are large (fit 1) `REMLcrit()` is meaningless. In fresh R processes the value
is reproducible (e.g. `4.5767201975719711e-246`, raw bytes `0d000002000000ff`), as
expected from an unchanged heap layout.

### Cause

`src/predModule.h` (2.0-6 line 39; unchanged on current master, 2.1-1):

```cpp
Scalar        d_CcNumer, d_ldL2, d_ldRX2;
```

None of the three is in the constructor's initializer list. `d_ldRX2`'s only
assignment is in `merPredD::updateDecomp`, inside `if (d_p > 0) { ... }`
(`src/predModule.cpp` 2.0-6 lines 308 and 322; master line 297), so for `p = 0` it is
never written. (`d_ldL2` and `d_CcNumer` are always written before being read in the
normal flow, but are also indeterminate until then.)

### Expected

`0`: the log-determinant of the empty (0 x 0) `RX` is the empty sum. With that value
`REMLcrit()` of a `p = 0` fit equals its ML deviance, which is what the REML criterion
with `p = 0` is.

### Proposed fix

Default member initializers (C++11; lme4 already requires C++11 or later):

```diff
--- a/src/predModule.h
+++ b/src/predModule.h
@@
-        Scalar        d_CcNumer, d_ldL2, d_ldRX2;
+        Scalar        d_CcNumer = 0., d_ldL2 = 0., d_ldRX2 = 0.;
```

This also makes the other two scalars defined from construction on. (Alternatives:
add `d_ldRX2(0.)` to the constructor's initializer list, or set `d_ldRX2 = 0.` in an
`else` branch of `if (d_p > 0)` in `updateDecomp`.)

A memory checker (valgrind memcheck, or an MSan build) on the example above should
report the uninitialized read in `merPredDldRX2` / `devcomp` construction.

### Context

Found while porting lme4 2.0-6 to Python (bit-for-bit comparison against R). Our
port applies the patch above; with it, every other quantity of this fit (devfun
calls, theta, sigma, logLik) remains identical to R's.
