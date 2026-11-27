# Translation pitfalls: R → Python

Read this before porting any code. These are the mistakes that are easy to miss
and likely to repeat across this project. When a new pitfall is found, add it
here with a one-line reproduction and the correct Python behaviour.

## 1. Indexing starts at 1 in R, 0 in Python

R vectors, matrices and lists are 1-based; Python is 0-based. Every place a
loop, formula index, or column position is translated, the first element and the
last element must be checked explicitly. Off-by-one here does not crash — it
silently fits the wrong model.

**Check:** any translated index, run it on a vector and confirm first/last.

## 2. Column-major vs row-major memory order

R matrices are **column-major** in memory; numpy arrays default to row-major
(C order). The values are the same, but the raw buffer is not. Any buffer handed
to the C core (D6) must be column-major: `np.asfortranarray(X)`. Passing a C-order
buffer silently gives the core a transposed/scrambled matrix.

**Check:** pass a non-square matrix through the C interface and read it back.

## 3. `lme4` parameterises variance components as `theta`, not variances

R reports `getME(m, "theta")`: the nonzero elements (column-wise) of the
lower-triangular *relative* covariance factor `Lambda`, so `cov(b) = sigma^2 *
Lambda Lambda'`. Not variances, not standard deviations. `VarCorr(m)` reports
the latter (as sd/cor).
If Python reports raw covariance entries while the fixture is `theta`, the
comparison is meaningless even when both are internally correct.

**Check:** confirm whether the fixture quantity is `theta`, `sdcor`, or
`cov` before comparing. The current slice fixture stores `theta`.

## 4. REML vs ML are different objectives

`lmer(..., REML=FALSE)` (ML) and the default (REML) give **different** `logLik`
and slightly different variance estimates. They are not interchangeable. Both
are ported (REML is R's default). Never compare an ML fit to a REML fixture.

**Check:** the fixture file records the REML flag; the Python fit must match it.

## 5. R recycles vectors silently; Python broadcasts or errors

R will reuse a shorter vector to fill a longer one, often masking a length bug.
Python/numpy will broadcast or raise. A translation that "works" in R may hide a
length mismatch.

**Check:** assert intended lengths instead of relying on recycling.

## 6. `NA` vs `NaN` vs `None`

R's `NA` is a typed missing value with its own propagation rules; `NaN` is a
float concept. `numpy` uses `np.nan`/`None`. Whether a missing value is dropped,
propagated, or treated as a factor level changes the fit.

**Check:** decide and document how missing data is handled (see DESIGN).

## 7. Factor/contrast encoding

R encodes `factor` columns using contrasts (`contr.treatment` by default). The model matrix depends on the **levels order**, not the data order.
Building a design matrix from raw strings in Python will produce different
columns and different estimates.

**Check:** the design matrix built in Python must equal the one from R's
`model.matrix` for the same data (compare shapes and entries).

## 8. Optimiser: same objective is not the same answer

`lmer`'s default optimiser is `nloptwrap`: NLopt `NLOPT_LN_BOBYQA` with
`xtol_abs=1e-8, ftol_abs=1e-8, maxeval=1e5` (lme4 2.0-6 `R/utilities.R`), with
lower bounds on theta. Other choices (`bobyqa`, `Nelder_Mead`) exist. Reaching the same optimum does not mean the same path or the
same stopping point. If Python uses a different optimiser, agreement should be
expected only within tolerance, and convergence at the boundary must be reported,
not ignored.

**Check:** compare final objective value, not iteration counts.

## 9. `logLik` conventions and additive constants

`logLik` may or may not include normalising constants depending on the
method/path. An absolute `1e-4` tolerance is only valid if both sides use the
same convention. If a constant offset is found, document it rather than fudging
the tolerance.

**Check:** if `logLik` differs by a constant across ALL datasets, that is a
convention difference, not a numerical error — investigate before widening
tolerance.

## 10. Singular fits and tolerance

R's lme4 detects singular fits (`isSingular`, 2.0-6 `R/covariance.R`) when a
diagonal element of the relative factor (`par`) is below `getSingTol()`. Python may return a small-but-nonzero variance where R reports
effectively zero, or vice versa. A fit that R calls singular must not be graded
as a plain mismatch; detect and flag it.

**Check:** run a deliberately singular case and confirm both sides flag it.

## 11. Integer vs float division and overflow

R's `:` and arithmetic promote differently from numpy. Integer division in
Python 3 is `//`; `/` is float. Watch any translated formula involving counts.

**Check:** translate a formula with division and compare against R's result.

## 12. A library call's meaning depends on flags you did not see

The same C call can compute different things depending on object flags set
elsewhere. Found in practice (CHOLMOD, see DESIGN D4):

- `cholmod_factorize_p(A, beta=1)` factors `A + I` for a symmetric `A`, but
  `A A' + I` for an unsymmetric one (`stype == 0`). lme4 relies on the second.
- With CHOLMOD's default, the factor is LDL' (diagonal = D). lme4 sets
  `final_ll = 1` elsewhere to get LL'. Code that reads the diagonal is then
  silently wrong if the flag is lost.
- "ldetL2" means log(det(L)^2) = log det, not 0.5 * log det.

**Check:** before porting a call, find every flag/field that changes what it
computes (`stype`, `final_ll`, `is_ll`, ...). Then test it on a tiny case whose
answer you worked out by hand. Do this in both modes if both exist.

## 13. R's `factor()` level order depends on the locale; Python's sort does not

`levels(factor(c("b","A","a")))` is `a A b` under en_US, while Python's `sorted`
gives `A a b`. Level order sets the row order of `Zt` (DESIGN D9, B2).

**Check:** a test with mixed-case or punctuated labels, compared with R.

## 14. An R "copy" may be shared memory that C++ later writes

`as()` / `as.numeric()` on an object that already has that class return the same
object; lme4's C++ then writes through `Eigen::Map` (it rewrites
`lFormula()$reTrms$Lambdat`). In Python, copy explicitly before handing buffers
to the core, and keep them alive as long as the handle.

**Check:** inputs unchanged after a deviance call.

## 15. Sparse products: keep the symbolic pattern

Matrix's `%*%` stores entries that sum to exactly 0. Dropping them breaks
`updateLamtUt` ("logic error") and changes the CHOLMOD pattern. Conversely `Zt`
*does* drop exact zeros. Copy R's rule per matrix.

**Check:** a case with a cancelling entry (e.g. `Days - 0.5`); compare `nnz` with R.

## 16. A captured "initial" state may include a first evaluation

`mkLmerDevfun` calls `devfun(theta0)` once before returning, so a snapshot taken
"after construction" is post-evaluation. Find where a fixture was captured (in
the source) before treating its values as inputs.

**Check:** read the R function to its last line, not just its start.

## 17. A wrapper may call your function more often than the optimizer does

nloptr evaluates the objective twice at `x0` before NLopt starts (type check and
`is.nloptr()`); `feval` does not count them. They change the C core's state.

**Check:** count *every* call of the objective in R (`trace()`), not only `feval`.

## 18. A missing list field is `NULL`, silently

`opt$value` on a list that has `fval` is `NULL`; `deriv12` then re-evaluates
the optimum (one extra call).

**Check:** when porting `x$name`, confirm the producer sets that exact name.

## 19. `<<-` and handlers: verify the scoping in R

In `optwrap`, the warning handler's `curWarnings <<- ...` never reaches
`optinfo$warnings` (verified in R). Port the observed behaviour, not the
intended one.

**Check:** inspect the variable in R after the call before porting the assignment.

## 20. Library defaults the caller never wrote still apply

nloptr fills `xtol_rel = 1e-4`; it changes BOBYQA's *path*, not only when it stops.

**Check:** dump the options at the C boundary in R (all of them, defaults included).

## 21. Python bindings may raise where the C API returns a status

PyPI `nlopt` raises on a negative NLopt status and loses `x`; R gets `x` back
(DESIGN D10, C7).

**Check:** for every status the C library can return, know what the binding does.

## 22. An exported function can shadow a submodule of the same name

`from .lmer import lmer` in `__init__.py` makes `lme4python.lmer` the function,
hiding the module (hence `driver.py`).

**Check:** module names differ from exported function names.

## 23. A flag can be a count

lme4 passes `REML = p` (`ncol(X)`), not `TRUE`/1, to the response; the C++ uses
it as `n - REML`. Passing 1 gives a wrong criterion from the first call.

**Check:** read how the callee *uses* a "logical" argument.

## 24. Algebraically equal is not bitwise equal

`sqrt((pwrss/n) * (n/nmp))` (R) and `sqrt(pwrss/nmp)` differ in the last bit on
the singular case. Port the expression as written.

**Check:** a fixture case where rounding differs (the singular case did).

## 25. An accessor may answer a different question by fit type

`deviance()` on a REML fit returns the REML criterion (with a deprecation
warning); `logLik()` returns the REML log-likelihood.

**Check:** run each accessor on both fit types in R.

## 26. R's matrix products go through BLAS, which may fuse multiply-add

`tcrossprod(L)` for a 2x2 `L` gives `fma(t3, t3, t2*t2)` under OpenBLAS, not
`t2*t2 + t3*t3`; numpy's `@` uses its own BLAS and kernel. A single model fit
may not tell them apart.

**Check:** thousands of random small cases against R, bit for bit (D11).

## 27. `x[lower.tri(x, diag = TRUE)] <- v` fills column-major

`np.tril_indices` is row-major: same order for 2x2, different from 3x3 on.

**Check:** fill `1:6` into a 3x3 in both languages.

## 28. R's `mean()`/`var()`/`sum()` accumulate in long double

`mean` and `var` also do a second correction pass. `np.mean`/`np.var` give other
last bits (here: a different optimizer start).

**Check:** compare call 1 of a traced fit.

## 29. `a/b` in a grouping term means `b:a` and `a`

and `b:a`'s levels are ordered by `b` first.

**Check:** compare `levels(flist[[1]])` with R.

## 30. `rev(order(x))` is not a stable decreasing sort

Ties come out reversed.

**Check:** a tied input.

## 31. `write.csv` loses the double/integer distinction

Integral doubles are written like integers. Carry column types explicitly (Track F
records R's column classes in its fixtures).

## 32. A data-dependent guard can skip a branch in R

Pastes: `var(y) - sum(v) < 0`, so R does not use start values there.

**Check:** know which branch R took for each fixture before claiming coverage.

## 33. An R `switch()` without a matching arm falls to its default

checkConv accepts "message" for every check, but only the singular switch has a
"message" arm; for grad/hess R stops with "unknown check level".

**Check:** for every value a validator accepts, follow each `switch` using it.

## 34. Catching an exception to read a status can swallow the user's error

PyPI nlopt reports an objective exception as status -5 before re-raising; R's
`stop()` unwinds.

**Check:** an objective that raises must propagate.

## 35. A retry loop can be dead code

nloptr's MAXTIME loop never repeats with NLopt 2.11.0.

**Check:** read the library's source before trying to reproduce a branch.

## 36. R's `round()` is neither Python's `round()` nor numpy's

R >= 4.0 takes the closer of floor/ceil(x*10^d)/10^d computed in double:
`round(0.05, 1)` is 0 in R, 0.1 in Python; numpy rounds 0.15 to 0.2, R to 0.1.

**Check:** a few thousand random (x, digits) pairs against R (`rformat.fround`).

## 37. `paste(x, NULL)` keeps the separator

`paste("maximum likelihood", NULL)` is `"maximum likelihood "`: R's ML title has
a trailing space, so print shows two spaces before `['lmerMod']`.

**Check:** compare printed text byte for byte, including spaces.

## 38. `format()` of a matrix formats all its entries together

printCoefmat formats Estimate and Std. Error as one matrix (shared width and
decimals), and `max(1L, digits - digmin)` takes the max over a length-2 vector.

**Check:** a fit whose estimates and standard errors differ in magnitude (cake).

## 39. R's number formatting is its own algorithm

`format`/`print` choose significant digits with x87 long-double scaling, drop
trailing zeros per value, then use one width and one decimal count for the
vector, and pick fixed vs scientific by width. `%g` or `f"{x:.4g}"` differ.

**Check:** hundreds of random vectors with several `digits`/`nsmall` vs R.

## 40. A tracer can normalise what it records

The R fixture's `rho$pp$theta + 0` turns `-0` into `+0`; R's core saw `-0`.

**Check:** know what the recorder does to a value before comparing bits.

## 41. `~ 0 + x + f` gives `f` every level

Without an intercept the first *factor* is coded fully, even after numeric terms.

**Check:** `colnames(model.matrix(~ 0 + x + f))` in R.

## 42. `make.unique` reserves existing names first

`make.unique(c("a","a","a.1","a"))` is `a a.2 a.1 a.3`.

**Check:** a vector that already contains `a.1`.

## 43. deparse() is the column name of a transform

Spaces around `+ - *`, none around `/ ^`; numbers 15 significant digits,
scientific only if narrower (`1e+05` but `123456`).

**Check:** `deparse(str2lang(s))` for each spelling users may type.

## 44. A parameter round trip is not the identity in bits

lme4's VarCorr reads `getLambda(setTheta(theta))`: theta -> par -> theta.

**Check:** port both directions and compare the round trip with R.

## 45. Specials and `||`: R's expansion order decides

`diag(x || g)` is fitted as two `us` terms (the `||` is split before the special
is seen).

**Check:** `sapply(lFormula(...)$reTrms$reCovs, class)` in R.

## 46. R's LINPACK QR depends on the BLAS

`qr()`/`qr.qy` call `dnrm2`/`ddot`;
numpy's norm/dot give other last bits of `poly()` and `contr.poly`.

**Check:** a numpy-BLAS control on a `poly` case must fail.

## 47. Term labels drop the `L`

`I(x * 2L)` names the column `I(x * 2)`
(deparse1line), while the model frame calls it `I(x * 2L)`.

## 48. Every `|` is an lme4 bar

, even inside `I()`; R then stops. A port of
`nobars` alone silently drops such a term.

## 49. A term's variable order is the formula's order of first appearance

(response included), not the order written in the term: `y ~ b:a + a`
labels `b:a`, `y ~ a + a:b + b:a` has the one term `a:b`. 
**Check:** `terms()`
labels vs R (`tests/fixtures/fixed/terms.txt`).

## 50. A factor in an interaction is coded by indicators when its margin is absent

(`recipe:temp` -> 3 columns), and without an intercept the first
factor gets all its levels (`contrasts = FALSE` is the identity, also for
ordered factors). 
**Check:** column names vs R's `model.matrix`.

## 51. Uninitialized memory in the oracle

lme4's `ldRX2` for p = 0 is garbage
in R too; never fixture it as a target.
