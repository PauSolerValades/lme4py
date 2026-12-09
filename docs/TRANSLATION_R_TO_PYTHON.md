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

## 52. model.frame evaluates variables before `subset`

`scale(x)`/`poly(x)` in a formula use every row of data, also the rows
`subset=` then removes; subsetting the data first gives another X.
**Check:** `subset_scale` fixture (X row 16 = (Days - mean(all))/sd(all)).

## 53. A missing value in a comparison is NA, not FALSE

`NaN > 2` is False in numpy; R's NA in a subset inserts an all-NA row, in a
formula variable it drops the row. Never let numpy's comparison decide.

## 54. An accessor's NA padding can reach a criterion

`devCrit` sums `log(weights(m))`; under na.exclude `weights()` pads NA, so R's
`logLik(m, REML = !isREML(m))` is NA. Port the accessor chain, not the formula.

## 55. A `switch()` without a default is a silent no-op

`check.nobs.vs.nlev = "message"` passes `checkCtrlLevels` and then does nothing;
sibling checks with a default arm stop with "unknown check level".
**Check:** each accepted level through each switch, in R.

## 56. `X %*% beta` is BLAS dgemv, not a column-by-column sum

R's matprod sends a matrix times a vector to dgemv (OpenBLAS kernel); summing
`X[, j] * beta[j]` column by column differs in the last bit for most rows when p >= 3.

**Check:** random X (p = 2..6) against R's `X %*% b` (`predict/matprod/`).

## 57. New factor levels go after the old ones, not into sorted order

predict/simulate with newdata: R's xlev is the fit's levels followed by unseen
levels in order of appearance; it decides which random draw a new level gets.

**Check:** `simulate(newdata=)` with a new level that sorts before old ones.

## 58. mkReTrms orders terms by levels present in *newdata*

So the term order (and which factor's new levels R reports first) can differ
from the fit's.

**Check:** a newdata where a small factor has the most present levels.

## 59. A `character` column is not a factor to `model.frame`

R keeps it character, so predict(newdata=) does not apply the fit's levels to it.
Our str columns are factors (R's behaviour for factor columns).

## 60. `rnorm()` uses two uniforms per draw

Inversion: `u = (int)(2^27 * unif_rand()) + unif_rand(); qnorm(u / 2^27)`; and
`set.seed(s)` runs 50 LCG steps before filling the 625-word state (mti = 624).

**Check:** `.Random.seed` and `rnorm(700)` for many seeds vs R.

## 61. `A*B**2` in Fortran is `A*(B*B)`

Porting `x**2` as `x*x` must keep the grouping: `HALF*PQ(K)*W(K)**2` is
`(HALF*PQ(K))*(W(K)*W(K))`; `half*pq*w*w` differs in the last bit and changes
BOBYQA's path after a few steps.
**Check:** grep the Fortran for `*X**2` and compare against a gfortran build.

## 62. CPython's `math.lgamma` is not C's `lgamma`

CPython has its own implementation; R's nmath (stirlerr) calls glibc's. Call libm
through ctypes when the C you port calls a libm function CPython re-implements.
**Check:** a control with `math.lgamma` must fail (test_compare_pchisq.py).

## 63. A wrapper evaluates the objective outside the optimizer

minqa's R `bobyqa` calls `fn(par)` before (type check) and `rval()` calls it after
(that is `fval`); `feval` counts neither.
**Check:** trace every call, not `feval`.

## 64. Two orderings of the same random terms

mkReTrms orders terms by `rev(order(nl))` (ties reversed), mmList by
`order(nl, decreasing = TRUE)` (ties kept): `getME(m, "p_i")` names are not in
`cnms` order.

## 65. lmer's call holds the expanded formula

`(x || g)` is printed (summary, print, anova, formula(m)) as
`((1 | g) + (0 + x | g))`; deparse breaks lines past 60 chars and
`cat(fill = TRUE)` wraps at 80 leaving the separator before the newline.

## 66. R's NA_real_ is a NaN with a payload

Bytes differ from numpy's nan: compare NA positions with `isnan`, the rest by bits.

## 67. One ulp of input can round away

A 1-ulp change of one response value left a whole refit trace bitwise unchanged;
a control needs a perturbation the output can see.

## 68. format(): NA widens a column to 2, NaN to 3

`format(c(NA, 1, 2))` is `"NA" " 1" " 2"`: format with NA width 2 when the value
is R's NA, not "NaN".

## 69. The same R function can take two numerical paths

`ranef(condVar = TRUE)` uses C++ for one term per factor and Matrix sparse
algebra for several; the two sum in different orders.

**Check:** a fixture for each branch (`any(lengths(rp$terms) > 1)`).

## 70. A sparse solver's result depends on how many right-hand sides it gets

CHOLMOD solves 4 columns per kernel call, and the 4-column L' kernel has no
3-column chains: a column solved alone differs by an ulp from the same column in a
block of 4. Keep R's blocking (aligned to R's column index).

**Check:** solve each column alone; it must differ from R somewhere.

## 71. `solve(<matrix>, <Matrix>)` is a general LU solve

Matrix coerces a triangular base matrix to a general dgeMatrix (dgetrf + dgetrs +
an rcond check), not a triangular solve.

**Check:** read the S4 method R dispatches to (`selectMethod("solve", ...)`).

## 72. An option can be accepted and do nothing

lme4's Nelder_Mead takes `FtolAbs`, `FtolRel`, `XtolRel`, but the C++ never
tests f-convergence and R never sets xtol_rel (and `setFtol_abs` sets ftol_rel).
**Check:** a control run with the option changed: if the trace is unchanged,
the option is inert — record it, do not "fix" it.

## 73. C/C++ console output bypasses `sys.stdout`

`std::cout` writes to fd 1; Python's `sys.stdout` has its own buffer and may be
redirected. Flush `sys.stdout` before calling C that prints, and capture fd 1 in
tests.
**Check:** compare the whole console text with R's `capture.output()`.

## 74. `warning()` returns its message

`cmsg <- warning(sprintf(...))` sets `cmsg` to the text (Nelder_Mead's
max-evaluations message).

## 75. A wrapper's defaults may apply only on one path

optwrap's bobyqa `rhobeg = 2e-4, rhoend = 2e-7` are set only with `adj = TRUE`
(glmer/nlmer); lmer runs minqa's own defaults.
**Check:** read the condition around a default before porting it as "the" default.

## 76. `strwrap()` + `cat(sep = "")` drops the space at each break

print.allFit shows `NELDERMEAD,nloptwrap` for `NELDERMEAD, nloptwrap`.

## 77. One NA switches R's whole matrix product to a plain double loop

`X %*% beta` with any NaN/Inf in X or beta goes to `simple_matprod` (double
accumulator, every row), not BLAS dgemv and not long double.
**Check:** a newdata with one NA row and many others (`pred_cake_matprod`).

## 78. update() replaces the call's arguments

influence.merMod refits with `update(model, subset = ..., control = ...)`: the
model's own subset and control are dropped, not combined.

## 79. A Python-only warning must stay out of R-visible state

Our extra nloptr warning (C3) landed in `optinfo$warnings`, turning influence's
`converged` FALSE and the printed warning count non-zero.
**Check:** compare every field R derives from optinfo, not just the fit.

## 80. NA in a newdata factor column becomes a level

predict's get.orig.levs appends `unique(as.character(x))`, NA included, and
model.frame's `factor(, exclude = NULL)` keeps it: X gains a column and R stops
("non-conformable arguments"). A numeric NA just gives an NA prediction.

## 81. `t(vapply(..., numeric(1)))` is a row, not a column

dfbetas.influence.merMod fails for p = 1 in R itself.

## 82. A multithreaded BLAS changes the bits with its thread count

Supernodal CHOLMOD calls dsyrk/dgemm/dtrsm/dpotrf; OpenBLAS's results differ
between 1, 4 and 128 threads, in R too (InstEval: theta differs, 1 vs 128).
**Check:** pin `OPENBLAS_NUM_THREADS` when generating a fixture and when testing.

## 83. `round()` makes -0, CSV drops it, `identical()` hides it

`round(-0.3)` is `-0`; `write.csv` writes `0`; `identical(-0, 0)` is TRUE.
**Check:** `identical(x, back, num.eq = FALSE)` for a bitwise round trip.

## 84. A comment saying "uses R's RNG" may describe dead code

METIS's only R-RNG call site (`gk_RandomPermute`) is never called.
**Check:** find call sites in the built object (`objdump -dr` relocations), then
test behaviour (advance the RNG between two calls).

## 85. lme4 errors can come from building `pp`, not from devfun

A rank-deficient X kept with `check.rankX = "ignore"` fails in
`merPredD$initializePtr` (updateDecomp), before any devfun call.
**Check:** the R call stack at the error (`withCallingHandlers` + `sys.calls()`).

## 86. Compiled Fortran may not mean what the source says when arguments alias

gfortran assumes dummy arguments do not alias. PORT calls `DL7TVM(N, X, L, X)`;
R's binary stores `X(I) = 0` before loading `Y(I)`, so R computes zeros, not L'x.
**Check:** for every call passing the same array twice, read the disassembly
(`objdump -d stats.so`) or call R's compiled routine through ctypes.

## 87. The oracle can read uninitialised memory and still decide the result

PORT's DD7DGB stores an unset local into `V(NREDUC)`; in R it is a heap pointer
(a positive subnormal, different in every process) and it decides the
convergence code. Reproduce the class R shows, record it, never fixture its bits.
**Check:** a value that changes between two R runs of the same call.

## 88. `x + 0` in a recorder turns -0 into +0

Record copies by subsetting (`x[seq_along(x)]`), not arithmetic (see 40).

## 89. A profile's step size is a quantile

profile() steps by sqrt(qchisq(1 - alphamax, nptot))/8; every profile point
depends on qchisq's last bit. Port nmath's qgamma, not an approximation.

## 90. unique() on a numeric matrix compares 15-digit strings

duplicated.matrix pastes rows with as.character (15 significant digits); rows
equal to 15 digits are duplicates even if their bits differ.

## 91. A fallback branch can be on the main path

lme4's semichol (chol, else eigen + LINPACK qr) looks like an edge case, but
BOBYQA evaluates correlations at their bound +/-1, so every (x|g) profile uses it.
**Check:** count how often a "rare" branch runs on a real fit before skipping it.

## 92. A field read in a closure may be a stale copy

profile's variance rows report `pp$beta(1)` of devfun2's outer pp copy, never
updated (each deviance call copies pp afresh): the fixed effects are constant
there. Port which object is read, not what it should be.

## 93. Warnings your numerics raise are not R's

numpy warns on 0/0 where R returns NaN silently; code that records warnings
(bootMer's factory) then reports a warning R never gave. Silence at the source.

## 94. A setter can update a field and leave its sibling

`lmResp::setWeights` sets weights, sqrtrwt and ldW but not sqrtXwt; R's fixed-effect
profile of a weighted fit therefore runs with unit X weights.
**Check:** list every field the C++ setter writes; a control with the "natural"
value must fail.

## 95. An NA in a logical subset inserts a row

`d[c(TRUE, NA), ]` has an all-NA row named "NA" ("NA.1", ...); na.omit drops it but
records it in na.action, so na.exclude pads an extra NA and refit's `newresp[-na.act]`
counts it.
**Check:** `names(attr(model.frame(..., subset = x > 0), "na.action"))` with NA x.

## 96. An attribute of a list travels with its first element

`refit(m, simulate(m))` copies the data.frame's na.action onto the response; a padded
(na.exclude) simulation is then not re-dropped and R stops; `simulate(m)[[1]]` works.
**Check:** call the function with the object the idiom passes, not its column.

## 97. Warning suppression is per call site

R's cs getTheta wraps its sqrt in suppressWarnings, ar1's does not ("NaNs produced"):
silencing numpy everywhere hides an R warning, not silencing it adds one.
**Check:** compare the warnings of each cell with R's, in order.

## 98. An R summary method can stop where the fit works

summary(allFit) of a diag() fit fails in R (dimnames length); the port must raise too.

## 99. Sparse kernels sum in index order; a dense loop can copy them

cholmod_ssmult/sdmult/aat and Matrix rowSums add one product at a time in ascending
index order from 0; adding the unstored (exact zero) products too keeps the bits, so a
dense loop in that order equals R — numpy's `@` (BLAS blocking) does not.
**Check:** a numpy `@` control must fail somewhere (se.fit: 9 of 10 fits).

## 100. A stored pattern decides only where NaN goes

`0 * NaN` is NaN in a dense product but absent in a sparse one (`*` of two dgCMatrix
keeps the common entries). Port the patterns where newdata can carry NA.

## 101. An R object can change class mid-function

predict's se.fit: Cmat is a dsCMatrix until `pad_Cmat` makes it a base matrix; then
tcrossprod takes another kernel and `*` returns a dense matrix.
**Check:** `class()` of every intermediate in each branch (trace() the helper).

## 102. A getter that looks live may read a slot

`getME(m, "u")` is `m@u` (frozen) while `getME(m, "b")` uses the live `pp$Lambdat`;
calling `getME(m, "devfun")` moves only the live half.

## 103. Library error handlers are part of the behaviour

R's Matrix installs a CHOLMOD error handler for lme4 (warnings/errors become R
conditions); a plain `cholmod_start` is silent and returns NULL on failure.
**Check:** a degenerate theta (sleepstudy (0, 1e20, 1e20)) in R: two warnings per call.

## 104. A recipe-less pattern rule adds no prerequisites

`$(BUILD)/src/%.o: $(HDRS)` without a recipe *cancels* an implicit rule in GNU make;
it does not make the objects depend on the headers. Header edits were silently not
rebuilt. Use explicit targets: `$(OBJ): $(HDRS)`.
**Check:** touch a header, `make -n`: the objects that include it must be listed.

## 105. `__FILE__` is part of a message

CHOLMOD's messages carry `__FILE__`, which is the path as the compiler saw it: R's
Matrix compiles from inside CHOLMOD/ (`Cholesky/t_cholmod_rowfac_worker.c`), we from
the repo root (`vendor/suitesparse/CHOLMOD/...`). Map it with `-fmacro-prefix-map`.
**Check:** `strings libsuitesparse.a | grep t_cholmod_rowfac_worker` shows R's path.

## 106. R's longjmp is not a C++ throw

`Rf_error` in a C callback jumps out of the library at once (later messages never
happen; C++ destructors are skipped). Port: record the first error in the callback,
let the library return, then throw from C++; ignore later callbacks of that call.
**Check:** force a failure in the library's allocator (SuiteSparse_config hooks) at
every allocation index: each call must fail with R's first message, none may crash.

## 107. `-fmacro-prefix-map` matches the exact spelling, including a leading `./`

Zig's build driver compiles a CHOLMOD source as `./vendor/suitesparse/CHOLMOD/...`,
so the `__FILE__` embedded in error messages is `./vendor/...`. A prefix map
keyed on `vendor/suitesparse/CHOLMOD/` (the gcc spelling) silently does nothing
under `zig clang`; pass the `./`-prefixed key too. Check with
`strings <obj> | grep <file>` and a test that compares the message to R's.
(`-ffile-prefix-map` did not remap `__FILE__` here.)

## 108. `addCSourceFiles` can silently drop a source's header deps; use
   `addCSourceFile` per file

With `addCSourceFiles(.{ .files = ... })` the
compile step recorded only some of the sources' depfiles, so editing a
header reachable only through the dropped sources compiled nothing and
exited 0. A `#error` probe (append, build, require non-zero, restore) catches
this; a comment-append or `-verbose-cc` command count can be fooled by which
files happen to rebuild. Fix: one `addCSourceFile` per source.

## 109. Same OpenBLAS version, different build, different bits

conda-forge's and scipy-openblas32's OpenBLAS 0.3.33 run the same SkylakeX kernels but
compile the scalar tail of `ddot` differently (FMA vs not): last bits differ.
Version pins are not enough; compare kernels bitwise on fixed inputs.
**Check:** ddot for n = 1..129 from both libraries, raw bytes.

## 110. A post-release build number is a snapshot

scipy-openblas32 `0.3.33.201.0` is 0.3.33 plus 201 commits, and changes dgemm/dsyrk/
dpotrf bits that `0.3.33.0.0` keeps. Pin the release build (`X.Y.Z.0.0`).

## 111. pytest's `pythonpath = .` hides the installed package

From the repo root, `import lme4python` finds `./lme4python`, not site-packages; a
"test of the wheel" there tests the source tree. Run tests from a copy with their own
config and assert `__file__` and the mapped `.so` paths.

## 112. `family(m)$linkinv` is not lme4's C++ link

`predict.merMod(type="response")` and `.simulateFun` call
`object@resp$family$linkinv` (R stats), while PIRLS/`glmFamily` uses lme4's
C++ inverse link. For binomial-logit R >= 4.x's compiled
`binomial()$linkinv` is `exp(x)/(1+exp(x))`; `plogis` is `1/(1+exp(-x))`, a
1-ulp difference on ~45% of inputs (also `m@resp$mu` uses the PIRLS value, so
the no-newdata path hides it). **Check:** `binomial()$linkinv(x)` vs
`plogis(x)` over `runif(2000,-30,30)`; use the stats family link in any
post-fit response/simulation code.

## 113. R's `NA_real_` and Python `NaN` are different bytes

Wald `confint` for a GLMM stores `NA` for the dropped sd rows
(`a2 07 00 00 00 00 f8 7f`); Python uses `NaN` (`00 00 ...`). A raw-byte
fixture comparison fails on the first such entry. **Check:** compare an
`np.isfinite` mask plus the finite values, or normalise NA before `tobytes`.

## 114. glmer.nb's `initCtrl$theta` is not a start value

Only the `is.null(th)` branch sets `mc[[1]] <- lme4::glmer`; with a theta,
`eval(mc)` re-enters glmer.nb, which fits poisson, runs theta.ml and optTheta,
then the outer call runs optTheta again. **Check:** `attr(glmer.nb(..., initCtrl =
list(theta = 2)), "nevals")` is 11, but `trace("refitNB")` counts 21 refits.

## 115. numpy's exp/log are not R's (libm)

numpy's SIMD `np.exp` differs from R's `exp` on ~4.6% of `runif(1e5, -5, 5)`,
`np.log` on ~0.15%; `math.exp`/`math.log` match. **Check:** dump `x` and
`exp(x)` from R, compare `np.exp(x)` and `[math.exp(v) for v in x]` bitwise;
use libm per element wherever R calls exp/log (link inverses, theta.ml).

## 116. optimize() calls f once more at the minimum

`optimize()` is `val <- Brent_fmin(...); list(minimum = val, objective = f(val))`.
With a stateful objective (glmer.nb's optTheta keeps `lastfit`), the result is
that extra evaluation. **Check:** count calls of `f` in `optimize(f, c(0, 1))`:
Brent's evaluations + 1.

## 117. A faithful port step can be unobservable

refit() starts PIRLS from `object@pp$copy()`; a fresh merPredD gives the same
bits on the Y4 fits (PIRLS re-converges to the same fixed point). A passing
fixture then says nothing about that step. **Check:** mutate the step; if the
fixture still passes, record it as untested instead of verified.

## 118. A getter can hand the C++ the fit's own buffer

`getME(m, "devfun")` of a glmer fit builds a new merPredD on `getME(m, "Lambdat")`
uncopied; every `setTheta` of `profile()`/`confint()` writes into the fit, and R's
`ranef(m)` is then 0. A fixture taken after a profile records the corrupted state.
**Check:** `ranef(m)` before and after `profile(m, which = "theta_")` in R.

## 119. An LDOUBLE variable makes the subtraction long double too

cov.c declares the mean `xxm` LDOUBLE, so `var()`'s `(xx[k] - xxm)` is a long double
subtraction, not a double one squared in long double: 1 ulp in boot's `norm` CI.
**Check:** `var()` on hundreds of random vectors (n = 2..40) vs R.

## 120. A rejection step can reuse an earlier draw

`rpois` (mu >= 10) Step Q tests the uniform drawn in Step S; a port passing 0 matches
R until the first rejection, then the counts (not the stream position) differ.
**Check:** `rpois` on thousands of mu in [10, 60] vs R.

## 121. A stored call must hold what the user typed, not the defaults

R's `x@call$control` is NULL when control was not given; `refit(control = <given>)`
takes another branch (the fit's optimizer control). Storing the default made every
nAGQ 0 bootstrap replicate differ by ~1e-7.
**Check:** `x@call$control` in R for a default fit; bootMer with an optimizer whose stored
control is not its default (bobyqa).

## 122. A drawing function may read limits through a unit conversion

lattice's
`current.panel.limits()` is grid's npc → native conversion: the upper end is
`lo + (hi - lo)`, not `hi`. Code computing from it (panel.thpr's spline grid) sees
that value. **Check:** record `current.panel.limits()` inside the panel, compare
with `trellis$x.limits`.

## 123. A selection can be by name in one order and applied in another

xyplot.thpr
matches `which` names against `levels(.par)` (locale-sorted) but indexes splines
kept in parameter order. **Check:** `which = "<name>"` in R vs the panel shown.

## 124. `df[, keep]` with one TRUE drops to a vector

plot.coef.mer then fails.
**Check:** a model where only one coefficient varies by level.

## 125. A plot method may exist but not be registered

`plot.allFit` and
`plot.summary.mer` are not `S3method`s in 2.0-6; `plot(x)` reaches plot.default.
**Check:** NAMESPACE, not the R/ sources.

## 126. Discrete axes sort with the locale's collation

(ggplot2, `factor()`):
`Nelder_Mead`/`bobyqa` swap between C and en_US. **Check:** generate the fixture
under `LC_COLLATE=C` (D9 B2) and keep a control with the en_US order.

## 127. A tracer must not record nested calls twice

panel.abline(a, b) draws via
panel.segments; tracing both without a depth counter records the line twice.

## 128. R's NA and NaN are different values

lmList's summary prints `NA` for a
coefficient a group lacks and `NaN` for 0/0 standard errors; one Python `nan`
loses that. Carry R's NA_real_ bit pattern (low word 1954; a signalling NaN, so
numpy warns "invalid value" on arithmetic with it: silence at the source).

## 129. C's 0.0/0.0 is a negative NaN on x86-64

nmath's `ML_NAN`, R's `0/0`,
`colMeans` of an empty column give `0xfff8...`; Python's `math.nan` is `0x7ff8...`.
**Check:** compare NaN bits, not only positions.

## 130. `x %o% y` is a matrix product

outer(, "*") is tcrossprod: each entry is
`0 + x[i]*y[j]`, so `-0` becomes `+0` (confint.lm of a zero-variance group).

## 131. `a$x <- a$y <- 0` assigns right to left

summary.lm's intercept-only branch
creates `adj.r.squared` before `r.squared`: names() order follows.

## 132. `object$slot` on an S4 list is the list element, not the slot

confint.lmList4's `object$pool` is NULL, so the per-group branch is R's default.

## 133. A wrapper can make an argument impossible

`lme4::reOnly(f, doublevert_split
= FALSE)` errors: lme4 passes it a second time.

## 134. R's deparse breaks lines by width with every argument present

Dropping an
argument R printed (data =) moves the breaks; compare the call line modulo spaces.

## 135. A method may exist for a subclass only

R has `rstandard.glmerMod` but no
merMod method (lmer: "no applicable method"), and `rstudent.glmerMod` differs from
`rstudent.merMod`.

## 136. A package's internal table may not be regenerable

lme4's `GQN` matches
SparseGrid's sparse-grid nodes exactly but not its weights' bits (Smolyak sums in
another order): ship R's numbers rather than a "same algorithm" generator.
**Check:** md5 of every number against R before replacing data by code.

## 137. `_LD(x) * x` squares in long double; `rowSums(L * L)` squares in double

R evaluates `L * L` as a double matrix first, then `rowSums` accumulates in long double.
Promoting before the multiplication rounds differently (Track M1: one cs() fallback case
off by one ulp, unnoticed under 2.0-6's fixtures). **Check:** promote the sum's terms,
never the factors, unless R's C does.

## 138. An upstream refresh changes every bit without changing any formula

lme4 2.1-0 re-forms the working factorization (`updateXwts` + `updateDecomp`) at the
accepted PIRLS mean before the Laplace approximation: no formula changed, yet every GLMM
estimate moved. **Check:** diff the sequence of calls in the core, not only expressions.

## 139. A data-dependent control can stop biting when the oracle changes

"numpy's log changes epil's estimate" and "double deviations change the norm interval"
were true for 2.0-6's numbers and false for 2.1-0's (numpy's log equals libm on every new
input). A control must fail by construction (e.g. one ulp of the quantity), or be
re-checked whenever its fixture is regenerated.

## 140. A test's lookup table may be incomplete until a fixture needs the missing entry

test_glmer's phase map had no `check_boundary` code: no glmer fixture moved a parameter
there until a 2.1-0 case did (a phase mismatch with identical par and deviance).

## 141. R's `match.arg` error quotes with curly double quotes

R 4.5: `'arg' should be one of “moment”, “old/buggy”` (dQuote), not sQuote's ‘ ’.

## 142. A from-source rebuild of the oracle needs its own control

Before blaming a new upstream version for moved fixtures, rebuild the old version the same
way (compiler, flags, LinkingTo versions) and regenerate: Track M1's gcc 15.2 rebuild of
2.0-6 reproduced every byte, so every move was the version's. Values read from
uninitialized memory (pitfall 87) are the exception.

## 143. A `.Call` argument can be the callee's own buffer

nlmer's `rho$u0 <- rho$pp$u0`
binds the vector the C++ maps and updates; `nlmerLaplace`'s `setU0(u0)` is then a copy
onto itself, so each devfun call starts from the previous call's u (a warm start).
**Check:** copy the vector in the port; the devfun trace must diverge (it does).

## 144. A setting for a "first, coarse" pass can be overwritten before the pass

nlmer
sets `tolPwrss = 0.001` for its initial evaluation, but `mkdevfun` resets it to
`control$tolPwrss` first. **Check:** read the callee for assignments to the same field.

## 145. `c(name = NULL)` drops the entry

nlmer's `devcomp$dims` has no `compDev`.
**Check:** compare `names()` of R's vectors, not only values.

## 146. A selfStart gradient is named by the actual arguments, and exists only for names

`SSlogis(age, A, B, C)` has gradient columns `A B C`; `SSlogis(age, Asym, xmid, 2*scal)`
has no gradient (nlmer then stops). **Check:** `colnames(attr(f(...), "gradient"))`.

## 147. One ulp of input can vanish for a few calls

A 1-ulp start perturbation first shows
at nlmer's 3rd devfun call (PRSS converges to the same point twice). Controls must ask
"does some call differ", not "does call 0 differ".

## 148. `trace()` on a function twice replaces the first tracer

Put both positions in one
`trace(at = c(i, j))` and tell them apart with a frame-local flag.

## 149. printf output to a pipe is block-buffered

R's Rprintf is visible at once; a port's
printf captured on fd 1 lost its tail until flushed per line.

## 150. Two accessors can read different states of the same fit

R's `ranef()` uses `object@pp$b(1)` while `getME(m, "b")` and `object@u` hold the
`fac = 0` state. They agree when the last PRSS step is zero (lmer, glmer) and differ for
nlmer (1e-7 relative). Read each accessor's source; do not reuse a stored `b`.

## 151. A summary method can call the same helper twice, and warn twice

`summary.merMod` calls `vcov()` for the standard errors and again for `$vcov`; each
call gives the Hessian fallback warning. Count R's warnings, not distinct ones.

## 152. A Matrix object's slot is not its `as.matrix()`

`as(V, "corMatrix")` computes both triangles of `@x` (`x/sd/rep(sd, each = n)`);
`as.matrix()` of the symmetric result copies one triangle. Record the representation
the Python object claims to hold (here `@x`), not a conversion of it.

## 153. R's error text can depend on how the call was built

`do.call(nlmer, list(<formula object>, Orange))` stores a formula object in `m@call`;
methods that re-evaluate the call (predict(newdata), simulate, bootMer) then fail with
"the condition has length > 1" instead of the error a user who typed the call sees.
Build oracle calls as a user types them (formula as language, data as a symbol).

## 154. A generator you did not touch may no longer run

A one-line edit (the oracle pin) turned `library(lattice)` into part of a comment in
gen_fixture_plots.R; its fixtures were still in git, so nothing noticed. Run a
generator before adding to it, and check that the old fixtures come back byte for byte.

## 155. `paste(1e-4)` is "1e-04"

R formats 1e-4 as `1e-04` in paste()/warning() (15 significant digits, fixed vs
scientific by width); a hand-written Python message with "0.0001" is not R's text.

## 156. `x[c(TRUE, NA)]` keeps an NA element

plot.merMod's `x[ids]` with NA ids (na.exclude
residuals) adds NA points and NA labels; dropping NA ids loses R's entries.
**Check:** an na.exclude fit with `id =`, compare the text call's length.

## 157. lattice does not stop on a panel error

`if (any(<NA>))` inside a panel is caught
by `panel.error`: the message is drawn, the panel's later calls vanish, `print()`
succeeds. **Check:** trace `panel.error` when recording drawing calls.

## 158. A stats family's link inverse clamps

logit at ±30, probit/cauchit at
`-qnorm(eps)`/`-qcauchy(eps)`, log at `pmax(., eps)`. **Check:** predict(newdata,
type = "response") with eta beyond ±40.

## 159. `residuals.glm` is 0 when there are no residual degrees of freedom

**Check:** a
saturated per-group glm in lmList.

## 160. nlme's lmList fitted/residuals are in group blocks (origOrder), labels in row
     order

**Check:** plot an lmList fitted to reversed rows.

## 161. A numeric conditioning variable is a shingle

Strips are `{ v }`, panels the
sorted unique values. **Check:** `plot(m, form | <numeric>)`.

## 162. A "needs the C version" note can be wrong

R 4.5.3's `seq.int(a, b, length.out)`
gives seq.default's bits. **Check:** random inputs vs R before porting a variant.

Update for pitfall 136 (GQN): SparseGrid reproduces lme4's nodes but not its raw per-node
weight sums either (finding 6), so no normalization order can fix it.

## 163. An R error is not a C++ exception

`Rcpp::stop` throws `Rcpp::exception` (a
`std::exception`, not a `std::runtime_error`), and an error inside an R closure longjmps past
every C++ `catch`. Porting either as `std::runtime_error` lets lme4's `profilePhi`
(`catch (std::runtime_error&)`) swallow it (Dyestuff / inverse.gaussian went on to NaN).
Keep the upstream exception class per site (E11). **Check:** a callback failing inside the
dispersion loop must stop the fit after the failing call (Q1: 40 calls, not 43); the
fatal case raises R's message; a retryable PIRLS failure is still retried.

## 164. NaN's sign bit is printed

C's `sqrt(-1)` and `pow(-2, 1.5)` give `0xfff8...` ("-nan" in
an ostream), R's `log(-1)` gives `R_NaN` `0x7ff8...` ("nan"); Python's `math.nan` is
`0x7ff8...`. A verbose trace through a NaN step then differs. **Check:** off-domain inputs on
the closure grid, compared bitwise.

## 165. R's `x^y` is `R_pow`, not `math.pow`

`x^2` is `x*x`; other finite cases are libm `pow`;
`(-Inf)^1.5` is NaN (Python: inf); overflow is ±Inf (Python raises). **Check:** a grid with
±Inf, huge and negative bases.

## 166. A paraphrase of an R formula is not the formula

cloglog's linkfun in R 4.5.3 is
`log(-log(1 - mu))`, not `log(-log1p(-mu))` (1313 of 12007 grid points differ). Print the
closure (`binomial("cloglog")$linkfun`) before porting it.

## 167. `capture.output(f())` also prints f's value

It auto-prints a visible result (15 extra
lines of `print(m)`); assign inside: `capture.output(m <- f())`.

## 168. A reference class's lazy `ptr()` can make a hidden core call

`glmResp$ptr()` runs
`glm_updateMu(Ptr, eta - offset)` after `glm_Create`: invisible with C++ links, one closure
call (and possible warning) with R-closure links.
