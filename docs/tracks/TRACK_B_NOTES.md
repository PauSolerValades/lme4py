# Track B notes — Python model-construction glue

> Integrated into DESIGN D4/D9 and pitfalls 13-16 after merge. Kept as the track's original record;
> the DESIGN entries are authoritative.

Code: `lme4python/modular.py`. Test: `tests/test_glue_sleepstudy.py`.
Ported from lme4 **2.0-6** (CRAN tarball) and **reformulas 0.4.4** (what R uses:
`packageVersion("reformulas")` = 0.4.4; Matrix 1.7-5). Line numbers below are
from those tarballs.

## Status

Acceptance holds: every lFormula array and every `init_*` array matches R's
fixture (exact or pattern-only as listed below), built from
`tests/data/sleepstudy.csv`; perturbed inputs fail; wrong shapes raise
`NotImplementedError`; whole suite passes.

## Finding 1 — when the `init_*` arrays were captured (fixture README is imprecise)

`tests/fixtures/README.md` says the `init_*` state is "as built by mkLmerDevfun
before any devfun call". The source says otherwise: `lmer(..., devFunOnly=TRUE)`
returns from `mkLmerDevfun` (`R/lmer.R:45-46`), and `mkLmerDevfun` already
evaluates the deviance once at theta0 (`R/modular.R:704`,
`devfun(rho$mkPar(rho$pp$theta)) # one evaluation to ensure all values are set`).
Evidence in the fixture: `init_pp_delb` = (251.4, 10.47), `init_resp_mu` != 0.
So the captured state is after, in order:

1. `merPredD::merPredD` constructor (`src/predModule.cpp:47-92`),
2. `initializePtr` (`R/AllClass.R:170-176`): `setTheta`, `updateXwts(Xwts)`, `updateDecomp`,
3. `lmerResp` `initializePtr` (`R/AllClass.R:347-350`): `lm_updateMu(mu - offset)`,
4. `lmer_dev` (`src/external.cpp:626-637`): `setTheta`, `updateXwts(sqrtXwt)`,
   `updateDecomp`, `updateMu`, `updateRes`, `solve`, `updateMu`.

Proposed doc change (README is read-only for me): "after `mkLmerDevfun`, i.e.
after the C++ constructor, `initializePtr` and one `devfun(theta0)` call".

### `init_*` arrays the C++ core writes (checked for pattern/shape + dtype only)

| array | written by (src/predModule.cpp unless noted) | R code value (ours) |
|---|---|---|
| `pp_Lambdat` x | `setTheta` :203 `LamX[i] = thpt[lipt[i]-1]` | placeholders 1,2,3 (= Lind) |
| `pp_LamtUt` x | `updateLamtUt` :98-108 (via ctor :88 and `updateL`) | `Lambdat %*% Ut` with placeholders |
| `pp_Ut` x | `updateXwts` :249 `Utj.valueRef() = Ztj.value()*Xwts[j]` | `Zt + 0` |
| `pp_V` | `updateXwts` :245 | zeros n×p |
| `pp_VtV` | ctor :81-82, `updateXwts` :278 (upper triangle only) | zeros p×p |
| `pp_RZX` | `updateDecomp` :306 | zeros q×p |
| `pp_Utr`, `pp_Vtr` | `updateRes` :330-331 | zeros |
| `pp_delu`, `pp_delb` | `solve` :214-225 | zeros |
| `pp_Xwts` | `updateXwts` :243 (copy of sqrtXwt) | ones |
| `pp_theta` | `setTheta` :197 (copy) | theta0 |
| `resp_mu` | `lmResp::updateMu`, `src/respModule.cpp:45` | zeros |
| `resp_wtres` | `lmResp::updateWrss`, `src/respModule.cpp:57` | `sqrtrwt*(y-mu)` = y |

Exact (never written for this path): `pp_X`, `pp_Zt` (`setZt` not called),
`pp_Lind`, `pp_beta0`, `pp_u0` (`installPars` not called), `resp_y`
(`setResp` not called), `resp_weights`, `resp_offset`, `resp_sqrtXwt`,
`resp_sqrtrwt` (`setWeights` not called), `resp_REML` (`lmer_setREML` only sets
the C++ `d_reml`, not R's field; R value `as.integer(0L)`, `R/AllClass.R:343`).
For pattern-only sparse arrays, `i`, `p`, shape and `x` length/dtype are exact.
Extra check: our sparse product with Lambdat set to `theta_t0` / `theta_hat`
reproduces R's `LamtUt_t0` / `LamtUt_hat` exactly (test `test_LamtUt_values_at_theta`).

## Finding 2 — R mutates `lFormula()`'s result in place

`merPredD$new` receives `reTrms$Lambdat` and `reTrms$theta` without copying
(`as(.,"dgCMatrix")` / `as.numeric` are no-ops), and the C++ core writes into
them. Reproduction (R 4.5.3, lme4 2.0-6):

```r
lf <- lFormula(Reaction ~ Days + (Days|Subject), sleepstudy, REML=FALSE)
lf$reTrms$Lambdat@x[1:3]        # 1 2 3
dv <- do.call(mkLmerDevfun, lf)
lf$reTrms$Lambdat@x[1:3]        # 1 0 1   <- changed by C++ setTheta
```

DESIGN (taken, not R's behaviour): `merPredD()` copies every buffer, so the
`LFormula` result keeps R's lFormula values; asserted in
`test_buffers_fresh_and_column_major`. Alternative: share buffers like R
(surprising aliasing, no benefit). Python must keep the `MerPredD`/`LmerResp`
objects alive as long as the C handles (D6).

## Finding 3 — sparse details that decide the stored entries

- `Zt`: `KhatriRao(fac2sparse(ff), t(mm))` already drops exact zeros (R: nnz 342),
  and `mkReTrms` applies `drop0(Zt)` anyway. Ported as "store `mm[j,c] != 0`".
- `LamtUt <- Lambdat %*% Ut` (`R/AllClass.R:89`): Matrix's product keeps the
  **symbolic** pattern, including entries that cancel to 0. R check:
  `Days - 0.5` gives `1*1 + 2*(-0.5) = 0`: Zt nnz 360, `LamtUt` nnz 360 with 18
  stored zeros, and devfun still works. This is required: `updateLamtUt`
  throws "logic error" if a structural entry is missing. Ported in
  `_csc_matmul`; test `test_LamtUt_keeps_cancelled_entries`.
- `Lambdat` comes from lme4's `upReTrms` (`R/covariance.R:1293`), not
  reformulas' `mk_b` (lme4 2.0-6 calls `mkReTrms(calc.lambdat = FALSE)`,
  `R/modular.R:442-444`). `getThetaIndex.us`, `getLower`, `getTheta`,
  `getLambdat.i` checked against R for nc = 1, 2, 3
  (`1 | 1 2 3 | 1 2 4 3 5 6`).

## DESIGN entries (proposed for docs/DESIGN.md)

- **DESIGN-B1 data input.** `data: Mapping[str, array-like]` (column name ->
  1-D array). A pandas DataFrame satisfies it (`df["x"]`, `"x" in df`). Options:
  (a) mapping [chosen, smallest, no dependency]; (b) pandas DataFrame
  (dependency); (c) numpy structured array (awkward for strings);
  (d) our own frame type. R factor levels are *not* carried: a pandas
  `Categorical` with custom category order is reduced to its values (see B2).
- **DESIGN-B2 grouping-factor level order.** R's `factor(x)` sorts character
  levels with the **locale collation** (`order()` uses shell sort + collation
  for character vectors). This R (`en_US.UTF-8`) gives
  `levels(factor(c("b","A","a","B","_x","10","9")))` =
  `"_x" "10" "9" "a" "A" "b" "B"`; Python's code-point order gives
  `10 9 A B _x a b`. Chosen: `np.unique` (code point for strings = R under
  `LC_COLLATE=C`; numeric sort for numbers = R's `factor(<numeric>)`).
  Digit-only labels (sleepstudy) agree in both. Consequence of a mismatch:
  random effects in a different order (same fit in exact arithmetic, different
  `Zt` rows/CHOLMOD ordering, different `ranef` order). Revisit: accept explicit
  levels (e.g. a Categorical) or document "C-locale order" in the API.
- **DESIGN-B3 sparse type.** `CSC(x, i, p, shape)` dataclass = R's `dgCMatrix`
  slots, as the fixture (brief default; no reason to deviate).
- **DESIGN-B4 names.** Ported functions keep R's names (`lFormula`,
  `mkReTrms`, `merPredD`, `mkRespMod`) for traceability to the source;
  `mkLmerConstruction` is `mkLmerDevfun` stopped before the C core.
  Dataclass fields keep R's field names (`Lambdat`, `REML`, ...).
- **DESIGN-B5 REML flag.** `lFormula(REML=True)` default as R; it only stores
  the flag. `mkLmerConstruction` raises `NotImplementedError` for REML (slice
  is ML; R would pass `REML = p`).
- **DESIGN-B6 no-random-effects formula** (`Reaction ~ Days`) raises
  `ValueError("No random effects terms specified in formula")` like R's
  `stop()`, not `NotImplementedError`: it is an error in R too.

## Scope limits (each raises; message names the missing feature)

`NotImplementedError`: any formula not matching `y ~ x + (x | g)` (double bar,
several bars, `(1|g)`, explicit 0/1/-1, specials, interactions/`:`, function
calls, several fixed terms); random covariate different from the fixed one;
non-numeric covariate (contrasts); missing values (R's `na.omit`); rank-deficient
X (R drops columns); `n != nrow(X)`; REML.
Ported R checks (default `lmerControl`): `checkNlevels` parts 1-2 (stop),
`checkZdims` (stop), `checkScaleX` (warning), `mkRespMod` numeric/finite `y`.
These, and the rank-deficient case, were run in R on the same small inputs
(R gave the same error messages / warning; rank-deficient: R drops the column
with a message): `test_R_checks`, `test_scale_warning_as_R`.
Not ported: `checkZrank` (default "ignore"), `check.nlev.gtreq.5` (default
"ignore"), weights/offset/subset/contrasts arguments, `mkTheta` (identity for
`us`, `mkTheta_probe_*`), the `(Intercept)`-only start-value branch of
`mkLmerDevfun` (never taken for this shape).
Rank check shortcut: for `X = [1, x]` LINPACK `dqrdc2` (tol 1e-7) is reduced to
`|x - mean(x)| < 1e-7 |x|`; borderline cases may differ from R.

## New translation pitfalls (proposed for docs/TRANSLATION_R_TO_PYTHON.md)

13. **R's `factor()` level order is locale-dependent; Python's sort is not.**
    `levels(factor(c("b","A","a")))` is `a A b` in `en_US`, Python
    `sorted` gives `A a b`. Level order sets `Zt` row order. (DESIGN-B2.)
14. **A "copy" in R may be shared memory that C++ later writes.** `as()` /
    `as.numeric()` on an object already of that class return the same object;
    lme4's C++ then writes through `Eigen::Map`. In Python, copy explicitly
    before handing buffers to the core (Finding 2).
15. **Sparse product pattern: keep cancellations.** Matrix's `%*%` stores
    entries that sum to exactly 0; dropping them (e.g. a naive product with a
    zero filter) breaks `updateLamtUt` and the CHOLMOD pattern (Finding 3).
16. **A captured "initial" state can include a first evaluation.**
    `mkLmerDevfun` calls `devfun` once; check where a fixture was captured
    before treating its values as inputs (Finding 1).
