Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_random_terms.py` (all: `/tmp/lme4venv/bin/python -m pytest -q`; `make test`)

> Integrated into DESIGN (D12-D14), pitfalls 36+ and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_random.R`

# Track J notes — WP-RE: random-effects breadth

Code: `lme4python/accessors.py` (multi-term `ranef`/`VarCorr`, `as_data_frame`,
`make.names`/`make.unique`, `ranef(drop=, whichel=)`), `lme4python/modular.py`
(bar region: transforms, `dummy()`, factors in random terms, specials parsing,
`Covariance` + `mkMkPar`/`mkMkTheta`/`upReCovs`, upReTrms in `mkReTrms`),
`lme4python/driver.py` (mkPar/mkTheta in `mkLmerDevfun`, `LmerMod.reCovs`).
Fixtures: `tests/fixtures/random/` (README there), data `tests/data/sleepstudy_x.csv`.
Sources: lme4 2.0-6 (`R/VarCorr.R`, `R/covariance.R`, `R/lmer.R` ranef.merMod/dummy,
`R/modular.R`, `R/utilities.R` mkMerMod), reformulas 0.4.4 (`mkReTrms.R`, `utils.R`),
R 4.5.3 `src/main/arithmetic.c` (R_pow).

## Results (evidence)

22 genuine R model cases + accessors of the 6 Track F shapes, all **bitwise**:
lFormula arrays (incl. lme4 2.x `par`, `upper`), every devfun call (phase,
theta, deviance), the fit (fixef, theta, sigma, logLik, deviance, optinfo incl.
derivatives), and the accessors (ranef values/names, `ranef(drop=TRUE)`,
`whichel`, VarCorr cov/stddev/correlation/names/class, both
`as.data.frame(VarCorr)` orders, fitted, residuals).

| item | R cases (`tests/fixtures/random/`) | result |
|---|---|---|
| 1 multi-term accessors | `acc_{intercept,dyestuff,penicillin,pastes,doublebar,cake}`, `crossed_slope` (`(Days\|Subject)+(1\|Days)`), `repeated_names` (`(Days\|\|Subject)+(1\|Subject:Half)`: VarCorr names `Subject.Half Subject Subject.1`) | bitwise |
| 2 `(0+x\|g)`, `(x1+x2\|g)`, transforms | `zero_slope`, `three_cols` (nc = 3), `transform_log` (`log(Days + 1)`), `transform_dbl` (`(I(Days^2/10) + sqrt(Days)\|\|Subject)`) | bitwise |
| 3 factors in random terms | `factor_slope` `(recipe\|replicate)`, `factor_full` `(0+recipe\|..)`, `factor_double` `(recipe\|\|..)`, `factor_numeric` `(0+Days+Half\|Subject)` | bitwise |
| 4 `diag()`/`cs()`/`ar1()` | `diag_slope`, `diag_hom`, `cs_slope`, `cs_factor`, `cs_hom` (vcmat_homcs), `ar1_hom`, `ar1_het` (vcmat_hetar1), `mixed_structs` (us + cs + diag), `edge_structured` (par on a bound: restart_edge through mkPar) | bitwise |
| 5 (part) `dummy()`, `ranef(drop, whichel)` | `dummy_one`, `dummy_default`, `dummy_two` (levels kept in the given order); drop/whichel facts for every case | bitwise |

Unit evidence vs R: `covariance/` — every Covariance method (us; diag/cs/ar1 ×
hom FALSE/TRUE; nc 1..4; 40 random par each, incl. 12 draws through setTheta's
fallback branch): initial par, bounds, thetaIndex, Lambdat dp/i, getTheta,
setTheta, getLambda — 28/28 keys bitwise (and R's own `mkMkPar`/`mkMkTheta`
checked identical to the per-object calls in the generator). `tcrossprod/`:
3000 random 3x3 and 4x4 `Li` — Track E's FMA chain `_tcrossprod` is R's bits
(closes E's "nc >= 3 unverified"). `deparse.txt`: 26 transform calls, our
deparse == R's. `make.names`/`make.unique` on 18 tricky names == R (by hand,
in the test).

REML (by hand, not a fixture): `cs_hom`, `ar1_het`, `three_cols`,
`factor_slope`, `mixed_structs` under REML (default): fixef, theta, sigma,
REMLcrit vs R's `%a` — 52 values, 0 bitwise differences.

Final runs: `make test` -> `PASS`; `/tmp/lme4venv/bin/python -m pytest -q` ->
`309 passed` (149 in `tests/test_random_terms.py`); generator run twice ->
`md5sum` identical (all fixtures + CSVs).

### Controls (each fails when its mechanism is wrong; all do)

| mechanism | control | detected |
|---|---|---|
| accessor comparison | one value of each accessor array 1 ulp off (2 cases) | exactly that key |
| VarCorr names | make.names replaced | `VarCorr_names`, both `vcdf_*_grp` |
| ranef of a repeated factor | column names swapped | that key |
| ranef drop | frame claimed where R drops (and vice versa) | `ranefdrop_1` |
| `(0+x\|g)` / factor coding / column order / `\|\|` with factor | formula variants vs fixtures | listed arrays differ |
| transform values | libm log × (1 + 2^-52) | `Zt` and the trace |
| transform names | `log( Days+1 )` spelling | no difference (as R) |
| `dummy` level order | `c("A","C")` vs `c("C","A")` | `Zt`, cnms |
| tcrossprod nc 3/4 | chain without FMA | differs from R (n > 0) |
| Covariance methods | 1 ulp in R's theta/parback/Lambda | caught |
| ar1 `rho^k` (R_pow) | 1 ulp off | getTheta + ar1 trace differ |
| ar1 setTheta `exp(log..)` | log 1 ulp off | parback differs |
| mkPar at start | setTheta 1 ulp off | cs trace differs at call 0 |
| structure / hom default | `(Days\|Subject)` vs diag; ar1 `hom = FALSE`; cs `hom = TRUE` | Lambdat, Lind, bounds, par, theta |
| vcmat class | `vcmat_cs` for a hom cs | that key |
| nobs.vs.nRE skipped for structures | R fact: diag passes, us stops (same message) | both checked |

## Findings

1. **The R tracer's `theta + 0` normalises `-0` to `+0`.** cs with a zero sd and
   rho < 0 gives `L21 = 0 * rho = -0` (R and us alike); the fixture shows `+0`.
   The test compares `theta + 0.0`, as the tracer records it. Values the core
   sees are identical (the deviances match).
2. **`model.matrix(~ 0 + x + f)` codes `f` with every level** even though a
   numeric term comes first: "no intercept" gives full coding to the first
   *factor*, wherever it is.
3. **R's `make.unique` reserves every existing name first**: `a a a.1 a` ->
   `a a.2 a.1 a.3`. VarCorr names use `make.names(unique = TRUE)` only when a
   factor repeats (then `Subject:Half` also becomes `Subject.Half`).
4. **VarCorr reads `getLambda(setTheta(theta))`**: for cs/ar1 that is a round
   trip theta -> par -> theta, not theta itself; ported as is (bitwise).
5. **`diag(x || g)` loses the `diag`** in R (split mode expands `||` first; the
   special then wraps a `+` and findbars ignores it): two us terms. We refuse
   it (NotImplementedError) rather than copy that (J5).
6. **deparse rules** for transform column names: spaces around `+ - *`, none
   around `/ ^`; numbers with 15 significant digits, fixed unless scientific is
   narrower (`1e+05`, `123456`, `1e-04`, `1234567890123456`).
7. `x^2` in R is `x * x` (R_pow's first branch), other powers libm `pow`; ported
   as `_r_pow`. Transform values are computed per element with Python's `math`
   (libm, as R), not numpy ufuncs (numpy may use its own SIMD log/exp).
8. With any structured term lFormula skips `check.nobs.vs.nRE` (`.anyStructured`).
9. A structured fit's `optinfo$val`/bounds are `par`-length (e.g. cs_hom: 2 par,
   5 theta); `LmerMod.theta` stays theta (= `getME(m, "theta")`).

## DESIGN decisions (options + choice)

- **J1 `as.data.frame(VarCorr(m))`.** Options: free function
  `as_data_frame_VarCorr`; method on `VarCorrMerMod`; a frame dataclass.
  **Chosen: method `VarCorrMerMod.as_data_frame(order="cov.last")`** (R's S3
  dispatch on the class), returning a dict of columns: `grp`, `var1`, `var2`
  (lists of str, R `NA` -> `None`), `vcov`, `sdcor` (ndarrays);
  `pandas.DataFrame(d)` rebuilds R's frame (R row names 1..n).
- **J2 `ranef(drop=True)`**: a one-column frame becomes R's named vector,
  here `dict[level -> float]` (as `fixef`, D10 C1). `whichel`: list of factor
  names; a bare `str` is accepted as R's length-1 character vector.
- **J3 covariance objects.** `modular.Covariance(kind, nc, hom, par)` with R's
  method names (`getTheta`, `setTheta`, `getThetaIndex`, `getLower`, ...);
  `ReTrms.par`, `ReTrms.reCovs` (R `reTrms$par`, `$reCovs`); `LmerMod.reCovs`
  (R `attr(m, "reCovs")`, set in mkMerMod by `upReCovs`); `VcMat.type` (R's
  class `vcmat_<type>`: us, diag, cs, homcs, ar1, hetar1).
- **J4 extra arguments of a special** (`diag(x|g, foo = 1)`): R ignores them
  silently; we ignore them with a `UserWarning` (precedent: D10 C3).
  `hom` must be the literal `TRUE`/`FALSE` (R's getHom; `T` is a symbol there).
- **J5 `||` inside a special**: `NotImplementedError` (R silently drops the
  special, Finding 5).
- **J6 transforms in random terms**: names, numbers (incl. `1L`), `+ - * / ^`,
  unary `-`/`+`, parentheses and `I, log, exp, sqrt, abs, log10, log2, log1p,
  expm1` (one argument). Stateful ones (`poly`, `scale`, `ns`: R's predvars),
  `%%`, `log(x, base)`, factors inside a call: `NotImplementedError`. NaN from
  a transform raises (R's na.action not ported). Track I may build a general
  evaluator for the fixed part: merge them then (`_parse_expr`/`_eval_expr`).
- **J7 `dummy(f, levelsToKeep)`**: parsed as a matrix variable with R's
  names (the call alone for one column, call + level otherwise); string
  literals without escapes only.
- **J8 test data** `sleepstudy_x.csv`: derived columns written once by the
  generator (all exact in a CSV, checked).
- **J9 `ngrps`** (WP-RE item 5) not done: it is also WP-INF item 4 (Track H);
  left to avoid two implementations.

## Changes to existing tests (brief: remove the one-term restriction)

- `tests/test_accessors.py`: `test_multi_term_models_raise_until_verified`
  removed (multi-term accessors now verified, D9 merge decision closed).
- `tests/test_glue_sleepstudy.py`: `(Subject|Days)` now gives R's own error
  (ValueError, same message as R, checked) instead of "factor contrasts not
  implemented"; `diag(Days|Subject)` in the unsupported list -> `diag(Days||Subject)`.
- `tests/test_shapes.py::test_unsupported_shapes_raise`: same two rows changed.

## Not verified

- Factor/transform terms under REML beyond the 5 hand checks; `whichel` with
  several names; `ranef` columns repeated on one factor (raises; R keeps both).
- `setTheta` fallback reached inside a fit (only in the unit fixture); ar1
  fallback with rho < 0: R errors (`NaN^(1/k)`, then `if (rho == 0)` on NA),
  ported as a ValueError with R's message (checked vs R on one input).
- `check.nobs.vs.nRE` skip only at lFormula level (no fit with nRE >= n).
- Transform functions other than log/sqrt/`^`/`/` inside a fit; `exp`,
  `log10`... only through their libm calls; `-0` from transforms.
- `make.names` for non-ASCII letters beyond `é` (shortcut comment).
- R on a non-FMA CPU (VarCorr tcrossprod, D11 E5).
- R's `ranef()` default is `condVar = TRUE` (attaches postVar); ours stays
  `False` (Track E, D11) — values identical.

## Proposed doc changes

- DESIGN D11: drop "Only Covariance.us" and the D9 merge decision line
  ("accessors ... raise NotImplementedError"); add J1-J3. D9/D2: random-term
  lhs now accepts factors, transforms, `dummy()`; specials parsed (J4-J7).
- `tests/fixtures/README.md`: one line for `random/` (README there).
- ROADMAP: WP-RE status.
- AGENTS.md "Current slice"/status: random-effects breadth (link the README).

## DESIGN entry

```
## D12 — `DESIGN` Random-effects breadth (Track J) `DECIDED`

Multi-term `ranef`/`VarCorr` (crossed, nested, `||`, repeated factors),
`(0 + x | g)`, `(x1 + x2 | g)`, numeric transforms, factors and `dummy()` in
random terms, and lme4 2.x covariance structures `diag()`, `cs()`, `ar1()`
(with `hom =`): bitwise equal to R on 22 model cases + the 6 shapes
(lFormula, devfun trace, fit, accessors; `tests/test_random_terms.py`,
fixtures `random/`), and 5 REML fits by hand.
- **J1** `VarCorr(m).as_data_frame(order="cov.last"|"lower.tri")` -> dict of
  columns grp/var1/var2 (lists, NA -> None), vcov/sdcor (ndarrays).
- **J2** `ranef(m, drop=True)`: one-column frames -> `dict[level -> float]`;
  `whichel=[names]`.
- **J3** `modular.Covariance(kind, nc, hom, par)` (R method names);
  `ReTrms.par`, `ReTrms.reCovs`; `LmerMod.reCovs` (= `attr(m, "reCovs")`);
  `VcMat.type` (vcmat class suffix). `mkMkPar`/`mkMkTheta` as R (identity iff
  all us). VarCorr uses `getLambda(setTheta(theta))` (a round trip for cs/ar1).
- **J4** extra special arguments: ignored with a UserWarning (R: silently).
- **J5** `||` inside a special: NotImplementedError (R drops the special).
- **J6** transforms: `I log exp sqrt abs log10 log2 log1p expm1`, arithmetic;
  per-element libm (Python `math`); names = R's deparse. Stateful transforms
  not ported.
- **J7** `dummy(f[, levels])`: R's matrix-variable column names.
- Merge decision (D9) closed: accessors handle any number of terms.
```

## Pitfalls

```
## 36. A tracer can normalise what it records

The R fixture's `rho$pp$theta + 0` turns `-0` into `+0`; R's core saw `-0`.

**Check:** know what the recorder does to a value before comparing bits.

## 37. `~ 0 + x + f` gives `f` every level

Without an intercept the first *factor* is coded fully, even after numeric terms.

**Check:** `colnames(model.matrix(~ 0 + x + f))` in R.

## 38. `make.unique` reserves existing names first

`make.unique(c("a","a","a.1","a"))` is `a a.2 a.1 a.3`.

**Check:** a vector that already contains `a.1`.

## 39. deparse() is the column name of a transform

Spaces around `+ - *`, none around `/ ^`; numbers 15 significant digits,
scientific only if narrower (`1e+05` but `123456`).

**Check:** `deparse(str2lang(s))` for each spelling users may type.

## 40. A parameter round trip is not the identity in bits

lme4's VarCorr reads `getLambda(setTheta(theta))`: theta -> par -> theta.

**Check:** port both directions and compare the round trip with R.

## 41. Specials and `||`: R's expansion order decides

`diag(x || g)` is fitted as two `us` terms (the `||` is split before the special
is seen).

**Check:** `sapply(lFormula(...)$reTrms$reCovs, class)` in R.
```

## ROADMAP status

```
| WP-RE | 2 | random-effects breadth + multi-term accessors + covariance structures | ✅ items 1-4; item 5: dummy(), ranef(drop, whichel) ✅, ngrps ⬜ (also WP-INF 4) |
```
